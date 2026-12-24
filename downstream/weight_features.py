"""CTRL ViT checkpoint operations for Appendix H.11 through H.13."""
from downstream.weight_space import rescale


def _positive(values):
    import torch

    if not (torch.isfinite(values) & (values > 0)).all():
        raise ValueError("A nonfinite or zero norm cannot define a scale")
    return values


def _blocks(state):
    i = 0
    while f"blocks.{i}.norm1.weight" in state:
        yield f"blocks.{i}."
        i += 1


def _affine(state, prefix):
    for ln, read in (("norm1", "attn.qkv"), ("norm2", "mlp.fc1")):
        layer, proj = prefix + ln, prefix + read
        weight = state[proj + ".weight"]
        gain = state[layer + ".weight"]
        offset = state[layer + ".bias"]
        yield layer, proj, weight * gain, state[proj + ".bias"] + weight @ offset


def _norms(weight, bias):
    import torch

    return _positive(torch.cat((weight, bias[:, None]), dim=1).norm(dim=1)).chunk(3)


def canonical(state):
    """Return an independent FP64 checkpoint and residual multiplier."""
    import torch

    factor = 26.66 / _positive(state["patch_embed.proj.weight"].detach().double().norm()).item()
    result = rescale(state, factor, arm="residual")
    for block in _blocks(result):
        for layer, proj, weight, bias in _affine(result, block):
            result[proj + ".weight"] = weight
            result[proj + ".bias"] = bias
            result[layer + ".weight"].fill_(1)
            result[layer + ".bias"].zero_()
        stem = block + "attn."
        weight, bias = result[stem + "qkv.weight"], result[stem + "qkv.bias"]
        q, k, v = _norms(weight, bias)
        output = result[stem + "proj.weight"]
        query = (k / q).sqrt()
        value = (_positive(output.norm(dim=0)) / v).sqrt()
        scale = _positive(torch.cat((query, query.reciprocal(), value)))
        weight.mul_(scale[:, None])
        bias.mul_(scale)
        output.div_(value)
    return result, factor


def _log_rank(matrix):
    import torch

    values = torch.linalg.svdvals(matrix)
    mass = values / _positive(values.sum())
    return torch.special.entr(mass).sum() - values.new_tensor(len(values)).log()


def descriptors(state, *, heads=12):
    """Return Table 48's scale and function vectors in per-layer order."""
    import torch

    s = rescale(state, 1.)
    patch = _positive(s["patch_embed.proj.weight"].norm())
    scales, functions = [patch.log()], []
    for block in _blocks(s):
        (_, _, weight, bias), (_, _, first, _) = _affine(s, block)
        if not isinstance(heads, int) or heads < 1 or weight.shape[1] % heads:
            raise ValueError("Head count must divide the token width")
        output = s[block + "attn.proj.weight"] / patch
        second = s[block + "mlp.fc2.weight"] / patch
        for norm in ("norm1", "norm2"):
            gains = s[block + norm + ".weight"].abs().clamp_min(1e-30).log()
            scales.extend((gains.mean(), gains.std()))
        scales.extend(s[block + name + ".bias"].square().mean().sqrt()
                      for name in ("norm1", "norm2"))
        q, k, v = _norms(weight, bias)
        for ratio in (q.log() - k.log(), v.log() - _positive(output.norm(dim=0)).log()):
            scales.extend((ratio.mean(), ratio.std()))
        qw, kw, vw = weight.chunk(3)
        products = [a.T @ b for a, b in zip(qw.chunk(heads), kw.chunk(heads))]
        functions.extend((sum(products).norm().log(),
                          torch.stack([p.norm().log() for p in products]).mean(),
                          torch.stack([_log_rank(p) for p in products]).mean()))
        composed = sum(a @ b for a, b in zip(output.chunk(heads, dim=1), vw.chunk(heads)))
        for matrix in (composed, first, second):
            functions.extend((matrix.norm().log(), _log_rank(matrix)))
        functions.append((first.norm(dim=1).log() + second.norm(dim=0).log()).std())
    result = torch.stack(scales), torch.stack(functions)
    if not all(torch.isfinite(t).all() for t in result):
        raise ValueError("Nonfinite descriptor")
    return result


def _alignment(a, b):
    import torch

    u, v = torch.linalg.svdvals(a), torch.linalg.svdvals(b)
    n = min(len(u), len(v))
    return _positive((a @ b).norm()) / _positive((u[:n] * v[:n]).norm())


def alignment(state):
    """Return valid spectral alignment ratios in block-major order (H.13)."""
    s = rescale(state, 1.)
    results = []
    previous = None
    for block in _blocks(s):
        (_, _, weight, _), (_, _, first, _) = _affine(s, block)
        value = weight.chunk(3)[2]
        attn = s[block + "attn.proj.weight"] @ value
        second = s[block + "mlp.fc2.weight"]
        attn = attn - attn.mean(0)
        attn = attn - attn.mean(1, keepdim=True)
        first = first - first.mean(1, keepdim=True)
        second = second - second.mean(0)
        if previous is not None:
            old_attn, old_second = previous
            results.extend((_alignment(attn, old_second), _alignment(attn, old_attn),
                            _alignment(first, old_second)))
        results.append(_alignment(first, attn))
        previous = attn, second
    import torch

    return torch.stack(results)


def compare(descriptors, scores, *, distances, draws=10000, seed=20261219, scaling="global"):
    """Leave-pair-out ridge and a one-sided method permutation test."""
    import numpy as np

    from downstream.representation_plane import percentile_rank
    from downstream.weight_diagnostics import _matrix, _normalize

    features, tasks, dist = map(_matrix, (descriptors, scores, distances))
    n = len(features)
    if n < 4 or tasks.shape != (n, 4) or not (tasks.std(0) > 0).all():
        raise ValueError("Expected four varying task scores per method")
    if dist.shape != (n, n) or not np.allclose(dist, dist.T) or not np.allclose(dist.diagonal(), 0):
        raise ValueError("Expected symmetric method distances with a zero diagonal")
    if not isinstance(draws, int) or draws < 1:
        raise ValueError("Expected positive permutation count")
    if scaling not in ("global", "raw", "fold"):
        raise ValueError("Expected global, raw or fold scaling")
    x = _normalize(features, features)[0] if scaling == "global" else features
    pairs = np.triu_indices(n, 1)
    votes = []
    for i, j in zip(*pairs):
        keep = np.delete(np.arange(n), [i, j])
        train_x, query = x[keep], x[[i, j]]
        if scaling == "fold":
            train_x, query = _normalize(train_x, query)
        a = train_x - train_x.mean(0)
        kernel = a @ a.T
        penalty = kernel.trace() / len(keep)
        train = tasks[keep]
        if penalty:
            coef = np.linalg.solve(kernel + penalty * np.eye(len(keep)), train - train.mean(0))
            predicted = (query[0] - query[1]) @ a.T @ coef
        else:
            predicted = np.zeros(4)
        truth = tasks[i] - tasks[j]
        votes.append(np.where(truth == 0, np.nan, .5 + .5 * np.sign(predicted * truth)))
    votes = np.asarray(votes)
    rates = np.nanmean(votes, axis=0)
    z = (tasks - tasks.mean(0)) / tasks.std(0)

    def standardized_ranks(values):
        ranked = percentile_rank(values)
        if not ranked.std():
            raise ValueError("No variation in pair distances")
        return (ranked - ranked.mean()) / ranked.std()

    profile = standardized_ranks(np.linalg.norm(z[pairs[0]] - z[pairs[1]], axis=1))
    ranked = np.zeros_like(dist)
    ranked[pairs] = standardized_ranks(dist[pairs])
    ranked += ranked.T.copy()
    observed = ranked[pairs] @ profile
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(draws):
        order = rng.permutation(n)
        hits += int(ranked[order[pairs[0]], order[pairs[1]]] @ profile >= observed)
    return {"correct_pairs": (votes == 1).sum(0).tolist(),
            "comparable_pairs": np.isfinite(votes).sum(0).tolist(),
            "tied_predictions": (votes == .5).sum(0).tolist(),
            "concordance": rates.tolist(), "mean": float(rates.mean()),
            "rho": float(observed / len(profile)), "p": (hits + 1) / (draws + 1)}


def composition(state, *, heads=12):
    """H.13 Frobenius composition ratios, distinct from spectral alignment."""
    import torch

    def ratio(left, right):
        denominator = _positive(left.norm() * right.norm())
        return (left @ right).norm() / denominator

    s = rescale(state, 1.)
    result = []
    previous = None
    for block in _blocks(s):
        (_, _, qkv, _), (_, _, first, _) = _affine(s, block)
        if type(heads) is not int or heads < 1 or qkv.shape[1] % heads:
            raise ValueError("Head count must divide the token width")
        if previous is not None:
            result.append(ratio(qkv, previous))
        output = s[block + "attn.proj.weight"]
        previous = s[block + "mlp.fc2.weight"]
        query, key, value = qkv.chunk(3)
        ov = [ratio(a, b) for a, b in zip(output.chunk(heads, 1), value.chunk(heads))]
        qk = [ratio(q.T, k) for q, k in zip(query.chunk(heads), key.chunk(heads))]
        result.extend((torch.quantile(torch.stack(ov), .5), torch.quantile(torch.stack(qk), .5),
                       ratio(previous, first), ratio(first, output)))
    return torch.stack(result)
