"""CTRL weight-space experiments (Figure 8 and Appendix H)."""

import math


def _layout(state):
    """Partition a headless pre-LayerNorm ViT's parameters by scale rule."""
    matrices = {"patch_embed.proj.weight"}
    writes = matrices | {"patch_embed.proj.bias", "pos_embed", "cls_token"}
    fixed = {"norm.weight", "norm.bias"}
    links = {}
    block = 0
    while f"blocks.{block}.norm1.weight" in state:
        prefix = f"blocks.{block}."
        for norm, read, write in (("norm1", "attn.qkv", "attn.proj"),
                                  ("norm2", "mlp.fc1", "mlp.fc2")):
            links[prefix + norm] = prefix + read + ".weight"
            fixed.add(prefix + read + ".bias")
            matrices.update((prefix + read + ".weight", prefix + write + ".weight"))
            writes.update((prefix + write + ".weight", prefix + write + ".bias"))
        block += 1
    affine = {key + suffix for key in links for suffix in (".weight", ".bias")}
    if not block or set(state) != matrices | writes | fixed | affine:
        raise ValueError("Expected a complete CTRL ViT backbone without a task head")
    return matrices, writes, links


def matrix_energy(state):
    """Sum squared entries of the patch projection and four matrices per block."""
    matrices, _, _ = _layout(state)
    energy = math.fsum(state[k].detach().double().square().sum().item() for k in matrices)
    if not math.isfinite(energy) or energy <= 0:
        raise ValueError("Expected positive finite matrix energy")
    return energy


def rescale(state, factor=1.0, *, arm="full"):
    """Return an independent FP64 state. Compare against original eps / factor**2."""
    import torch

    if not math.isfinite(factor) or factor <= 0 or arm not in ("full", "residual", "lngain"):
        raise ValueError("Invalid residual scale or arm")
    if arm == "lngain" and factor != 1:
        raise ValueError("The LayerNorm-only arm keeps the residual scale fixed")
    matrices, writes, links = _layout(state)
    result = {k: v.detach().to(dtype=torch.float64, copy=True) for k, v in state.items()}
    if arm == "lngain":
        generator = torch.Generator().manual_seed(20261220)
        for norm, read in links.items():
            u = torch.rand(result[norm + ".weight"].shape, dtype=torch.float64,
                           generator=generator)
            scale = ((u - .5) * 2 * math.log(4)).exp().to(result[read].device)
            result[norm + ".weight"].mul_(scale)
            result[norm + ".bias"].mul_(scale)
            result[read].div_(scale)
    else:
        for key in writes | (matrices if arm == "full" else set()):
            result[key].mul_(factor)
        if arm == "full":
            for norm in links:
                result[norm + ".weight"].div_(factor)
                result[norm + ".bias"].div_(factor)
    if not all(torch.isfinite(t).all().item() for t in result.values()):
        raise ValueError("Nonfinite transformed state")
    return result


def equalize(state, target_energy):
    """Use the median energy of the original panel as target_energy."""
    return rescale(state, math.sqrt(target_energy / matrix_energy(state)))


def epoch_predictions(x, panels):
    """Fit on original runs only, querying each aligned panel in turn."""
    import numpy as np

    rows = x.reshape(len(x)*3, x.shape[-1])
    runs, positions = divmod(np.arange(len(rows)), 3)
    epochs = np.array([100, 200, 300])
    predictions = np.empty(panels.shape[:-1])
    for i in range(len(x)):
        held_out = panels[:, i]
        train = rows[runs != i]
        center = train.mean(axis=0)
        design = train - center
        gram = design @ design.T
        penalty = np.diag(gram).mean()
        if penalty == 0:
            raise ValueError("Constant training descriptors")
        gram += np.eye(len(train)) * penalty
        dual = np.linalg.solve(gram, epochs[positions[runs != i]] - 200)
        predictions[:, i] = 200 + (held_out - center) @ (design.T @ dual)
    return predictions


def nearest_checkpoints(panel):
    """Return the flat index of each checkpoint's closest other cosine neighbour."""
    import numpy as np

    x = np.asarray(panel, dtype=np.float64)
    if x.ndim != 3 or x.shape[0] < 2 or x.shape[1] != 3 or not np.isfinite(x).all():
        raise ValueError("Supply at least two runs in 100, 200, 300 epoch order")
    rows = x.reshape(len(x)*3, x.shape[-1])
    lengths = np.linalg.norm(rows, axis=1, keepdims=True)
    if (lengths == 0).any():
        raise ValueError("Zero embedding")
    unit = rows / lengths
    similarity = unit @ unit.T
    np.fill_diagonal(similarity, -np.inf)
    return similarity.argmax(axis=1)


def epoch_summary(panel):
    """Table 46: cosine neighbours and leave-one-run-out epoch predictions."""
    import numpy as np

    x = np.asarray(panel, dtype=np.float64)
    nearest = nearest_checkpoints(x)
    runs, positions = divmod(np.arange(len(nearest)), 3)
    epochs = np.array([100, 200, 300])
    predictions = epoch_predictions(x, x[None])[0]
    rounded = np.abs(predictions[:, :, None] - epochs).argmin(axis=2)
    return {
        "same_epoch": float(np.mean(positions[nearest] == positions)),
        "own_run": float(np.mean(runs[nearest] == runs)),
        "accuracy": float(np.mean(rounded == np.arange(3))),
        "mean_epochs": predictions.mean(axis=0).tolist(),
    }


def paired_accuracy(records):
    """Table 50: require both matched seeds and the fifth validation, per arm."""
    arms = ("orig", "resid0.25", "resid4", "resid16", "lngain")
    values = {}
    for row in records:
        method, arm, seed = row["method"], row["arm"], row["seed"]
        group = values.setdefault(method, {}).setdefault(arm, {})
        value = row["final_top1"]
        if (arm not in arms or seed not in (0, 1) or seed in group or not 0 <= value <= 100
                or not row["history"] or row["history"][-1]["epoch"] != 5
                or row["history"][-1]["val_top1"] != value):
            raise ValueError("Invalid final score, arm or seed")
        group[seed] = value
    if not values or any(set(groups) != set(arms) or any(len(v) != 2 for v in groups.values())
                         for groups in values.values()):
        raise ValueError("Require a complete paired panel per method")
    return {m: {a: sum(groups[a].values()) / 2 for a in arms} for m, groups in values.items()}
