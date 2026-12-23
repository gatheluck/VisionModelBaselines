"""Generate headless CTRL ViT controls for Appendix H.5 and H.7."""
import torch

from downstream.weight_space import _layout


def _derangement(n, rng):
    if n < 2:
        raise ValueError("Need at least two heads or units")
    # Keep the study's first draw, which chooses all units in random order.
    order = torch.randperm(n, generator=rng)
    while True:
        assignment = torch.randperm(n, generator=rng)
        if (assignment != torch.arange(n)).all():
            return order[assignment][order.argsort()]


def permute(model, state, index):
    """Fully permute hidden units and heads for a zero-based checkpoint index."""
    matrices = _layout(state)[0]
    rng = torch.Generator().manual_seed(20261211 + 1000*index + 100)
    result = {k: t.detach().clone() for k, t in state.items()}

    def move(key, dim, indices):
        tensor = state[key]
        result[key] = tensor.index_select(dim, indices.to(tensor.device))

    if len(model.blocks)*4+1 != len(matrices):
        raise ValueError("Wrong block count")
    for i, block in enumerate(model.blocks):
        prefix = f"blocks.{i}."
        heads = block.attn.num_heads
        width = state[prefix + "attn.proj.weight"].shape[1]
        channels = torch.arange(width).reshape(heads, -1)[_derangement(heads, rng)].flatten()
        rows = torch.cat([channels + part*width for part in range(3)])
        units = _derangement(len(state[prefix + "mlp.fc1.weight"]), rng)
        for suffix in (".bias", ".weight"):
            move(prefix + "attn.qkv" + suffix, 0, rows)
            move(prefix + "mlp.fc1" + suffix, 0, units)
        move(prefix + "attn.proj.weight", 1, channels)
        move(prefix + "mlp.fc2.weight", 1, units)
    return result


def spectral(state, index):
    """Randomize both singular bases. Use the epoch-300 subset index."""
    matrices = _layout(state)[0]
    result = {}
    for position, (name, tensor) in enumerate(state.items()):
        if name not in matrices:
            result[name] = tensor.detach().clone()
            continue
        rng = torch.Generator().manual_seed(1000*(20261219 + index) + position)
        w = tensor.detach().cpu().double().flatten(1)
        singular = torch.linalg.svdvals(w)

        def basis(n):
            noise = torch.randn(n, len(singular), generator=rng, dtype=torch.double)
            q, r = torch.linalg.qr(noise)
            return q * r.diagonal().sign()

        copy = (basis(w.size(0)) * singular) @ basis(w.size(1)).T
        if not torch.allclose(torch.linalg.svdvals(copy), singular, rtol=1e-9, atol=1e-12):
            raise ValueError("Spectral copy failed before casting")
        result[name] = copy.reshape(tensor.shape).to(tensor)
    return result


def spectrum(weight):
    """Eight study statistics for one nonzero weight matrix, in archive order."""
    w = weight.detach().double().flatten(1)
    singular = torch.linalg.svdvals(w)
    if not torch.isfinite(singular).all() or not singular[0]:
        raise ValueError("Expected a finite, nonzero weight matrix")
    energy = singular.square()
    p = energy / energy.sum()
    positive = p[p > 0]
    rank = torch.exp(-positive.dot(positive.log()))
    active = singular[singular > singular[0]*1e-10]
    tail = active[len(active)//2:]
    slope = 0.
    if len(tail) >= 3:
        x = torch.arange(len(active)+1-len(tail), len(active)+1,
                         device=w.device, dtype=w.dtype).log()
        x -= x.mean()
        slope = float(x.dot(tail.log() - tail.log().mean()) / x.dot(x))
    return [float(singular[0]), float(p[0]), float(p[:5].sum()), float(p[:10].sum()),
            float(1/p[0]), float(rank), slope, int(len(tail) >= 3)]


def matrix_spectra(state):
    """Use the supplied model's registration order, patch projection first."""
    matrices = _layout(state)[0]
    ordered = ["patch_embed.proj.weight"]
    for i in range((len(matrices)-1)//4):
        ordered.extend(f"blocks.{i}.{key}.weight" for key in
                       ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"))
    return [spectrum(state[name]) for name in ordered]
