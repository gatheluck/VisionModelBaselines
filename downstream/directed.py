"""Directed nearest-neighbor experiments on ViT weight embeddings (H.9–10)."""
import inspect
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .weight_space import _layout


_QKV = tuple("attention.attention." + name for name in ("query", "key", "value"))
_OUT = "attention.output.dense"
_PATCH = "embeddings.patch_embeddings.projection."


def _blocks(state):
    roots = {k.partition("encoder.layer.")[0] for k in state if "encoder.layer." in k}
    if len(roots) != 1:
        raise ValueError("Expected a single ViT encoder")
    root = roots.pop()
    start = root + "encoder.layer."
    ids = {int(k[len(start):].split(".")[0]) for k in state if k.startswith(start)}
    blocks = [start + str(i) + "." for i in range(len(ids))]
    required = {root + _PATCH + suffix for suffix in ("weight", "bias")}
    for p in blocks:
        for name in (*_QKV, _OUT, "layernorm_before", "layernorm_after",
                     "intermediate.dense", "output.dense"):
            required.update((p + name + ".weight", p + name + ".bias"))
    if not required.issubset(state):
        raise ValueError("Incomplete split-attention ViT")
    return root, blocks


def _global(state, root, blocks, c):
    out = state.copy()
    for key in ("embeddings.cls_token", "embeddings.position_embeddings",
                "embeddings.distillation_token", _PATCH + "weight", _PATCH + "bias"):
        if root + key in state:
            out[root + key] = state[root + key] * c
    for p in blocks:
        for name in (*_QKV, "intermediate.dense"):
            key = p + name + ".weight"
            out[key] = state[key] * c
        for suffix in (".weight", ".bias"):
            for name in (_OUT, "output.dense"):
                out[p + name + suffix] = state[p + name + suffix] * c
            for name in ("layernorm_before", "layernorm_after"):
                out[p + name + suffix] = state[p + name + suffix] / c
    return out


def _rows(out, name, factor):
    out[name + ".weight"] = out[name + ".weight"] * factor[:, None]
    out[name + ".bias"] = out[name + ".bias"] * factor


def _links(public):
    if public:
        return (("layernorm_before", _QKV), ("layernorm_after", ("intermediate.dense",)))
    return (("norm1", ("attn.qkv",)), ("norm2", ("mlp.fc1",)))


def _scale(x):
    return torch.exp(math.log(4) * x.tanh())


class Orbit(nn.Module):
    """Train only the diagonal changes of coordinates, starting at identity."""

    def __init__(self, state, *, public=False):
        super().__init__()
        self.public = public
        if public:
            self.root, self.blocks = _blocks(state)
        else:
            _, _, links = _layout(state)
            self.blocks = [f"blocks.{i}." for i in range(len(links)//2)]
        depth = len(self.blocks)
        first = state[self.blocks[0] + _links(public)[0][0] + ".weight"]

        def param(*dims):
            return nn.Parameter(torch.zeros(dims, dtype=torch.float64, device=first.device))

        self.gains = param(depth, 2, first.numel())
        self.qk = param(depth, first.numel())
        if public:
            self.vo = param(depth, first.numel())
            self.residual = param()

    def forward(self, state):
        out = state.copy()
        gains, query = _scale(self.gains), _scale(self.qk)
        for i, p in enumerate(self.blocks):
            for j, (norm, reads) in enumerate(_links(self.public)):
                gain = gains[i, j]
                out[p + norm + ".weight"] = state[p + norm + ".weight"] * gain
                delta = state[p + norm + ".bias"] * (1 - gain.reciprocal())
                for name in reads:
                    w = state[p + name + ".weight"]
                    out[p + name + ".weight"] = w / gain
                    out[p + name + ".bias"] = state[p + name + ".bias"] + w @ delta
            q = query[i]
            if self.public:
                v = _scale(self.vo[i])
                for name, f in zip(_QKV, (q, q.reciprocal(), v)):
                    _rows(out, p + name, f)
                out[p + _OUT + ".weight"] = state[p + _OUT + ".weight"] / v
            else:
                _rows(out, p + "attn.qkv", torch.cat((q, q.reciprocal(), torch.ones_like(q))))
        if self.public:
            c = _scale(self.residual)
            return _global(out, self.root, self.blocks, c), c
        return out, query.new_ones(())


def canonical_public(state):
    """H.10 defense: unit patch norm, folded normalization and balanced pairs."""
    root, blocks = _blocks(state)
    out = {k: v.double() for k, v in state.items()}
    out = _global(out, root, blocks, out[root + _PATCH + "weight"].norm().reciprocal())
    for p in blocks:
        for norm, reads in _links(True):
            g, b = p + norm + ".weight", p + norm + ".bias"
            for name in reads:
                w = out[p + name + ".weight"]
                key = p + name + ".bias"
                out[key] = out[key] + w @ out[b]
                out[p + name + ".weight"] = w * out[g]
            out[g], out[b] = torch.ones_like(out[g]), torch.zeros_like(out[b])
        q, k, v = (out[p + name + ".weight"].norm(dim=1) for name in _QKV)
        proj = p + _OUT + ".weight"
        a, b = (k/q).sqrt(), (out[proj].norm(dim=0)/v).sqrt()
        for name, f in zip(_QKV, (a, a.reciprocal(), b)):
            _rows(out, p + name, f)
        out[proj] = out[proj] / b
    if not all(torch.isfinite(x).all() for x in out.values()):
        raise ValueError("Cannot balance degenerate weights")
    return out


def theta_encoder(pipe, state, *, lape=None):
    """Fix metadata once. Recompute tokens with gradients for each trial."""
    shapes = [(k, v.shape) for k, v in state.items()]
    layout = pipe.prepare_state({k: v.detach().float() for k, v in state.items()}, lape=lape)
    n = len(layout[0].tokens)
    count = sum(int(w.mask.any(-1).sum()) for w in layout)
    auto = pipe.model.autoencoder
    encode = inspect.unwrap(type(auto).batch_encode)

    def window(x, w):
        return encode(auto, [x], [w.pos], batch_size=1, signals=[w.signals])[0]

    def embed(changed):
        if [(k, v.shape) for k, v in changed.items()] != shapes:
            raise ValueError("State layout changed")
        tokens, _, _ = pipe.tokenizer.tokenize({k: v.float() for k, v in changed.items()})
        if len(tokens) != count or not 0 <= len(layout)*n-count < n:
            raise ValueError("Token count differs from fixed layout")
        parts = F.pad(tokens, (0, 0, 0, len(layout)*n-count)).view(len(layout), n, -1)
        valid = []
        for x, w in zip(parts.unbind(), layout):
            z = checkpoint(window, x, w, use_reentrant=False, preserve_rng_state=False)
            valid.append(z[w.mask.any(-1).to(z.device)].float().cpu())
        return torch.cat(valid).mean(0)
    return embed


def optimize(state, encoder, bank, source, target, steps, *, public=False):
    """Replay an explicit update count. Return the final state and all ranks."""
    if (bank.ndim != 2 or source == target or not 0 <= source < len(bank)
            or not 0 <= target < len(bank) or steps < 1
            or not torch.isfinite(bank).all() or not bank.norm(dim=1).all()):
        raise ValueError("Expected distinct indices, valid vectors and a positive step count")
    base = {k: v.detach().double() for k, v in state.items()}
    orbit = Orbit(base, public=public)
    adam = torch.optim.Adam(orbit.parameters(), lr=.05)
    bank = bank.detach().to(dtype=torch.float64 if public else torch.float32)
    unit = F.normalize(bank.double(), dim=1)
    trace = []
    for i in range(steps + 1):
        adam.zero_grad(set_to_none=True)
        changed, _ = orbit(base)
        e = encoder(changed).to(bank)
        if e.shape != bank[source].shape or not torch.isfinite(e).all() or not e.norm():
            raise ValueError("Invalid embedding")
        scores = unit @ F.normalize(e.detach().double(), dim=0)
        if not i and scores[source] <= 1 - 1e-5:
            raise ValueError("Source embedding does not match bank")
        trace.append(dict(step=i, rank=1+int((scores > scores[target]).sum()),
                          cosine=float(scores[target])))
        if i < steps:
            loss = -F.cosine_similarity(e, bank[target], dim=0)
            if not loss.requires_grad:
                raise ValueError("Encoder detached the embedding")
            gradients = torch.autograd.grad(loss, tuple(orbit.parameters()), allow_unused=True)
            for param, grad in zip(orbit.parameters(), gradients):
                if grad is None or not torch.isfinite(grad).all() or not grad.any():
                    raise ValueError("Missing or invalid search direction")
                param.grad = grad
            adam.step()
    return {k: v.detach() for k, v in changed.items()}, trace
