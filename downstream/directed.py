"""Directed nearest-neighbor experiments on ViT weight embeddings (H.9–10)."""
import copy
import inspect
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .retrieval_panel import control_plan
from .weight_features import _affine, _blocks as fused_blocks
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
    move, trace = fit_orbit(state, encoder, bank, source, target, steps, public=public)
    with torch.no_grad():
        return move({k: v.detach().double() for k, v in state.items()})[0], trace


def _validate(bank, source, target, steps):
    if (bank.ndim != 2 or source == target or not 0 <= source < len(bank)
            or not 0 <= target < len(bank) or steps < 1
            or not torch.isfinite(bank).all() or not bank.norm(dim=1).all()):
        raise ValueError("Expected distinct indices, valid vectors and a positive step count")


def fit_orbit(state, encoder, bank, source, target, steps, *, public=False):
    """Keep the fitted parameters for replay and controls."""
    _validate(bank, source, target, steps)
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
    return orbit.requires_grad_(False), trace


@torch.no_grad()
def control(orbit, heads, kind, seed=None):
    """Draw an H.9 control in the original CPU generator order."""
    depth, width = orbit.qk.shape
    if orbit.public or heads < 1 or width % heads:
        raise ValueError("Expected fused attention with equal-width heads")
    if kind != "mean" and (kind not in ("sign", "permute", "scalar") or not isinstance(seed, int)):
        raise ValueError("Expected a control name and integer seed")
    out = copy.deepcopy(orbit).requires_grad_(False)
    rng = torch.Generator()
    if kind != "mean":
        rng.manual_seed(seed)
    for param in (out.gains, out.qk.view(depth, heads, width//heads)):
        if kind == "mean":
            param.copy_(param.tanh().mean(-1, keepdim=True).atanh())
            continue
        if kind == "sign":
            values = param
        elif kind == "permute":
            order = torch.randperm(param.numel(), generator=rng)
            values = param.abs().flatten()[order].view_as(param)
        else:
            values = param.tanh().square().mean(-1, keepdim=True).sqrt().atanh()
        signs = torch.randint(2, values.shape, generator=rng).mul(2).sub(1)
        param.copy_(values * signs.to(param))
    return out


def fold(state):
    """Absorb both LayerNorm affine terms into their readers, keeping Q/K unbalanced."""
    _layout(state)
    out = state.copy()
    for prefix in fused_blocks(state):
        for layer, reader, w, b in _affine(state, prefix):
            out[reader + ".weight"], out[reader + ".bias"] = w, b
            out[layer + ".weight"] = torch.ones_like(state[layer + ".weight"])
            out[layer + ".bias"] = torch.zeros_like(state[layer + ".bias"])
    return out


@torch.no_grad()
def scale_ranks(state, encoder, bank, source, target):
    """H.10 scale-only ranks including the original source and tied targets."""
    _validate(bank, source, target, 1)
    root, blocks = _blocks(state)
    base = {k: v.double() for k, v in state.items()}
    unit = F.normalize(bank.double(), dim=1)
    result = {}
    for c in (.25, .5, 1., 2., 4.):
        e = encoder(_global(base, root, blocks, c)).to(unit)
        if e.shape != unit[target].shape or not torch.isfinite(e).all() or not e.norm():
            raise ValueError("Invalid embedding")
        scores = unit @ F.normalize(e, dim=0)
        if c == 1 and scores[source] <= 1 - 1e-5:
            raise ValueError("Source embedding does not match bank")
        result[c] = 1 + int((scores > scores[target]).sum())
    return result
