"""Appendix H controls for the ordered public checkpoint panel."""

import hashlib
import json
import re

import torch

from .arxiv54 import DATA, _rows


def inventory(root=DATA):
    rows = _rows(root, "public_models", 36)
    for i, r in enumerate(rows):
        if (
            r["index"] != str(i)
            or not 0 < int(r["parameters"]) <= 400_000_000
            or r["copies"] not in {"yes", "no"}
            or not all(
                re.fullmatch("[0-9a-f]{64}", r[k])
                for k in ("sha256", "config_sha256", "order_sha256")
            )
        ):
            raise ValueError(f"Invalid public model at {i}")
    if any(len({r[k] for r in rows}) != 36 for k in ("name", "sha256")):
        raise ValueError("Repeated model")
    return rows


def ordered(state, order, row):
    """Validate the module order independently of file storage order."""
    keys = list(order)
    digest = hashlib.sha256(
        json.dumps(keys, separators=(",", ":")).encode()
    ).hexdigest()
    if (
        digest != row["order_sha256"]
        or len(keys) != len(state)
        or set(keys) != set(state)
    ):
        raise ValueError("Checkpoint key order mismatch")
    if sum(t.numel() for t in state.values() if t.is_floating_point()) != int(
        row["parameters"]
    ):
        raise ValueError("Floating parameter count mismatch")
    return {k: state[k] for k in keys}


def _blocks(state, cfg):
    pattern = re.compile(
        r"(?:\w+\.)?encoder\.(?:layer\.(\d+)|layers\.(\d+)\.blocks\.(\d+)|stages\.(\d+)\.layers\.(\d+))\.|vision_model\.encoder\.layers\.(\d+)\."
    )
    found = {
        m[0]: tuple(map(int, filter(None, m.groups())))
        for k in state
        if (m := pattern.match(k))
    }
    if "depths" in cfg:
        expected = {(i, j) for i, d in enumerate(cfg["depths"]) for j in range(d)}
    else:
        expected = {(i,) for i in range(cfg["num_hidden_layers"])}
    if not found or len(found) != len(expected) or set(found.values()) != expected:
        raise ValueError("Incorrect encoder layout")
    return found


def permute(state, cfg, index, level=100):
    """Reindex hidden channels and heads without touching text or task outputs."""
    if level not in (10, 50, 100):
        raise ValueError("Expected 10, 50 or 100 percent")
    cfg = cfg.get("vision_config", cfg)
    blocks = _blocks(state, cfg)
    rng = torch.Generator().manual_seed(20261211 + 1000 * index + level)
    out = dict(state)

    def draw(width):
        if width < 2:
            raise ValueError("No movable pair")
        k = max(2, round(width * level / 100))
        chosen = torch.randperm(width, generator=rng)[:k]
        p = torch.arange(width)
        while True:
            dest = torch.randperm(k, generator=rng)
            if torch.all(dest != torch.arange(k)):
                p[chosen] = chosen[dest]
                return p

    def select(key, order, axis=0):
        if state[key].size(axis) != len(order):
            raise ValueError(f"Unexpected axis length for {key}")
        out[key] = state[key].index_select(axis, order)

    def units(name, order):
        select(name + ".weight", order)
        if name + ".bias" in state:
            select(name + ".bias", order)

    tables = [k for k in state if k.endswith("relative_position_bias_table")]
    shared = [k for k in tables if not k.startswith(tuple(blocks))]
    common = draw(state[shared[0]].size(1)) if shared else None
    for key in shared:
        select(key, common, 1)

    for b, location in blocks.items():
        if ".stages." in b and b + "pwconv1.weight" not in state:
            bit = b + "conv1.weight" in state
            first = b + ("conv1" if bit else "layer.0.convolution")
            second = b + ("conv2.weight" if bit else "layer.1.convolution.weight")
            width = len(state[first + ".weight"])
            groups = (
                cfg.get("num_groups", 32) if bit else width // state[second].size(1)
            )
            local = draw(width // groups)
            perm = torch.arange(width).view(groups, -1)[:, local].flatten()
            units(first, perm)
            if bit:
                units(
                    b
                    + (
                        "norm2"
                        if cfg.get("layer_type", "preactivation") == "preactivation"
                        else "norm1"
                    ),
                    perm,
                )
            else:
                norm = b + "layer.0.normalization"
                units(norm, perm)
                select(norm + ".running_mean", perm)
                select(norm + ".running_var", perm)
            select(second, perm if bit else local, 1)
            continue

        for left, right in (
            ("intermediate.dense", "output.dense"),
            ("mlp.fc1", "mlp.fc2"),
            ("pwconv1", "pwconv2"),
        ):
            if b + left + ".weight" in state:
                perm = draw(len(state[b + left + ".weight"]))
                units(b + left, perm)
                select(b + right + ".weight", perm, 1)
                break
        else:
            raise ValueError(f"Missing hidden projection in {b}")
        if ".stages." in b:
            continue

        if b + "self_attn.q_proj.weight" in state:
            prefix = b + "self_attn."
            qkv = ["q_proj", "k_proj", "v_proj"]
            output = prefix + (
                "out_proj.weight"
                if prefix + "out_proj.weight" in state
                else "o_proj.weight"
            )
        else:
            prefix = b + (
                "attention.self." if len(location) == 2 else "attention.attention."
            )
            qkv = ["query", "key", "value"]
            output = b + "attention.output.dense.weight"
        heads = (
            cfg.get("num_heads", [3, 6, 12, 24])[location[0]]
            if len(location) == 2
            else cfg.get("num_attention_heads", 12)
        )
        perm = draw(heads) if common is None else common
        channels = torch.arange(state[output].size(1)).view(heads, -1)[perm].flatten()
        for key in qkv:
            units(prefix + key, channels)
        select(output, channels, 1)
        for key in tables:
            if key.startswith(b):
                select(key, perm, 1)
    return out


def spectral(state, index):
    """Replace singular vectors of eligible floating weights, including heads."""
    out = dict(state)
    changed = False
    for pos, (key, w) in enumerate(state.items()):
        if not (
            key.endswith(".weight")
            and w.is_floating_point()
            and w.ndim >= 2
            and w.size(0) > 1
            and w[0].numel() > 1
        ):
            continue
        m = w.double().flatten(1)
        s = torch.linalg.svdvals(m)
        rng = torch.Generator().manual_seed((20261219 + index) * 10000 + pos)
        bases = []
        for n in m.shape:
            q, r = torch.linalg.qr(
                torch.randn(n, len(s), generator=rng, dtype=torch.double)
            )
            bases.append(q * r.diagonal().sign())
        out[key] = ((bases[0] * s) @ bases[1].T).reshape_as(w).to(w.dtype)
        changed = True
    if not changed:
        raise ValueError("No eligible weight matrices")
    return out


def load(path, config, order, row):
    """Read a local, pinned checkpoint on CPU. Never execute Hub code."""
    for file, field in ((path, "sha256"), (config, "config_sha256")):
        digest = hashlib.sha256()
        with file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != row[field]:
            raise ValueError(f"Wrong {field}")
    if json.loads(config.read_bytes())["model_type"] != row["family"]:
        raise ValueError("Wrong model family")
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path), device="cpu")
    elif path.suffix == ".bin":
        state = torch.load(path, map_location="cpu", weights_only=True)
    else:
        raise ValueError("Expected .safetensors or .bin")
    return ordered(state, order, row)


def rescale(state, factor, eps=1e-12):
    """Return adjusted ViT weights and the reference model's LayerNorm epsilon."""
    from .directed import _blocks as split_blocks
    from .directed import _global

    if factor not in (0.5, 2, 4):
        raise ValueError("Expected a recorded scale")
    return _global(state, *split_blocks(state), factor), eps / factor**2
