"""Final LayerNorm controls for the revised controlled transfer experiments."""

import math

import torch
from torch import nn

from downstream.representation_plane import _correlation


def _validate(layer, width):
    if (not isinstance(layer, nn.LayerNorm) or layer.normalized_shape != (width,)
            or layer.weight is None or layer.bias is None):
        raise ValueError("Expected a matching affine final LayerNorm")


@torch.no_grad()
def control(inputs, layer, mode, donor=None):
    """Normalize before changing affine terms, preserving the recipient epsilon."""
    if inputs.ndim < 2 or not inputs.numel() or not inputs.is_floating_point():
        raise ValueError("Expected nonempty floating-point tokens with channels last")
    _validate(layer, inputs.size(-1))
    normalized = nn.functional.layer_norm(inputs.float(), layer.normalized_shape, eps=layer.eps)
    return _affine(normalized, layer, mode, donor)


@torch.no_grad()
def video_control(inputs, layer, mode, donor=None):
    """Use four frames of channel-last patch inputs per video."""
    if inputs.ndim != 5 or inputs.shape[1:4] != (4, 14, 14):
        raise ValueError("Expected four 14-by-14 frames per clip")
    normalized = control(inputs, layer, "noaffine")
    return _affine(normalized.mean((2, 3)).mean(1), layer, mode, donor)


def _affine(normalized, layer, mode, donor):
    if mode == "swap":
        _validate(donor, normalized.size(-1))
    elif donor is not None or mode not in ("native", "nogamma", "nobeta", "noaffine"):
        raise ValueError("Provide a donor only for swap")
    source = donor if mode == "swap" else layer
    if mode not in ("nogamma", "noaffine"):
        normalized = normalized * source.weight.to(normalized)
    if mode not in ("nobeta", "noaffine"):
        normalized = normalized + source.bias.to(normalized)
    if not torch.isfinite(normalized).all():
        raise ValueError("Nonfinite features")
    return normalized


@torch.no_grad()
def patch_inputs(forward_features, layer, batch, *, repeat_last=False):
    """Verify the supplied endpoint against a frozen encoder's 14-by-14 output."""
    captures = []

    def observe(_, args, output):
        if output.ndim == 3:
            captures.append(args[0].detach().clone())

    handle = layer.register_forward_hook(observe)
    try:
        actual = forward_features(batch)
    finally:
        handle.remove()
    if not captures or (len(captures) > 1 and not repeat_last):
        raise ValueError("Ambiguous or absent final patch normalization")
    tokens = captures[-1]
    if (tokens.size(0) != len(batch) or tokens.size(1) < 196
            or actual.shape != (len(batch), tokens.size(-1), 14, 14)):
        raise ValueError("Expected 196 spatial tokens after optional prefixes")
    patches = tokens[:, -196:].reshape(len(batch), 14, 14, -1)
    reference = control(patches, layer, "native")
    if not torch.allclose(actual.float().movedim(1, -1), reference, atol=1e-5, rtol=1e-5):
        raise ValueError("Selected LayerNorm does not reproduce the encoder output")
    return patches


def norm_summary(rows, task):
    """Pair the 30 single-stream methods with their own raw and standardized scores."""
    code, prefix = {"ade20k": ("ade", "A"), "nyuv2": ("nyu", "N"), "ssv2": ("ssv2", "S")}[task]
    prefix += "_truth"
    keys = {("v3", prefix): "raw", ("v3", prefix + "_std"): "standardized"}
    for suffix in ("noaffine", "nogamma", "nobeta", "affine23", "affine17", "native"):
        keys["gauge", prefix + "_" + suffix] = {"affine17": "SwAV", "affine23": "DINO"}.get(suffix, suffix)
    arms = {key: {} for key in keys.values()}
    for row in rows:
        if (row["epoch"], row["seed"], row["task"]) != ("300", "0", code):
            continue
        arm = keys.get((row["set"], row["recipe"]))
        if arm is None:
            continue
        method, score = row["method"], float(row["value"])
        if not method or method in arms[arm] or not math.isfinite(score):
            raise ValueError("Invalid or duplicate method score")
        arms[arm][method] = score
    raw = arms.pop("raw")
    standard = arms.pop("standardized")
    if len(raw) != 32 or raw.keys() != standard.keys():
        raise ValueError("Expected both reference arms for 32 methods")
    methods = set(raw) - {"CMC", "SplitBrain"}
    if len(methods) != 30 or any(scores.keys() != methods for scores in arms.values()):
        raise ValueError("Expected identical sets of 30 methods for all final LayerNorm controls")

    def vector(scores):
        return [scores[name] for name in sorted(methods)]

    return {key: dict(scores=scores, raw=_correlation(vector(scores), vector(raw)),
                      standardized=_correlation(vector(scores), vector(standard)))
            for key, scores in arms.items()}
