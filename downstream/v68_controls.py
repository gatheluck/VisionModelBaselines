"""Reconstruct Tables 46–48 and the rectangular ViT input for v68."""

import math

from downstream.arxiv54 import _rows
from downstream.arxiv68 import DATA


def add_positions(patches, grid, cls, pos):
    """Keep the prefix at index zero, interpolating only the learned spatial positions."""
    import torch
    import torch.nn.functional as F

    h, w = grid
    batch, count, width = patches.shape
    if h <= 0 or w <= 0 or h * w != count:
        raise ValueError("Grid and patch tokens disagree")
    if cls is not None and cls.shape != (1, 1, width):
        raise ValueError("Expected one shared class token")
    if pos is not None:
        if pos.ndim != 3 or pos.shape[0] != 1 or pos.shape[2] != width:
            raise ValueError("Expected shared positions matching the embedding width")
        if cls is not None:
            cls = cls + pos[:, :1].to(cls)
            pos = pos[:, 1:]
        side = math.isqrt(pos.shape[1])
        if not side or side * side != pos.shape[1]:
            raise ValueError("Expected a square learned position grid")
        image = pos.transpose(1, 2).reshape(1, width, side, side)
        resized = F.interpolate(image, size=grid, mode="bicubic", align_corners=False)
        patches = patches + resized.flatten(2).transpose(1, 2).to(patches)
    if cls is None:
        return patches
    return torch.cat((cls.expand(batch, -1, -1), patches), dim=1)


def read():
    return _rows(DATA, "readouts", 2484)


def panels_for(rows):
    """Pair the standard and matched-epsilon measurements."""
    panels = {}
    for row in rows:
        task, condition, method, eps = (row[k] for k in ("task", "condition", "method", "eps"))
        special = method in ("VAE", "Colorization", "Rotation")
        if eps not in (("1e-5", "1e-6") if special else ("own",)):
            raise ValueError("Unexpected LayerNorm epsilon")
        scores = panels.setdefault((task, condition, eps == "1e-5"), {})
        value = float(row["score"])
        if method in scores or not math.isfinite(value) or value < 0:
            raise ValueError("Duplicate or invalid score")
        scores[method] = value

    for task in ("ade", "nyu", "ssv2"):
        for arm in ("raw", "std"):
            extras = panels.pop((task, arm, True), {})
            if set(extras) != {"VAE", "Colorization", "Rotation"}:
                raise ValueError("Missing standalone references")
            panels[task, arm, True] = {**panels[task, arm, False], **extras}

    return panels


def replay(rows):
    """Use each condition's eligible population and the corresponding raw/std epsilon."""
    from downstream.intervention_tables import AFFINE, DISPLAY, compare

    panels = panels_for(rows)
    methods = {r["method"] for r in _rows(DATA, "controlled", 96)}
    reference = _rows(DATA, "interventions", 78)
    if len(panels) != len(reference) + 6:
        raise ValueError("Unexpected readout panel")
    for row in reference:
        task, name = row["task"], row["condition"]
        standalone = name in ("raw", "std")
        expected = methods - {"CMC", "SplitBrain"} if name in AFFINE else methods
        scores = panels.get((task, name, standalone), {})
        if set(scores) != expected or int(row["methods"]) != len(scores):
            raise ValueError("Unexpected method population")
        a, b = compare(panels[task, "raw", standalone], panels[task, "std", standalone], scores)
        values = [f"{a:.2f}", f"{b:.2f}"] + [
            format(scores[m], ".3f" if task == "nyu" else ".2f") for m in DISPLAY]
        if values != [row[k] for k in ("rho_raw", "rho_standard", *DISPLAY)]:
            raise ValueError(f"Readout mismatch for {task}/{name}: {values}")
    return len(reference) * (len(DISPLAY) + 2)


if __name__ == "__main__":
    print(f"Verified {replay(read())} intervention values")
