"""Recalculate v68 Figure 7 and Tables 34 and 35 from agreement observations."""

import json
from pathlib import Path

import numpy as np

from downstream.agreement_plane import _column, _local, _matrix, _select
from downstream.arxiv54 import TASKS, _rows
from downstream.representation_nested import analyze
from downstream.representation_plane import _correlation, fit_task, rotate_directions

DATA = Path(__file__).resolve().parents[1] / "docs" / "arxiv68"
PATCH_REFERENCE = "pi3"
PROTOCOL_F = {
    "CroCo v2", "DUSt3R", "VGGT", "VGGT-Omega", "DA3", PATCH_REFERENCE, "MASt3R",
    "StreamVGGT", "V-DPM", "Deja View", "DiT-XL/2", "VideoMAE", "V-JEPA 2.1-g",
    "V-JEPA 2 (ViT-L)", "Wan2.2", "HunyuanVideo-1.5", "LTX-2.3", "CLIP", "SigLIP 2-G",
}


def _observations(root):
    rows = _rows(root, "plane", 97)
    models = [r["model"] for r in rows]
    families = np.array([r["family"] for r in rows])
    if len(set(models)) != 97 or len(set(families)) != 7 or "DINOv3-7B" in models:
        raise ValueError("Expected 97 models from seven families, excluding the image reference")
    if {r["model"] for r in rows if r["protocol"] == "F"} != PROTOCOL_F or any(
            r["protocol"] not in {"A", "F"} for r in rows):
        raise ValueError("Expected the 19 protocol F models and 78 ASIS observations")
    scores = {}
    for task in TASKS:
        missing = {"HunyuanVideo-1.5"} if task == "ssv2" else set()
        if {r["model"] for r in rows if not r[task]} != missing:
            raise ValueError(f"Unexpected exclusions for {task}")
        values = np.array([float(r[task]) if r[task] else np.nan for r in rows])
        if np.isfinite(values).sum() != len(rows) - len(missing) or np.any(values < 0):
            raise ValueError(f"Invalid scores for {task}")
        scores[task] = -values if task == "nyuv2" else values

    candidates = _rows(root, "plane_candidates", 133)
    names = [r["model"] for r in candidates]
    if len(set(names)) != 133 or not set(models) <= set(names):
        raise ValueError("Patch candidates must be unique and include all models")
    expected = dict(zip(models, families))
    expected["pixels (32x32 blocks)"] = ""
    expected["DINOv3-7B"] = "VSSL"
    for clip in ("CLIP / ViT-B/32", "CLIP / ViT-B/16 (CTRL 300)"):
        expected[clip] = "VSSL|VLM, MLLM and Other Models"
    controls = set(names) - set(expected)
    if len(controls) != 32 or not all(m.endswith(" (CTRL 300)") for m in controls):
        raise ValueError("Expected 32 CTRL candidates besides the dual-family CLIP control")
    if any(r["blocked"] != expected.get(r["model"], "VSSL") for r in candidates):
        raise ValueError("Incorrect family exclusion")
    matrix = _matrix(candidates, models)
    square = matrix[[names.index(m) for m in models]]
    if not np.array_equal(square, square.T) or not (square.diagonal() == 1).all():
        raise ValueError("Model agreement must be symmetric with unit diagonal")
    return np.array(models), families, _column(rows, "image_agreement"), scores, candidates, matrix


def fixed(root=DATA):
    """Keep both references outside the fits. Rotate angles for display only."""
    models, families, x, scores, candidates, matrix = _observations(root)
    keep = models != PATCH_REFERENCE
    x, families = x[keep], families[keep]
    reference = next(i for i, r in enumerate(candidates) if r["model"] == PATCH_REFERENCE)
    y = matrix[reference, keep]
    fits = {}
    for task, values in scores.items():
        target = values[keep]
        fits[task] = fit_task(x, y, target, families, valid=np.isfinite(target))

    result = rotate_directions(fits, rotation_degrees=-fits["imagenet"]["theta"])
    result.update(models=models[keep].tolist(), spearman_x_y=_correlation(x, y))
    for task, fit in fits.items():
        ids = fit["indices"]
        values = scores[task][keep][ids]
        groups = families[ids]
        result["tasks"][task].update(
            n=fit["n"], rho_x=fit["rho_x"], rho_xy=fit["rho_xy"],
            refits={f["family"]: f["theta"] + result["display_rotation_deg"] for f in fit["folds"]},
            local_x=_local([x[ids]], values, groups),
            local_xy=_local([x[ids], y[ids]], values, groups),
        )
    return result


def nested(root=DATA):
    """Return predictions in plane.csv order, now including the fixed patch reference."""
    models, families, x, scores, candidates, matrix = _observations(root)
    return {task: _select(x, scores[task], families, models, candidates, matrix)
            for task in ("ade20k", "nyuv2")}


def additional(root=DATA):
    """Appendix D: compare dense images and estimate axes without fixed references."""
    models, families, _, scores, candidates, matrix = _observations(root)
    rows = _rows(root, "plane_centered", len(models))
    if [r["model"] for r in rows] != models.tolist():
        raise ValueError("Centered observations must follow the model order")
    names = [r["model"] for r in candidates]
    subset = matrix[[names.index(m) for m in models]]
    pcoa = analyze({
        "model_ids": models, "families": families,
        "patch_raw": subset, "patch_pc": _matrix(rows, models.tolist()),
        "ade20k": scores["ade20k"], "nyuv2": -scores["nyuv2"],
    })
    keep = models != PATCH_REFERENCE
    reference = matrix[names.index(PATCH_REFERENCE), keep]
    return {
        "reference_free": pcoa["tasks"],
        "dense_rho": {task: _correlation(reference, _column(rows, task + "_patches")[keep])
                      for task in ("ade20k", "nyuv2")},
    }


def size_controls(root=DATA):
    """Fit the Appendix H.14 controls with the fixed patch reference excluded."""
    from downstream.feature_invariance import compare_transforms
    from downstream.parameter_plane import RANKS, _fit

    models, _, _, _, candidates, matrix = _observations(root)
    patch = next(i for i, r in enumerate(candidates) if r["model"] == PATCH_REFERENCE)
    rows = [r for r in _rows(root, "plane", 97) if r["model"] != PATCH_REFERENCE]
    meta = _rows(root, "plane_controls", 96)
    for r, c, y in zip(rows, meta, matrix[patch, models != PATCH_REFERENCE], strict=True):
        if r["model"] != c["model"] or int(c["parameters"]) <= 0:
            raise ValueError("Expected aligned model labels and positive parameter counts")
        ranks = np.array([float(c[k]) for k in RANKS])
        if not np.isfinite(ranks).all() or np.any(ranks > 0):
            raise ValueError("Expected finite log rank fractions")
        r.update(c, patch_agreement=y)
    result = {mode: {task: _fit(rows, task, mode == "local") for task in TASKS}
              for mode in ("global", "local")}
    result["max_rank_gain"] = {
        mode: max(row[field] - row["parameters"] for row in tasks.values() for field in RANKS)
        for mode, tasks in result.items()
    }
    result["omit"] = {}
    for name, omit in (("supervised", ("Supervised Models",)), ("vssl", ("VSSL",)),
                       ("both", ("Supervised Models", "VSSL"))):
        fit = _fit(rows, "nyuv2", False, omit)
        result["omit"][name] = fit["parameters"] - fit["agreement"]
    result["transforms"] = compare_transforms(rows, meta, TASKS)
    return result


if __name__ == "__main__":
    print(json.dumps({"fixed": fixed(), "nested": nested(), **additional(),
                      "size_controls": size_controls()}, allow_nan=False, indent=2))
