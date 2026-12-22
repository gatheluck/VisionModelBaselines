"""Reconstruct the revised study's comparisons from published observations."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "docs" / "arxiv54"
TASKS = ("imagenet", "coco", "ade20k", "nyuv2", "ssv2")
MODELS = ("DINOv3-7B", "VGGT-Ω", "RAEv2", "V-JEPA 2.1-g", "SigLIP 2-G")


def _rows(root, stem, count):
    with (root / (stem + ".csv")).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        if not fields or len(set(fields)) != len(fields):
            raise ValueError(f"Invalid header in {stem}")
        rows = list(reader)
    if len(rows) != count or any(None in r or None in r.values() for r in rows):
        raise ValueError(f"Expected {count} complete rows in {stem}")
    return rows


def ranks(values, *, lower=False):
    """Return competition ranks. The best value gets rank one."""
    if not values or not all(math.isfinite(v) for v in values):
        raise ValueError("Scores must be finite and nonempty")
    ordered = sorted(values, reverse=not lower)
    positions = {}
    for index, value in enumerate(ordered, 1):
        positions.setdefault(value, index)
    return [positions[v] for v in values]


def ranking(root):
    observations = _rows(root, "ranking_scores", 112)
    names = [row["model"] for row in observations]
    if len(set(names)) != 112:
        raise ValueError("Duplicate ranking label")
    asis = _rows(root, "asis", 114)

    def scores(row):
        return tuple(float(row[t]) for t in TASKS)

    source = [scores(r) for r in asis if r["model"] not in ("LeNet-5", "DINOv3 / ViT-B/16")]
    if sorted(source) != sorted(map(scores, observations)):
        raise ValueError("ASIS population differs from the ranking inputs")
    columns = [ranks([float(r[t]) for r in observations], lower=t == "nyuv2") for t in TASKS]
    means = [sum(row) / len(TASKS) for row in zip(*columns)]
    overall = ranks(means, lower=True)
    computed = {name: (rank, mean, *tasks)
                for name, rank, mean, *tasks in zip(names, overall, means, *columns)}
    reported = _rows(root, "rankings", 112)
    if set(names) != {r["model"] for r in reported}:
        raise ValueError("Ranking labels differ")
    for r in reported:
        if computed[r["model"]] != tuple(float(r[k]) for k in ("overall", "mean", *TASKS)):
            raise ValueError(f"Incorrect ranking for {r['model']}")
    return sorted(computed, key=computed.get)


def extended(root):
    """Return the relative radii in Figure 5 and counts including tied wins."""
    values = {}
    labels = {}
    wins = {track: Counter() for track in ("LP", "AP")}
    for r in _rows(root, "extended", 80):
        label, track = r["setting_metric"], r["method"]
        key = track, int(label.split(".")[0])
        if key in values or track not in wins or not 1 <= key[1] <= 40:
            raise ValueError("Expected one row per setting and probe")
        if labels.setdefault(key[1], label) != label:
            raise ValueError("Probe metrics disagree for the same setting")
        scores = [float(r[m]) for m in MODELS]
        if label[-1:] not in ("↑", "↓") or not all(math.isfinite(s) and s >= 0 for s in scores):
            raise ValueError("Invalid metric direction or score")
        quality = [1 / (1 + s) if label.endswith("↓") else s / 100 for s in scores]
        best = max(quality)
        if not best:
            raise ValueError("Cannot normalize an all-zero setting")
        values[key] = {m: q / best for m, q in zip(MODELS, quality)}
        wins[track].update(m for m, q in values[key].items() if q == 1)
    return values, wins


def video_context(model, tokens):
    """Make the v54 SSv2 AP context from [batch, time, patches, width]."""
    if model not in MODELS or tokens.ndim != 4 or min(tokens.shape) < 1:
        raise ValueError("Expected a known backbone and nonempty B,T,N,C patch tokens")
    if model in ("VGGT-Ω", "V-JEPA 2.1-g"):
        return tokens.flatten(1, 2)
    if tokens.shape[1] != 16:
        raise ValueError("Frame encoders require 16 frames")
    return tokens.mean(dim=2)


def geometry(root):
    """Fit the fixed references in Figure 7 with one family held out at a time."""
    from downstream.representation_plane import fit_task

    rows = _rows(root, "plane", 105)
    families = [r["family"] for r in rows]
    if len(set(families)) != 7:
        raise ValueError("Expected seven families")
    x = [float(r["image_agreement"]) for r in rows]
    y = [float(r["patch_agreement"]) for r in rows]
    if not all(0 <= a <= 1 for a in x + y):
        raise ValueError("Agreement outside [0, 1]")
    report = {}
    for task in TASKS:
        excluded = {"CaiT", "HighwayNet"} if task == "coco" else set()
        if {r["model"] for r in rows if not r[task]} != excluded:
            raise ValueError(f"Unexpected missing scores for {task}")
        report[task] = fit_task(x, y, [float(r[task] or "nan") for r in rows], families,
                                lower_is_better=task == "nyuv2", valid=[bool(r[task]) for r in rows])
    return report


def summary(root):
    unified = _rows(root, "unified", 85)
    expected = {(model, task, track) for model in MODELS
                for task in ("ImageNet-1K", "COCO", "ADE20K", "NYUv2", "SSv2")
                for track in ("LP", "AP", "DPT", "LoRA")
                if track != "DPT" or task in ("ADE20K", "NYUv2")}
    for row in unified:
        key = row["model"], row["task"], row["method"]
        if key not in expected or not all(0 <= float(row[k]) < math.inf for k in ("mean", "std")):
            raise ValueError(f"Invalid Unified observation {key}")
        expected.remove(key)
    lp, = [r for r in _rows(root, "frontier", 4) if r["method"] == "DINOv3-7B LP"]
    correct = float(lp["ssv2"]) * 5
    if not correct.is_integer() or not 0 <= correct <= 500:
        raise ValueError("Invalid matched subset score")
    return {"first": ranking(root)[0], "unified_cells": len(unified),
            "extended_wins": extended(root)[1], "ssv2_lp_correct": int(correct)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", action="store_true", help="include Figure 7 (requires NumPy)")
    args = parser.parse_args()
    result = summary(DATA)
    if args.geometry:
        result["geometry"] = {task: {k: d[k] for k in ("n", "theta", "rho_x", "rho_xy")}
                              for task, d in geometry(DATA).items()}
    print(json.dumps(result, ensure_ascii=False, indent=2))
