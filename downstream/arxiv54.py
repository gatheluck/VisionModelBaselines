"""Reconstruct the revised study's comparisons from published observations."""

import argparse
import csv
import json
import math
import statistics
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


def extended(root, *, models=MODELS):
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
        scores = [float(r[m]) for m in models]
        if label[-1:] not in ("↑", "↓") or not all(math.isfinite(s) and s >= 0 for s in scores):
            raise ValueError("Invalid metric direction or score")
        quality = [1 / (1 + s) if label.endswith("↓") else s / 100 for s in scores]
        best = max(quality)
        if not best:
            raise ValueError("Cannot normalize an all-zero setting")
        values[key] = {m: q / best for m, q in zip(models, quality)}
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


def detector_learned(losses, precision):
    """Appendix D: use the best later epoch and a strict one percent cutoff."""
    from decimal import Decimal, InvalidOperation

    rounded = precision in ("0.0001", "sampled-step mean")
    if len(losses) != 12 or not rounded and precision not in ("interval", "record"):
        raise ValueError("Expected twelve detector losses with known precision")
    try:
        values = [Decimal(str(x)) for x in losses]
    except InvalidOperation as exc:
        raise ValueError("Malformed detector loss") from exc
    if any(not v.is_finite() or v < 0 for v in values) or values[0] == 0:
        raise ValueError("Invalid detector loss")
    margin = values[0] * Decimal(".99") - min(values[1:])
    if rounded and abs(margin) <= Decimal(".0000995"):
        raise ValueError("Insufficient precision to decide detector inclusion")
    return margin > 0


def detector_mask(root):
    decisions = {}
    for row in _rows(root, "plane_coco_losses", 105):
        model = row["model"]
        if not model or model in decisions:
            raise ValueError("Expected unique detector identities")
        decisions[model] = detector_learned(
            [row[f"epoch{i}"] for i in range(1, 13)], row["precision"])
    return decisions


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
    decisions = detector_mask(root)
    if set(decisions) != {row["model"] for row in rows}:
        raise ValueError("Detector histories do not match the population")
    failed = {model for model, learned in decisions.items() if not learned}
    report = {}
    for task in TASKS:
        excluded = failed if task == "coco" else set()
        if {r["model"] for r in rows if not r[task]} != excluded:
            raise ValueError(f"Unexpected missing scores for {task}")
        report[task] = fit_task(x, y, [float(r[task] or "nan") for r in rows], families,
                                lower_is_better=task == "nyuv2", valid=[bool(r[task]) for r in rows])
    return report


# Metric columns are in the order used by Table 30.
_SCALE = ("DINOv3-B", "DINOv3-L", "DINOv3-H", "DINOv3-7B")
_METRICS = {
    "ImageNet-1K": ("imagenet_top1", "imagenet_top5"),
    "COCO": ("coco_ap",),
    "ADE20K": ("ade20k_miou", "ade20k_pacc"),
    "NYUv2": ("nyuv2_rmse", "nyuv2_absrel"),
    "SSv2": ("ssv2_top1", "ssv2_top5"),
}


def _check_estimate(row, samples, precision):
    mean = statistics.mean(samples)
    deviation = statistics.stdev(samples)
    expected = row["mean"], row["std"]
    actual = (f"{mean:.{precision}f}", f"{deviation:.{precision}f}")
    if actual != expected:
        raise ValueError(f"Probe results differ: {row} versus {actual}")


def _verify_probes(root, unified, *, omit=()):
    cells = {(r["model"], r["task"], r["method"]): r for r in unified
             if r["method"] in ("LP", "AP")}
    groups = {key: {} for key in cells}
    for model in _SCALE:
        for task in _METRICS:
            groups.setdefault((model, task, "LP"), {})

    trials = _rows(root, "probe_trials", 195)
    trials = [r for r in trials if r["model"] not in omit]
    for trial in trials:
        model, task, method, seed = (trial[k] for k in ("model", "task", "method", "seed"))
        group = groups.get((model, task, method))
        if group is None or seed not in ("0", "1", "2") or seed in group:
            raise ValueError(f"Unexpected or repeated probe run: {trial}")
        if task == "NYUv2":
            pixels = int(trial["valid_pixels"])
            if pixels <= 0 or trial["score"]:
                raise ValueError("Depth requires pooled squared error and a valid pixel count")
            score = math.sqrt(float(trial["squared_error"]) / pixels)
        else:
            if trial["squared_error"] or trial["valid_pixels"]:
                raise ValueError("Depth statistics in a non-depth run")
            score = float(trial["score"])
        secondary = trial["secondary"]
        scaled = model in _SCALE and method == "LP" and task != "COCO"
        if bool(secondary) != scaled:
            raise ValueError(f"Incorrect secondary metric for {trial}")
        values = (score, float(secondary)) if scaled else (score,)
        if not all(math.isfinite(v) and v >= 0 for v in values):
            raise ValueError("Invalid probe score")
        group[seed] = values

    scaling = _rows(root, "scaling", 36)
    by_metric = {(r["model"], r["metric"]): r for r in scaling}
    for key, group in groups.items():
        model, task, method = key
        precision = 3 if task == "NYUv2" else 2
        if key in cells:
            _check_estimate(cells[key], [v[0] for v in group.values()], precision)
        if model in _SCALE and method == "LP":
            for i, metric in enumerate(_METRICS[task]):
                row = by_metric.get((model, metric))
                if row is None:
                    raise ValueError(f"Missing scaling result for {model} {metric}")
                _check_estimate(row, [v[i] for v in group.values()], precision)
    adaptations = _rows(root, "adaptation_trials", 105)
    adapted = {(r["model"], r["task"], r["method"]): r for r in unified
               if r["method"] in ("LoRA", "DPT")}
    runs = {key: {} for key in adapted}
    adaptations = [r for r in adaptations if r["model"] not in omit]
    for row in adaptations:
        key = row["model"], row["task"], row["method"]
        seed = row["seed"]
        value = float(row["score"])
        if (key not in runs or seed not in ("0", "1", "2") or seed in runs[key]
                or not 0 <= value < math.inf):
            raise ValueError(f"Unexpected or repeated adaptation trial: {row}")
        runs[key][seed] = value
    for key, item in adapted.items():
        _check_estimate(item, list(runs[key].values()), 3 if key[1] == "NYUv2" else 2)
    return {"probe_runs": len(trials), "adaptation_runs": len(adaptations),
            "verified_figure3_cells": len(cells) + len(adapted),
            "verified_probe_cells": {"figure3": len(cells), "table30": len(scaling)}}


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
    return {**_verify_probes(root, unified), "first": ranking(root)[0], "unified_cells": len(unified),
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
