"""Appendix H.14 family holdouts with size and matrix-rank covariates."""
import json

import numpy as np

from downstream.agreement_plane import _predict
from downstream.arxiv54 import DATA, _rows, geometry
from downstream.representation_plane import _correlation, percentile_rank

RANKS = ("log_effective_rank", "log_stable_rank")


def _fit(rows, task, local, omit=()):
    sample = [r for r in rows if r[task] and r["family"] not in omit]
    families = np.array([r["family"] for r in sample])
    target = np.array([float(r[task]) for r in sample])
    if task == "nyuv2":
        target *= -1
    keys = ("image_agreement", "patch_agreement", "parameters", *RANKS)
    vectors = {key: np.array([float(r[key]) for r in sample]) for key in keys}
    result = {"n": len(sample)}
    for label, fields in (("agreement", keys[:2]), ("parameters", keys[:3]),
                          *((key, (*keys[:3], key)) for key in RANKS)):
        columns = [vectors[key] for key in fields]
        prediction = np.empty(len(sample))
        if not local:
            design = np.column_stack([np.ones(len(sample)), *map(percentile_rank, columns)])
            y = percentile_rank(target)
        for group in np.unique(families):
            test = families == group
            train = ~test
            if local:
                prediction[test] = _predict(columns, target, train, test)
            else:
                weights = np.linalg.lstsq(design[train], y[train], rcond=None)[0]
                prediction[test] = design[test] @ weights
        result[label] = float(_correlation(prediction, target))
    return result


def report(root=DATA):
    geometry(root)
    rows = [r for r in _rows(root, "plane", 105) if r["model"] != "LeNet-5"]
    meta = _rows(root, "plane_ranks", 104)
    if [r["model"] for r in rows] != [r["model"] for r in meta]:
        raise ValueError("Unaligned matrix summaries")
    for row, entry in zip(rows, meta):
        if int(entry["parameters"]) <= 0:
            raise ValueError("Expected positive parameter count")
        for key in RANKS:
            value = float(entry[key])
            if not np.isfinite(value) or value > 0:
                raise ValueError("Expected finite log rank fractions")
        row.update({k: entry[k] for k in ("parameters", *RANKS)})
    tasks = ("imagenet", "coco", "ade20k", "nyuv2", "ssv2")
    result = {mode: {task: _fit(rows, task, mode == "local") for task in tasks}
              for mode in ("global", "local")}
    result["omit"] = {}
    for name in ("supervised", "vssl", "both"):
        omit = ("supervised", "vssl") if name == "both" else (name,)
        fit = _fit(rows, "nyuv2", False, omit)
        result["omit"][name] = fit["parameters"] - fit["agreement"]
    return result


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
