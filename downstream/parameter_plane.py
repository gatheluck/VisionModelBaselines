"""Appendix H.14 family holdouts with size and matrix-rank covariates."""
import json

import numpy as np

from downstream.agreement_plane import _predict
from downstream.arxiv54 import DATA, _rows, geometry
from downstream.representation_plane import _correlation, percentile_rank

RANKS = ("log_effective_rank", "log_stable_rank")


def _fit(rows, task, local, omit=(), fields_to_test=RANKS):
    sample = [r for r in rows if r[task] and r["family"] not in omit]
    families = np.array([r["family"] for r in sample])
    target = np.array([float(r[task]) for r in sample])
    if task == "nyuv2":
        target *= -1
    keys = ("image_agreement", "patch_agreement", "parameters", *fields_to_test)
    vectors = {key: np.array([float(r[key]) for r in sample]) for key in keys}
    result = {"n": len(sample)}
    for label, fields in (("agreement", keys[:2]), ("parameters", keys[:3]),
                          *((key, (*keys[:3], key)) for key in fields_to_test)):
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


def power_law(singular, mode):
    """Continuous Pareto sensitivity checks on one eligible weight matrix."""
    s = np.asarray(singular, dtype=float)
    if (s.ndim != 1 or len(s) < 32 or not np.isfinite(s).all() or np.any(s < 0)
            or mode not in ("left", "two_sided", "fixed")):
        raise ValueError("Expected a valid spectrum and a known fitting rule")
    logx = 2 * np.log(np.sort(s[s > 0]))
    n = len(logx)
    if n < 2 or logx[-1] == logx[0]:
        raise ValueError("Degenerate spectrum")
    last = int(.8 * (n-1))
    best = np.inf
    for i in ([last] if mode == "fixed" else range(last+1)):
        tail = logx[i:] - logx[i]
        if tail[-1] == 0:
            continue
        exponent = 1 / tail.mean()
        delta = 1 - np.exp(-exponent * tail) - np.arange(n-i)/(n-i)
        distance = (np.abs(delta).max() if mode == "left" else
                    max(delta.max(), 1/(n-i) - delta.min()))
        if distance < best:
            best, alpha = distance, 1 + exponent
    if not np.isfinite(best):
        raise ValueError("No nonconstant tail")
    return float(alpha), float(alpha * logx[-1] / np.log(10))


def power_report(panel, root=DATA):
    """Map model names to (mean alpha, mean alpha times log10 maximum eigenvalue)."""
    rows = [r for r in _rows(root, "plane", 105) if r["model"] != "LeNet-5"]
    meta = {r["model"]: r["parameters"] for r in _rows(root, "plane_ranks", 104)}
    if set(panel) != set(meta) or set(meta) != {r["model"] for r in rows}:
        raise ValueError("Expected one summary for each model")
    for row in rows:
        name = row["model"]
        alpha, weighted = panel[name]
        if not np.isfinite([alpha, weighted]).all() or alpha <= 1:
            raise ValueError("Invalid power-law summary")
        row.update(parameters=meta[name], alpha=alpha, weighted=weighted)
    out = {}
    fields = ("alpha", "weighted")
    for mode in ("global", "local"):
        out[mode] = {}
        for task in ("imagenet", "coco", "ade20k", "nyuv2", "ssv2"):
            fit = _fit(rows, task, mode == "local", fields_to_test=fields)
            out[mode][task] = {k: fit[k] - fit["parameters"] for k in fields}
    return out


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
