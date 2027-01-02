"""Recompute the v68 Table 45 midranks and Appendix F removal comparisons."""

import json
import math

from downstream.arxiv54 import _rows
from downstream.arxiv68 import DATA, _by
from downstream.intervention_tables import compare, removal
from downstream.representation_plane import percentile_rank
from downstream.v68_controls import panels_for


def _validate_ranks(rows, task, arm, values):
    methods = [r["method"] for r in rows]
    if set(methods) != values.keys():
        raise ValueError(f"Unpaired {task} {arm} observations")
    sign = 1 if task == "nyuv2" else -1
    ranks = percentile_rank([sign * values[m] for m in methods]) * len(methods)
    for row, rank in zip(rows, ranks):
        if float(row[f"{task}_{arm}"]) != rank:
            raise ValueError(f"Incorrect {task} {arm} rank for {row['method']}")


def _validate_ratios(rows, task):
    for row in rows:
        value = float(row[task + "_source"])
        digits = 0 if value >= 100 else 1 if value >= 10 else 2
        if not math.isfinite(value) or value < 0 or row[task + "_ratio"] != f"{value:.{digits}f}":
            raise ValueError(f"Incorrect {task} feature ratio for {row['method']}")


def report(root=DATA):
    """Re-rank after every removal, separating the SSv2 subset from full training."""
    rows = list(_by(root, "readout_ranks", 32, "method").values())
    if rows != sorted(rows, key=lambda r: -float(r["ade20k_source"])):
        raise ValueError("Expected decreasing feature ratios on ADE20K")
    panels = panels_for(_rows(root, "readouts", 2484))
    paired = {}
    for task, key in (("ade20k", "ade"), ("nyuv2", "nyu"), ("ssv2_subset", "ssv2")):
        _validate_ratios(rows, task)
        raw, standard = panels[key, "raw", True], panels[key, "std", True]
        _validate_ranks(rows, task, "raw", raw)
        _validate_ranks(rows, task, "standard", standard)
        paired[task] = (raw, standard)

    full = []
    for source in ("raw", "controlled"):
        table = _by(root, source, 96, "epochs", "method")
        scores = {name: float(r["ssv2"]) for (epoch, name), r in table.items() if epoch == "300"}
        if scores.keys() != {r["method"] for r in rows} or len(set(scores.values())) != 32:
            raise ValueError("Full SSv2 requires all 32 methods without rounding ties")
        full.append(scores)
    paired["ssv2"] = full
    return {task: {"rho_all": compare(raw, std, std)[0], **removal(raw, std)}
            for task, (raw, std) in paired.items()}


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
