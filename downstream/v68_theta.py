"""Recompute v68 Table 53 from externally supplied Theta tables."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from downstream.checkpoint_report import embedding_row

METHODS = (
    "BYOL",
    "Barlow Twins",
    "Context Encoder",
    "Context Prediction",
    "DINO",
    "DINOv2",
    "Franca",
    "Instance Discrimination",
    "Jigsaw Puzzles",
    "Jigsaw Puzzles++",
    "LeJEPA",
    "MAE",
    "MSN",
    "MoCo v1",
    "MoCo v2",
    "MoCo v3",
    "PIRL",
    "Rotation",
    "SeLa",
    "SimCLR v1",
    "SimCLR v2",
    "SimSiam",
    "SwAV",
    "iBOT",
)
EPOCHS = (100, 200, 300)
FORMS = {
    "published": "stored",
    "energy-equalized": "equalized",
    "canonical": "canonical",
}
SIZES = ("200M", "1B", "3B")
FIELDS = ("same_epoch", "own_run", "mean", "se", "rho", "rho_se")
REFERENCE = Path(__file__).resolve().parents[1] / "docs" / "arxiv68" / "theta.csv"


def _table(path, fields, keys):
    values = {}
    with path.open(encoding="utf-8", newline="") as f:
        rows = csv.reader(f, delimiter="\t")
        if next(rows, None) != fields:
            raise ValueError(f"Unexpected columns in {path.name}")
        width = len(keys[0])
        for row in rows:
            key = tuple(row[:width])
            if len(row) != len(fields) or key in values:
                raise ValueError(f"Malformed or repeated row in {path.name}")
            values[key] = row[width:]
    if set(values) != set(keys):
        raise ValueError(f"Wrong checkpoint labels in {path.name}")
    x = np.array([values[k] for k in keys], dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError(f"Expected finite values in {path.name}")
    return x


def read_scores(logs):
    scores = _table(
        Path(logs) / "weights_ridge" / "scores_300.tsv",
        ["method", "ImageNet-1K", "ADE20K", "NYUv2", "SSv2"],
        [(m,) for m in METHODS],
    )
    scores[:, 2] *= -1
    return scores


def read_panel(path):
    headers = ["method", "epochs", *(f"z{i}" for i in range(128))]
    keys = [(m, str(e)) for m in METHODS for e in EPOCHS]
    return _table(Path(path), headers, keys).reshape(24, 3, 128)


def reference(path=REFERENCE):
    result = {}
    with path.open(encoding="utf-8", newline="") as f:
        rows = csv.reader(f)
        if next(rows, None) != ["size", "form", *FIELDS]:
            raise ValueError("Unexpected Table 53 header")
        for size, form, *values in rows:
            key = size, form
            if key in result or len(values) != len(FIELDS):
                raise ValueError("Invalid Table 53 record")
            result[key] = dict(zip(FIELDS, values))
    if set(result) != {(size, form) for size in SIZES for form in FORMS}:
        raise ValueError("Expected all nine Table 53 comparisons")
    return result


def differences(measured, printed):
    """Identify measurements that disagree at manuscript precision."""
    return {k: printed[k] for k in FIELDS if f"{measured[k]:.3f}" != printed[k]}


def measure(panel, scores):
    if panel.shape != (24, 3, 128) or scores.shape != (24, 4):
        raise ValueError("Expected the full 24-method study panel")
    return embedding_row(panel, scores)


def report(logs):
    """Map each printed row to its estimates and discrepancies."""
    y = read_scores(logs)
    results = {}
    for (size, form), expected in reference().items():
        folder = "weights_canonical" if form == "canonical" else "weights_energy"
        x = read_panel(Path(logs) / folder / f"theta_{size.lower()}_{FORMS[form]}.tsv")
        values = measure(x, y)
        results[f"{size} / {form}"] = {
            "values": values,
            "mismatches": differences(values, expected),
        }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    result = report(parser.parse_args().logs)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(int(any(r["mismatches"] for r in result.values())))
