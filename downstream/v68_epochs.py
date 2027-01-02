"""Compare the original and energy-equalized epoch probes with v68 Table 49."""

import argparse
import json
from pathlib import Path

import numpy as np

from downstream.v68_theta import EPOCHS, METHODS, read_panel, read_scores
from downstream.weight_space import epoch_summary, nearest_checkpoints

# Same epoch, own run, epoch prediction accuracy, three mean probe readings,
# and own-run counts in each ImageNet half (Appendix H.3).
PRINTED = {
    ("200M", "stored"): ("0.583", "0.417", "0.917", ["114.1", "219.8", "272.7"], 7, 23),
    ("200M", "equalized"): (
        "0.000",
        "1.000",
        "0.347",
        ["199.2", "201.5", "207.1"],
        36,
        36,
    ),
    ("1B", "stored"): ("0.847", "0.125", "0.903", ["112.7", "210.5", "274.6"], 0, 9),
    ("1B", "equalized"): (
        "0.000",
        "1.000",
        "0.333",
        ["207.1", "205.8", "209.5"],
        36,
        36,
    ),
    ("3B", "stored"): ("0.875", "0.097", "0.917", ["114.2", "207.2", "279.8"], 0, 7),
    ("3B", "equalized"): (
        "0.014",
        "0.986",
        "0.333",
        ["206.0", "202.4", "208.1"],
        36,
        35,
    ),
}
RATES = ("same_epoch", "own_run", "accuracy")


def measure(panel, imagenet):
    """Search the entire panel before splitting queries at the ImageNet median."""
    if (
        panel.shape != (24, 3, 128)
        or imagenet.shape != (24,)
        or not np.isfinite(imagenet).all()
    ):
        raise ValueError("Supply all 24 methods and their finite ImageNet scores")
    stronger = (imagenet > np.median(imagenet)).repeat(3)
    if stronger.sum() != 36:
        raise ValueError("The median must separate two groups of twelve")
    nearest = nearest_checkpoints(panel)
    own = nearest // 3 == np.arange(72) // 3
    exceptions = [
        [METHODS[i // 3], EPOCHS[i % 3], METHODS[j // 3], EPOCHS[j % 3]]
        for i, j in enumerate(nearest)
        if not own[i]
    ]
    return dict(
        epoch_summary(panel),
        stronger=int(own[stronger].sum()),
        weaker=int(own[~stronger].sum()),
        exceptions=exceptions,
    )


def differences(size, form, row):
    """Return the expected printed values of all mismatches."""
    fields = (*RATES, "mean_epochs", "stronger", "weaker")
    expected = dict(zip(fields, PRINTED[size, form]))
    if form == "equalized":
        expected["exceptions"] = (
            [["Jigsaw Puzzles", 100, "Context Encoder", 100]] if size == "3B" else []
        )
    rounded = {
        **row,
        **{k: f"{row[k]:.3f}" for k in RATES},
        "mean_epochs": [f"{v:.1f}" for v in row["mean_epochs"]],
    }
    return {k: v for k, v in expected.items() if rounded[k] != v}


def endpoint_distance(panel):
    """Median cosine distance over the 24 within-method endpoint pairs."""
    left, right = panel[:, 0], panel[:, 2]
    cosine = np.sum(_unit(left) * _unit(right), axis=1)
    return float(np.median(1 - np.clip(cosine, -1, 1)))


def _unit(rows):
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("Expected nonzero finite rows")
    return rows / norms


# Dot products can leave roundoff even for identical 128-D unit vectors.
DISTANCE_FLOOR = 128 * np.finfo(np.float64).eps


def separation(panel, *, equalized):
    """Use all three epoch pairs for spread, and two separate minima per query."""
    x = _unit(panel.reshape(72, 128))
    distances = 1 - np.clip(x @ x.T, -1, 1)
    runs = np.arange(24).repeat(3)
    same = runs[:, None] == runs[None, :]
    within = same & ~np.eye(len(x), dtype=bool)
    between = np.median(distances[~same])
    if between <= DISTANCE_FLOOR:
        raise ValueError("Need a positive median distance between runs")
    result = {"spread": float(100 * np.median(distances[within]) / between)}
    if equalized:
        own = np.where(within, distances, np.inf).min(1)
        other = np.where(same, np.inf, distances).min(1)
        if (own <= DISTANCE_FLOOR).any():
            raise ValueError(
                "Equalized checkpoints must have positive own-run distances"
            )
        result["nearest_ratio"] = float(np.median(other / own))
    return result


def distance_ratio(original, equalized):
    if equalized <= DISTANCE_FLOOR:
        raise ValueError("Cannot divide by zero median equalized distance")
    return original / equalized


def format_ratio(value):
    """Round to two significant figures before displaying an integer."""
    return format(float(format(value, ".2g")), ".0f")


def report(logs):
    scores = read_scores(logs)[:, 0]
    result = {}
    for size, form in PRINTED:
        path = Path(logs) / "weights_energy" / f"theta_{size.lower()}_{form}.tsv"
        panel = read_panel(path)
        row = measure(panel, scores)
        row["median_distance"] = endpoint_distance(panel)
        result[f"{size} / {form}"] = dict(
            values=row, mismatches=differences(size, form, row)
        )
        row.update(separation(panel, equalized=form == "equalized"))
    for size, shrink, before, after, far in (
        ("200M", "13", "33", "6.4", "10.3"),
        ("1B", "240", "85", "4.0", "22.3"),
        ("3B", "260", "101", "5.6", "13.7"),
    ):
        original = result[f"{size} / stored"]
        compared = result[f"{size} / equalized"]
        stored = original["values"]
        row = compared["values"]
        ratio = distance_ratio(stored["median_distance"], row["median_distance"])
        row["distance_ratio"] = ratio
        row["printed_ratio"] = format_ratio(ratio)
        if row["printed_ratio"] != shrink:
            compared["mismatches"]["distance_ratio"] = shrink
        if format(stored["spread"], ".0f") != before:
            original["mismatches"]["spread"] = before
        if format(row["spread"], ".1f") != after:
            compared["mismatches"]["spread"] = after
        if format(row["nearest_ratio"], ".1f") != far:
            compared["mismatches"]["nearest_ratio"] = far
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    result = report(parser.parse_args().logs)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(int(any(r["mismatches"] for r in result.values())))
