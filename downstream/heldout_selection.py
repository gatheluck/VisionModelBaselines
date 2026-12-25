"""Recompute the revised 3D/4D cached classifier selection from one result.json.

The paper's cached-feature classification protocol uses held-out training
examples to pick a rate and validation only to report the final score.
This audits the recorded trials, not the identity of the cached features.
"""

import re

_SPLITS = {
    "imagenet1k": (1271167, 10000, 50000, 100),
    "ssv2": (160463, 8450, 24777, 50),
}
_BOTH = {"croco", "dust3r", "mast3r", "da3", "pi3", "dvlt", "monst3r", "d2ust3r"}
_IMAGE_ONLY = {"vggt", "vggtomega_agg", "streamvggt"}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _percentage(value):
    return type(value) in (float, int) and 0 <= value <= 100


def _score(trial, epochs, n):
    for split in ("heldout", "val"):
        history = trial[split + "_history"]
        _require(
            len(history) == epochs
            and all(map(_percentage, history))
            and _percentage(trial[split + "_final"])
            and history[-1] == trial[split + "_final"],
            f"Invalid {split} history",
        )
    count = trial["heldout_final"] * n / 100
    hits = round(count)
    _require(
        abs(hits - count) < 0.01, "Held-out percentage cannot represent a hit count"
    )
    return hits, trial["val_final"]


def _audit(record):
    model, task = record["model"], record["task"]
    train, n, val, epochs = _SPLITS[task]
    _require(
        model in _BOTH or (task == "imagenet1k" and model in _IMAGE_ONLY),
        "Expected a 3D or 4D classification sweep",
    )
    _require(
        record["protocol"] == "heldout_lr_v1"
        and record["selection_split"] == "train_heldout"
        and record["status"] == "COMPLETED_VALID"
        and record["smoke"] is False
        and type(record["seed"]) is int
        and record["seed"] == 0
        and record["epochs"] == epochs,
        "Invalid sweep protocol",
    )
    spec, sizes = record["heldout_spec"], record["sizes"]
    _require(
        spec["seed"] == 0
        and spec["n"] == n
        and re.fullmatch("[0-9a-f]{64}", spec["sha256"])
        and (sizes["train"], sizes["heldout"], sizes["val"]) == (train, n, val),
        "Invalid classification split",
    )

    grid = sorted(record["grid"])
    original = record["original_grid_check"]
    base = sorted(original["grid"])
    _require(
        base == [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1]
        and grid[:7] == base
        and len(set(grid)) == len(grid)
        and all(type(lr) in (int, float) for lr in grid)
        and grid[7:] in ([], [0.5, 1], [0.5, 1, 5, 10]),
        "Invalid rate grid",
    )
    trials = record["per_lr"]
    _require(sorted(map(float, trials)) == grid, "Missing or duplicate learning rates")
    scores = {}
    for key, trial in trials.items():
        lr = float(key)
        _require(
            trial.get("lr", lr) == lr and type(trial.get("diverged", False)) is bool,
            "Invalid trial metadata",
        )
        if trial.get("diverged"):
            _require(
                lr not in base
                and 1 <= trial["diverged_epoch"] <= epochs
                and trial["diverged_step"] >= 0
                and trial["heldout"] is None
                and trial["validation"] is None,
                "Invalid divergence record",
            )
        else:
            scores[lr] = _score(trial, epochs, n)

    def winner(rates):
        return min(
            (lr for lr in rates if lr in scores), key=lambda lr: (-scores[lr][0], lr)
        )

    initial = winner(base)
    _require(
        initial == original["selected_lr"] and (initial == 0.1) == (len(grid) > 7),
        "Inconsistent original selection or first extension",
    )
    if len(grid) == 11:
        first = record["first_pass_check"]
        _require(
            sorted(first["grid"]) == grid[:9] and first["selected_lr"] == 1,
            "Second extension lacks an upper-bound first-pass winner",
        )

    lr = winner(grid)
    interior = grid[0] < lr < grid[-1]
    exception = (model, task, lr, grid[-1]) == ("pi3", "imagenet1k", 1, 1)
    _require(
        (interior or exception)
        and record["interior"] is interior
        and record["selected_lr"] == lr,
        "Incorrect held-out selection",
    )
    hits, validation = scores[lr]
    _require(
        record["reported_val_final_top1"] == record["final_epoch_value"] == validation,
        "Reported validation differs from the selected final epoch",
    )
    return {
        "model": model,
        "task": task,
        "selected_lr": lr,
        "heldout_correct": hits,
        "validation_top1": validation,
    }


def audit_selection(record):
    """Verify one completed classification sweep, returning the selected rate and final top-1."""
    try:
        return _audit(record)
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("Malformed classification sweep") from exc
