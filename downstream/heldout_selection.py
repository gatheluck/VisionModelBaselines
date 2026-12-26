"""Recompute held-out selections and compare with the revised study.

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


def _neighbors(record, grid, scores, lr):
    for field, step in (("next_smaller", -1), ("next_larger", 1)):
        if field not in record:
            continue
        i = grid.index(lr) + step
        neighbor = grid[i] if 0 <= i < len(grid) else None
        if neighbor is None:
            outcome = "grid_end"
        elif neighbor not in scores:
            outcome = "diverged"
        else:
            outcome = "tied" if scores[neighbor][0] == scores[lr][0] else "worse"
        _require(
            record[field]["lr"] == neighbor and record[field]["outcome"] == outcome,
            "Wrong neighboring rate",
        )


def _metadata(record):
    task = record["task"]
    if task in _SPLITS:
        _require(
            record.get("metric", "top1") == "top1", "Unexpected classification metric"
        )
    if "code_provenance" in record:
        _require(
            record["code_provenance"].get("protocol", record["protocol"])
            == record["protocol"],
            "Inconsistent protocol",
        )
    sizes = record.get("split_sizes", {})
    if "evaluation_ids" in sizes:
        ids = sizes["evaluation_ids"]
        _require(
            len(ids) == len(set(ids)) == sizes["validation"],
            "Incomplete or duplicate validation IDs",
        )
    if "heldout_spec" in record:
        digest = record["heldout_spec"]["sha256"]
        for entry in (record, sizes):
            _require(
                entry.get("heldout_ids_sha256", digest) == digest,
                "Inconsistent held-out identifiers",
            )
    trials = record["per_lr"]
    for trial in trials.values() if isinstance(trials, dict) else trials:
        if trial.get("diverged") is True:
            _require(
                type(trial["diverged_epoch"]) is int
                and type(trial["diverged_step"]) is int
                and trial.get("diverged_phase", "evaluation") == "evaluation"
                and (
                    "diverged_reason" not in trial
                    or (
                        task == "ssv2"
                        and trial["diverged_reason"] in ("logits", "loss")
                    )
                )
                and set(trial)
                <= {
                    "lr",
                    "diverged",
                    "diverged_epoch",
                    "diverged_step",
                    "diverged_phase",
                    "diverged_reason",
                    "heldout",
                    "validation",
                }
                and trial["heldout"] is None
                and trial["validation"] is None,
                "Invalid divergence evidence",
            )


def _audit(record):
    _metadata(record)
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
    if "selected_lr_float_rule" in record:
        rates = {
            float(key): trial["heldout_final"]
            for key, trial in trials.items()
            if not trial.get("diverged")
        }
        _require(
            record["selected_lr_float_rule"]
            == min(rates, key=lambda rate: (-rates[rate], rate)),
            "Incorrect unrounded winner",
        )
    _neighbors(record, grid, scores, lr)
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


def references():
    """Return the 47 v54 learning-rate decisions at recorded and printed precision."""
    from .arxiv54 import DATA, _rows

    rows = {}
    for row in _rows(DATA, "heldout", 47):
        key = row["model"], row["task"]
        _require(
            key not in rows
            and row["rule"] in ("count", "percentage", "maximum", "minimum"),
            "Duplicate or invalid reference",
        )
        rows[key] = dict(row, rate=float(row["rate"]), value=float(row["value"]))
    return rows


def _trial_scores(record, rule):
    import math

    _metadata(record)

    task = record["task"]
    train, n, val, epochs = {
        **_SPLITS,
        "nyuv2": (715, 80, 654, 40),
        "ade20k": (19200, 1010, 2000, 40),
    }[task]
    metric = {"nyuv2": "RMSE_m", "ade20k": "mIoU"}.get(task, "top1")
    _require(
        record["protocol"] == "heldout_lr_v1"
        and record["status"] == "COMPLETED_VALID"
        and record["smoke"] is False
        and type(record["seed"]) is int
        and record["seed"] == 0
        and record["epochs"] == epochs
        and record.get("selection_split", "train_heldout") == "train_heldout",
        "Invalid protocol",
    )
    grid = sorted(record["grid"])
    _require(
        len(grid) >= 3
        and all(type(x) in (float, int) and math.isfinite(x) and x > 0 for x in grid)
        and len(set(grid)) == len(grid),
        "Invalid grid",
    )
    trials = record["per_lr"]
    if rule == "percentage":
        spec, sizes = record["heldout_spec"], record["sizes"]
        _require(
            grid == [0.01, 0.03, 0.1, 0.3, 1, 3, 10]
            and record["selection_split"] == "train_heldout"
            and (sizes["train"], sizes["heldout"], sizes["val"]) == (train, n, val)
            and spec["n"] == n
            and spec["seed"] == 0
            and re.fullmatch("[a-f0-9]{64}", spec["sha256"]),
            "Wrong percentage sweep",
        )
        _require(sorted(map(float, trials)) == grid, "Incomplete sweep")
        scores = {}
        for key, t in trials.items():
            for name in ("heldout", "val"):
                h = t[name + "_history"]
                _require(
                    len(h) == epochs
                    and all(map(_percentage, h))
                    and h[-1] == t[name + "_final"],
                    "Invalid classification history",
                )
            _require(
                t.get("diverged", False) is False
                and t.get("lr", float(key)) == float(key),
                "Invalid trial",
            )
            scores[float(key)] = (t["heldout_final"], t["val_final"])
        return grid, scores

    sizes = record["split_sizes"]
    digest = record["heldout_ids_sha256"]
    _require(
        record["metric"] == metric
        and re.fullmatch("[a-f0-9]{64}", digest)
        and sizes["heldout_ids_sha256"] == digest
        and (
            sizes["train"],
            sizes["heldout"],
            sizes["validation"],
            sizes["raw_train"],
            sizes["raw_validation"],
        )
        == (train, n, val, train + n, val),
        "Wrong metric or split",
    )
    _require(sorted(t["lr"] for t in trials) == grid, "Incomplete sweep")
    scores = {}
    for t in trials:
        lr = t["lr"]
        if t.get("diverged") is True:
            _require(
                1 <= t["diverged_epoch"] <= epochs
                and t["diverged_step"] >= 0
                and t.get("heldout") is None
                and t.get("validation") is None
                and "history" not in t,
                "Invalid divergence",
            )
            continue
        history = t["history"]
        _require(
            t.get("diverged", False) is False and len(history) == epochs == t["epoch"],
            "Incomplete training",
        )
        for epoch, row in enumerate(history, 1):
            _require(
                row["epoch"] == epoch and row.get("lr", lr) == lr, "Wrong epoch or rate"
            )
            for field in ("heldout", "validation"):
                value = row[field]
                _require(
                    type(value) in (int, float) and math.isfinite(value),
                    "Nonfinite history",
                )
        pair = t["heldout"], t["validation"]
        _require(
            pair == (history[-1]["heldout"], history[-1]["validation"]),
            "Inconsistent final epoch",
        )
        scores[lr] = pair
    return grid, scores


def replay(record, refs=None):
    """Verify the selection first, then flag differences from the published run."""
    if refs is None:
        refs = references()
    try:
        ref = refs[record["model"], record["task"]]
        expected = list(map(float, ref["grid"].split()))
        _require(
            expected and sorted(record["grid"]) == expected,
            "Unverified or different rate grid",
        )
        rule = ref["rule"]
        if rule == "count":
            report = audit_selection(record)
            lr, value = report["selected_lr"], report["validation_top1"]
        else:
            grid, scores = _trial_scores(record, rule)
            direction = 1 if rule == "minimum" else -1
            lr = min(scores, key=lambda r: (direction * scores[r][0], r))
            value = scores[lr][1]
            inside = grid[0] < lr < grid[-1]
            _require(
                record["interior"] is inside
                and (inside or (rule == "percentage" and lr == 10)),
                "Unexpected endpoint",
            )
            field = (
                "reported_val_final_top1" if rule == "percentage" else "reported_value"
            )
            _require(
                lr == record["selected_lr"]
                and value == record[field] == record["final_epoch_value"],
                "Inconsistent report",
            )
            _neighbors(record, grid, scores, lr)
        digits = len(ref["display"].split(".")[1])
        return {
            "model": record["model"],
            "task": record["task"],
            "selected_lr": lr,
            "value": value,
            "matches": lr == ref["rate"] and value == ref["value"],
            "display_matches": f"{value:.{digits}f}" == ref["display"],
        }
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("Malformed or unknown sweep") from exc


def compare_passes(previous, current, refs=None):
    """Recompute signed differences between the original and extended sweeps."""
    if refs is None:
        refs = references()
    replay(current, refs)
    try:
        rule = refs[current["model"], current["task"]]["rule"]
        pin = current["first_pass_check"]
        for name in ("checkpoint_sha256", "heldout_ids_sha256"):
            _require(
                previous.get(name) == current.get(name)
                and pin.get(name, current.get(name)) == current.get(name),
                "Changed checkpoint or held-out split",
            )
        _require(
            all(
                previous[k] == current[k]
                for k in ("task", "model", "seed", "protocol", "epochs", "smoke")
            )
            and previous["status"] == "COMPLETED_VALID",
            "Different trials",
        )
        grid = previous["grid"]
        rate = previous["selected_lr"]
        _require(
            grid == pin["grid"]
            and rate == pin["selected_lr"]
            and rate in (min(grid), max(grid))
            and set(grid) < set(current["grid"])
            and len(grid) + 2 == len(current["grid"]),
            "Invalid extension",
        )
        _require(
            pin["atol"] == 1e-6 and len(pin["per_lr"]) == len(grid),
            "Invalid comparison size or tolerance",
        )

        def values(record):
            if rule != "count":
                return _trial_scores(record, rule)[1]
            _metadata(record)
            _require(
                previous["heldout_spec"] == current["heldout_spec"]
                and previous["sizes"] == current["sizes"],
                "Different held-out examples",
            )
            data = {}
            for key, t in record["per_lr"].items():
                if not t.get("diverged"):
                    _score(t, record["epochs"], record["sizes"]["heldout"])
                    data[float(key)] = (t["heldout_final"], t["val_final"])
            _require(
                sorted(map(float, record["per_lr"])) == sorted(record["grid"]),
                "Incomplete sweep",
            )
            return data

        before, after = values(previous), values(current)

        def rank(lr):
            score = before[lr][0]
            if rule == "count":
                score = round(score * previous["sizes"]["heldout"] / 100)
            return (score if rule == "minimum" else -score, lr)

        _require(
            min(before, key=rank) == rate
            and previous["final_epoch_value"] == before[rate][1],
            "Incorrect first-pass winner",
        )
        largest = 0.0
        seen = set()
        for row in pin["per_lr"]:
            lr = row["lr"]
            _require(lr in grid and lr not in seen, "Unexpected rate")
            seen.add(lr)
            if lr not in before or lr not in after:
                _require(
                    lr not in before
                    and lr not in after
                    and row["diverged"] is True
                    and row["heldout"] is None
                    and row["validation"] is None,
                    "Divergence mismatch",
                )
                continue
            _require(row.get("diverged", False) is False, "Invalid divergence flag")
            for i, column in enumerate(("heldout", "validation")):
                diff = after[lr][i] - before[lr][i]
                _require(
                    diff == row[column] and abs(diff) <= 1e-6,
                    "Incorrect or excessive difference",
                )
                largest = max(largest, abs(diff))
        _require(largest == pin["largest_delta"], "Incorrect maximum")
        return {"rates": len(grid), "largest_delta": largest}
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("Malformed first pass") from exc


def main():
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    refs = references()
    remaining = set(refs)
    results = []
    total = 0
    for path in args.files:
        try:
            record = json.loads(path.read_bytes())
            result = replay(record, refs)
            key = result["model"], result["task"]
            _require(key in remaining, "Duplicate condition")
            remaining.remove(key)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        results.append(result)
        total += len(record["grid"])
    matched = sum(r["matches"] and r["display_matches"] for r in results)
    print(
        json.dumps(
            {
                "trials": total,
                "matched": matched,
                "results": results,
                "unverified": sorted(remaining),
            },
            indent=2,
        )
    )
    return int(matched != len(results))


if __name__ == "__main__":
    raise SystemExit(main())
