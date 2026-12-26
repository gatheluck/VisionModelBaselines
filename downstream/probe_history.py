"""Audit a v54 Table 35 triplet of ImageNet training summaries."""

import math
import re
from decimal import ROUND_HALF_UP, Decimal

_VARIANTS = ("l2", "bn", "l2bn")
_SETTINGS = {
    "dataset": "imagenet1k",
    "status": "COMPLETED_VALID",
    "seed": 0,
    "smoke": False,
    "optimizer": "SGD",
    "lr": 0.1,
    "momentum": 0.9,
    "weight_decay": 0,
    "nesterov": False,
    "schedule": {"type": "cosine", "warmup_epochs": 0, "min_ratio": 0.0},
    "world_size": 8,
    "train_size": 1281167,
    "val_size": 50000,
    "resolution": 224,
    "epochs": 100,
    "effective_batch": 256,
    "micro_batch": 32,
    "accumulation": 1,
    "steps_per_epoch": 5004,
    "train_draws_per_epoch": 1281024,
}


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _display(score):
    return str(Decimal(str(score)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _history(summary):
    rows = summary["history"]
    _check(len(rows) == 100, "Expected 100 epochs")
    for i, row in enumerate(rows):
        _check(
            row["epoch"] == i + 1 and row["n"] == 50000,
            "Epoch or validation count mismatch",
        )
        _check(
            math.isfinite(row["train_loss"]) and row["train_loss"] >= 0, "Invalid loss"
        )
        _check(0 <= row["top1"] <= row["top5"] <= 100, "Invalid accuracy")
        for metric in ("top1", "top5"):
            hits = row[metric] * 500
            _check(abs(hits - round(hits)) < 1e-7, "Fractional correct count")
        for field, offset in (("lr_first", 0), ("lr_last", 5003)):
            expected = 0.05 * (1 + math.cos(math.pi * (5004 * i + offset) / 500400))
            _check(abs(row[field] - expected) < 1e-12, "Wrong learning rate")
    best = max(rows, key=lambda row: row["top1"])
    _check(summary["best"] == best, "Incorrect best epoch")
    _check(
        summary["final"] == rows[-1] and summary["primary"] == rows[-1]["top1"],
        "Expected final Top-1",
    )
    return best["epoch"]


def audit(records, seeds):
    """Supply summaries keyed by variant and LP Top-1 percentages in seed order."""
    _check(set(records) == set(_VARIANTS), "Expected all three variants")
    _check(
        len(seeds) == 3 and all(0 <= x <= 100 for x in seeds),
        "Expected three LP scores",
    )
    try:
        first = records["l2"]
        identity = first["checkpoint_sha256"]
        hashes = identity.values() if isinstance(identity, dict) else [identity]
        _check(
            first["attempts"]
            and identity
            and all(re.fullmatch("[a-f0-9]{64}", digest) for digest in hashes),
            "Missing training identity",
        )
        value = first["primary"]
        delta = round(value - seeds[0], 8)
        span = round(max(seeds) - min(seeds), 8)
        _check(
            abs(delta) <= span
            and abs(Decimal(str(value)) - Decimal(_display(sum(seeds) / 3)))
            <= Decimal("0.02"),
            "L2 disagrees with reference probes",
        )
        epochs = {}
        for variant in _VARIANTS:
            s = records[variant]
            _check(
                s["variant"] == variant
                and all(s[k] == v for k, v in _SETTINGS.items()),
                "Wrong training settings",
            )
            _check(
                all(
                    s[k] == first[k]
                    for k in ("model", "model_key", "checkpoint_sha256", "attempts")
                ),
                "Different training runs",
            )
            a = s["anchor"]
            _check(
                abs(a["released_seed0"] - seeds[0]) < 1e-8
                and a["delta_pp"] == delta
                and a["seed_range_pp"] == span
                and a["within_proxy"] is True,
                "Wrong anchor",
            )
            epochs[variant] = _history(s)
        return {
            "display": {k: _display(records[k]["primary"]) for k in _VARIANTS},
            "span": span,
            "best_epochs": epochs,
        }
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("Malformed Table 35 summaries") from exc
