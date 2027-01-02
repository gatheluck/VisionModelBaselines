"""Appendix H.15, v54 Table 50 and v68 Table 54 from CIFAR-100 correct counts."""

from itertools import product
import json

from downstream.arxiv54 import DATA, _rows

METHODS = ("SimCLR v2", "SwAV", "BYOL", "MoCo v3", "DINO", "iBOT")
ARMS = ("orig", "resid0.25", "resid4", "resid16", "lngain")


def sign_flip(delta):
    threshold = abs(sum(delta))
    return sum(
        abs(sum(x * s for x, s in zip(delta, signs))) >= threshold
        for signs in product((-1, 1), repeat=len(delta))
    ) / 2 ** len(delta)


def _study(root):
    records = {}
    unique = {}
    for row in _rows(root, "finetune_trials", 104):
        key = (
            row["method"],
            row["arm"],
            int(row["seed"]),
            int(row["epochs"]),
            float(row["lr"]),
        )
        count = int(row["correct"])
        full = row["study"], key
        if (
            full in records
            or not 0 <= count <= 10000
            or unique.setdefault(key, count) != count
        ):
            raise ValueError("Repeated, invalid or conflicting experiment")
        records[full] = count

    def trials(study, method, arm, n, epochs=5, lr=0.0001):
        try:
            return [records[study, (method, arm, s, epochs, lr)] for s in range(n)]
        except KeyError as error:
            raise ValueError("Missing required fine-tuning condition") from error

    def differences(a, b):
        return [x - y for x, y in zip(a, b)]

    def control(arm, n, **kwargs):
        return sum(trials("controls", "MAE", arm, n, **kwargs)) / (100 * n)

    table = {m: {arm: trials("table50", m, arm, 2) for arm in ARMS} for m in METHODS}
    means = {
        m: {a: (x / 100 + y / 100) / 2 for a, (x, y) in runs.items()}
        for m, runs in table.items()
    }
    stable = [m for m in METHODS if m != "SwAV"]
    tests = {
        a: sign_flip(
            [d for m in stable for d in differences(table[m][a], table[m]["orig"])]
        )
        for a in ("resid0.25", "resid4", "resid16")
    }
    paired = {}
    for m in ("MAE", "DINO"):
        base = trials("paired", m, "orig", 3)
        paired[m] = {
            a: [v / 100 for v in differences(trials("paired", m, a, 3), base)]
            for a in ("resid4", "canon", "lngain")
        }
    for arm in ("orig", "resid4"):
        trials("controls", "MAE", arm, 3)
    verified = dict(
        unique=len(unique),
        table50=means,
        sign_flip=tests,
        paired=paired,
        byol_minus_moco=[
            d / 100
            for d in differences(table["BYOL"]["resid0.25"], table["MoCo v3"]["orig"])
        ],
        lr=dict(
            base=control("orig", 2),
            half=control("orig", 2, lr=0.00005),
            quarter=control("orig", 2, lr=0.000025),
        ),
        fifteen=[control(a, 2, epochs=15) for a in ("orig", "resid4")],
        lrwrites4=control("lrwrites4", 3),
        resid4eps=control("resid4eps", 3),
    )
    return verified, table, {m: trials("paired", m, "orig", 3) for m in paired}


def report(root=DATA):
    return _study(root)[0]


def v68_report(root=DATA):
    """Compare the same trials against Table 54 and the H.15 control text."""
    from decimal import Decimal, ROUND_HALF_UP
    from itertools import combinations
    from statistics import mean

    summary, table, original = _study(root)

    def display(value, digits="0.01"):
        return str(
            Decimal(str(value)).quantize(Decimal(digits), rounding=ROUND_HALF_UP)
        )

    # Table values use the historical binary average of seed percentages.
    # The text rounds decimal half-points upwards, including 29.095.
    printed = {
        "SimCLR v2": "62.20 50.23 64.21 64.59 61.77",
        "SwAV": "65.20 67.47 85.47 76.80 64.02",
        "BYOL": "81.20 76.63 82.56 83.32 81.13",
        "MoCo v3": "79.45 73.70 80.80 81.40 78.82",
        "DINO": "88.19 86.09 88.41 88.48 87.96",
        "iBOT": "90.49 88.84 90.98 91.00 90.50",
    }
    values = {
        m: {a: f"{v:.2f}" for a, v in group.items()}
        for m, group in summary["table50"].items()
    }
    mismatches = {
        f"{m} / {a}": v
        for m, line in printed.items()
        for a, v in zip(ARMS, line.split(), strict=True)
        if values[m][a] != v
    }
    stable = [m for m in table if m != "SwAV"]
    order = [sorted(stable, key=lambda m: sum(table[m][a])) for a in ARMS]

    def delta(m, a, n, b):
        return [x - y for x, y in zip(table[m][a], table[n][b])]

    reversed_pairs = []
    for low, high in combinations(order[0], 2):
        if any(max(delta(high, a, low, b)) < 0 for a, b in product(ARMS, repeat=2)):
            reversed_pairs.append([high, low])
    other_reversals = [
        [a, b]
        for a, b in product(ARMS, repeat=2)
        if a != "resid0.25" and max(delta("BYOL", a, "MoCo v3", b)) < 0
    ]
    raw_gap = delta("BYOL", "orig", "MoCo v3", "resid16")
    changes = [
        [d / 100 for m in stable for a in subset for d in delta(m, a, m, "orig")]
        for subset in (["resid0.25"], ["resid4", "resid16"])
    ]
    controls = {
        "quarter": display(summary["lr"]["quarter"]),
        "base": display(summary["lr"]["base"]),
        "fifteen": [display(x) for x in summary["fifteen"]],
        "resid4eps": display(summary["resid4eps"]),
        "lrwrites4": display(summary["lrwrites4"]),
        "SwAV": [display(v / 100) for v in sorted(table["SwAV"]["lngain"])],
        "sign_flip": {a: display(v, "0.001") for a, v in summary["sign_flip"].items()},
        "stable_order": order,
        "residual_ranges": [
            [display(min(x), "0.1"), display(max(x), "0.1")] for x in changes
        ],
        "paired_reversals": reversed_pairs,
        "other_paired_reversals": other_reversals,
        "stored_minus_16_signs": [(d > 0) - (d < 0) for d in raw_gap],
        "stored_gap": format(
            summary["table50"]["BYOL"]["orig"] - summary["table50"]["MoCo v3"]["orig"],
            ".2f",
        ),
        "quarter_gap": summary["byol_minus_moco"],
        "stored_minus_16": [float(display(mean(raw_gap) / 100)), max(raw_gap) < 0],
    }
    for m, paired in summary["paired"].items():
        start = mean(original[m]) / 100
        controls[m] = [
            display(start),
            display(start + mean(paired["resid4"])),
            display(mean(paired["resid4"])),
            display(mean(paired["canon"])),
            min(paired["resid4"]) > 0 and max(paired["canon"]) < 0,
        ]
    expected = {
        "quarter": "29.10",
        "base": "73.68",
        "fifteen": ["84.26", "85.25"],
        "resid4eps": "75.37",
        "lrwrites4": "75.13",
        "SwAV": ["39.24", "88.79"],
        "sign_flip": {"resid0.25": "0.002", "resid4": "0.002", "resid16": "0.002"},
        "stable_order": [["SimCLR v2", "MoCo v3", "BYOL", "DINO", "iBOT"]] * 5,
        "residual_ranges": [["-12.3", "-1.5"], ["0.1", "2.5"]],
        "paired_reversals": [["BYOL", "MoCo v3"]],
        "stored_gap": "1.75",
        "other_paired_reversals": [],
        "stored_minus_16_signs": [1, -1],
        "quarter_gap": [-2.88, -2.76],
        "stored_minus_16": [-0.2, False],
        "MAE": ["73.53", "75.23", "1.70", "-0.80", True],
        "DINO": ["88.23", "88.43", "0.20", "-0.40", True],
    }
    mismatches.update({k: v for k, v in expected.items() if controls[k] != v})
    return dict(table54=values, controls=controls, mismatches=mismatches)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", choices=("v54", "v68"), default="v54")
    result = v68_report() if parser.parse_args().revision == "v68" else report()
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(int(bool(result.get("mismatches"))))
