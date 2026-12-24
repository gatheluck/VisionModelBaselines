"""Appendix H.15 and Table 50 from final CIFAR-100 correct counts."""
from itertools import product
import json

from downstream.arxiv54 import DATA, _rows

METHODS = ("SimCLR v2", "SwAV", "BYOL", "MoCo v3", "DINO", "iBOT")
ARMS = ("orig", "resid0.25", "resid4", "resid16", "lngain")


def sign_flip(delta):
    threshold = abs(sum(delta))
    return sum(abs(sum(x*s for x, s in zip(delta, signs))) >= threshold
               for signs in product((-1, 1), repeat=len(delta))) / 2**len(delta)


def report(root=DATA):
    records = {}
    unique = {}
    for row in _rows(root, "finetune_trials", 104):
        key = (row["method"], row["arm"], int(row["seed"]), int(row["epochs"]), float(row["lr"]))
        count = int(row["correct"])
        full = row["study"], key
        if full in records or not 0 <= count <= 10000 or unique.setdefault(key, count) != count:
            raise ValueError("Repeated, invalid or conflicting experiment")
        records[full] = count

    def trials(study, method, arm, n, epochs=5, lr=.0001):
        try:
            return [records[study, (method, arm, s, epochs, lr)] for s in range(n)]
        except KeyError as error:
            raise ValueError("Missing required fine-tuning condition") from error

    def differences(a, b):
        return [x-y for x, y in zip(a, b)]

    def control(arm, n, **kwargs):
        return sum(trials("controls", "MAE", arm, n, **kwargs)) / (100*n)

    table = {m: {arm: trials("table50", m, arm, 2) for arm in ARMS} for m in METHODS}
    means = {m: {a: (x/100 + y/100)/2 for a, (x, y) in runs.items()} for m, runs in table.items()}
    stable = [m for m in METHODS if m != "SwAV"]
    tests = {a: sign_flip([d for m in stable for d in differences(table[m][a], table[m]["orig"])])
             for a in ("resid0.25", "resid4", "resid16")}
    paired = {}
    for m in ("MAE", "DINO"):
        base = trials("paired", m, "orig", 3)
        paired[m] = {a: [v/100 for v in differences(trials("paired", m, a, 3), base)]
                     for a in ("resid4", "canon", "lngain")}
    for arm in ("orig", "resid4"):
        trials("controls", "MAE", arm, 3)
    return dict(unique=len(unique), table50=means, sign_flip=tests, paired=paired,
                byol_minus_moco=[d/100 for d in differences(table["BYOL"]["resid0.25"],
                                                            table["MoCo v3"]["orig"])],
                lr=dict(base=control("orig", 2), half=control("orig", 2, lr=.00005),
                        quarter=control("orig", 2, lr=.000025)),
                fifteen=[control(a, 2, epochs=15) for a in ("orig", "resid4")],
                lrwrites4=control("lrwrites4", 3), resid4eps=control("resid4eps", 3))


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
