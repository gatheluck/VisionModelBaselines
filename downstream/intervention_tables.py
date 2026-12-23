"""Generate the 300-epoch intervention summaries from per-method scores."""
import argparse
import csv
import json
import math
import sys

from downstream.representation_plane import _correlation

DISPLAY = ("SimCLR v1", "SimCLR v2", "Barlow Twins", "SwAV", "DINOv3", "MAE")
AFFINE = ("noaffine", "nogamma", "nobeta", "affine23", "affine17")
DEFAULT = ("raw", "std", "center", "scale", "gscale", "lr1e-2", "lr1e-4", "rot",
           "shift3", "shift10", "shift30", "shiftaxis10", "align")
OPT = ("sgd_raw", "sgd_std", "sgd_shift10", "sgd_shiftaxis10", "sgd_align",
       "adam_raw", "adam_shift10", "adam_shiftaxis10")


def compare(raw, standard, scores):
    """Rank each reference again over exactly the eligible methods."""
    if not scores.keys() <= raw.keys() or raw.keys() != standard.keys():
        raise ValueError("Unpaired methods")
    columns = [[float(values[k]) for k in sorted(scores)] for values in (raw, standard, scores)]
    if any(len(set(c)) < 2 or not all(map(math.isfinite, c)) for c in columns):
        raise ValueError("Need finite, nonconstant scores")
    return tuple(_correlation(reference, columns[-1]) for reference in columns[:2])


def tables(diagnostics, optimizers):
    """Use standalone readouts for the first two rows and matched controls elsewhere."""
    observations = list(diagnostics)
    for task, prefix in (("ade", "A_truth"), ("nyu", "N_truth"), ("ssv2", "S_truth")):
        panel = {name: {} for name in DEFAULT + AFFINE + OPT}
        for row in observations:
            if (row["epoch"], row["seed"], row["task"]) != ("300", "0", task):
                continue
            key = row["recipe"]
            if key != prefix and not key.startswith(prefix + "_"):
                continue
            name = key[len(prefix) + 1:] if key != prefix else "raw"
            if name not in DEFAULT + AFFINE:
                continue
            method = row["method"]
            if not method or method in panel[name]:
                raise ValueError("Missing or duplicate diagnostic method")
            panel[name][method] = float(row["value"])
        # Appendix G pairs interventions with readouts at the same LayerNorm
        # epsilon. The optimizer export contains both of these reference scores.
        paired = {"raw": {}, "std": {}}
        for row in optimizers["tasks"][task]["grid10"]["methods"]:
            method = row["method"]
            if method in panel["sgd_raw"]:
                raise ValueError("Duplicate optimizer result")
            for arm, key in (("raw", prefix), ("std", prefix + "_std")):
                if key not in row["values"]:
                    raise ValueError(f"Missing paired readout {task} {method} {key}")
                paired[arm][method] = float(row["values"][key])
            for name in OPT:
                panel[name][method] = float(row["values"][prefix + "_" + name])
        expected = set(panel["raw"])
        if len(expected) != 32 or not set(DISPLAY) <= expected:
            raise ValueError("Expected all 32 methods")
        for name, scores in panel.items():
            eligible = expected - {"CMC", "SplitBrain"} if name in AFFINE else expected
            if eligible != scores.keys():
                raise ValueError(f"Incomplete {task} {name} population")
            references = panel if name in paired else paired
            a, b = compare(references["raw"], references["std"], scores)
            yield [task, name, len(scores), f"{a:.2f}", f"{b:.2f}",
                   *(format(scores[m], ".3f" if task == "nyu" else ".2f") for m in DISPLAY)]


def removal(raw, standard):
    """Compare the named exclusion with every other four-method exclusion."""
    from itertools import combinations

    import numpy as np

    names = sorted(raw)
    focus = set(DISPLAY[:4])
    if len(names) != 32 or not focus <= raw.keys() or raw.keys() != standard.keys():
        raise ValueError("Expected paired scores for 32 methods including the four outliers")
    dropped = np.array(list(combinations(range(32), 4)))
    keep = np.ones((len(dropped), 32), dtype=bool)
    keep[np.arange(len(keep))[:, None], dropped] = False

    def ranks(values):
        x = np.array([values[m] for m in names], dtype=float)
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite readout")
        # Each retained method contributes +1, 0 or -1 to the centered
        # double rank of its peers. A tied pair contributes zero.
        signs = np.sign(x[:, None] - x[None, :])
        centered = (keep @ signs) * keep
        length = np.linalg.norm(centered, axis=1, keepdims=True)
        if not length.all():
            raise ValueError("Undefined correlation for a constant subset")
        return centered / length

    scores = np.sum(ranks(raw) * ranks(standard), axis=1)
    index = np.flatnonzero(np.all(dropped == [i for i, m in enumerate(names) if m in focus], axis=1))[0]
    selected = float(scores[index])
    scores[index] = -np.inf
    best = scores.argmax()
    return dict(without_four=selected, best_other=float(scores[best]),
                removed=[names[i] for i in dropped[best]], other_subsets=len(scores)-1,
                matching_or_better=int((scores >= selected - 1e-12).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostics", type=argparse.FileType("r", encoding="utf-8"))
    parser.add_argument("optimizers", type=argparse.FileType("r", encoding="utf-8"),
                        help="grid10 optimizer export including matched raw and standardized scores")
    args = parser.parse_args()
    rows = list(tables(csv.DictReader(args.diagnostics), json.load(args.optimizers)))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["task", "condition", "methods", "rho_raw", "rho_standard", *DISPLAY])
    writer.writerows(rows)


if __name__ == "__main__":
    main()
