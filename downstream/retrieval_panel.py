"""H.9 target similarity under sign, permutation and scalar controls."""
import csv
import json
import statistics

from .arxiv54 import DATA as DIRECTORY

DATA = DIRECTORY / "retrieval.csv"


def control_plan(size, past):
    """Return the 60 seeded controls and one deterministic mean for a pair."""
    index = ("200M", "1B", "3B").index(size)
    start = 2026121900 + 200 * index + 100 * int(past)
    families = ("sign", "permute", "scalar")
    return [(kind, start + 20*j + i) for j, kind in enumerate(families)
            for i in range(20)] + [("mean", None)]


def report(path=DATA):
    with path.open(encoding="utf8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    out = {}
    for size in ("200M", "1B", "3B"):
        for label in ("different", "earlier"):
            plan = control_plan(size, label == "earlier")
            group = rows[:len(plan)]
            del rows[:len(plan)]
            if len(group) != len(plan):
                raise ValueError("Incomplete controls")
            start, end = (float(group[0][k]) for k in ("start", "optimized"))
            if not -1 <= start < end <= 1:
                raise ValueError("Expected improvement in cosine similarity")
            scores = {}
            for row, (kind, seed) in zip(group, plan):
                expected = (size, label, kind, "" if seed is None else str(seed))
                observed = tuple(row[k] for k in ("size", "target", "kind", "seed"))
                x = float(row["cosine"])
                if (observed != expected or not -1 <= x <= 1 or
                        float(row["start"]) != start or float(row["optimized"]) != end):
                    raise ValueError("Inconsistent trial or invalid cosine")
                scores.setdefault(kind, []).append(x)
            summary = dict(start=start, optimized=end, mean_control=scores.pop("mean")[0],
                           below_start=sum(x < start for xs in scores.values() for x in xs))
            for kind, values in scores.items():
                cuts = statistics.quantiles(values, n=20, method="inclusive")
                summary[kind] = dict(p05=cuts[0], median=cuts[9], p95=cuts[-1],
                                     position=1+sum(x >= end for x in values),
                                     median_fraction=(cuts[9]-start)/(end-start))
            out[size + "/" + label] = summary
    if rows:
        raise ValueError("Unexpected extra controls")
    return out


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
