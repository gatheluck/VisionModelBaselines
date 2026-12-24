"""Appendix F sensitivity to removing four methods from 32."""
import json

from downstream.arxiv54 import DATA, _rows
from downstream.intervention_tables import removal


def report(root=DATA):
    rows = _rows(root, "readout_ranks", 32)
    result = {}
    for task in ("ade20k", "nyuv2", "ssv2_subset"):
        columns = []
        for arm in ("raw", "standard"):
            scores = {r["method"]: int(r[f"{task}_{arm}"]) for r in rows}
            if sorted(scores.values()) != list(range(1, 33)):
                raise ValueError("Table 42 requires a permutation of ranks 1 through 32")
            columns.append(scores)
        result[task] = removal(*columns)

    panels = []
    for name in ("raw", "controlled"):
        full = {r["method"]: float(r["ssv2"]) for r in _rows(root, name, 96)
                if r["epochs"] == "300"}
        if full.keys() != scores.keys():
            raise ValueError("Full SSv2 method list differs from Table 42")
        panels.append(full)
    result["ssv2"] = removal(*panels)
    return result


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
