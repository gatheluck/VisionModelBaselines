"""Replay the v68 paper tables and compare the changed populations with v54."""

import json
import math
from collections import Counter
from itertools import combinations

from downstream import arxiv54 as legacy
from downstream import v68_frontier, v68_heads

DATA = legacy.DATA.with_name("arxiv68")
MODELS = tuple(m for m in legacy.MODELS if m != "RAEv2")
TASKS = legacy.TASKS


def _by(root, name, count, *keys):
    indexed = {}
    for row in legacy._rows(root, name, count):
        key = tuple(row[k] for k in keys)
        if not all(key) or key in indexed:
            raise ValueError(f"Invalid or repeated {name} key: {key}")
        indexed[key] = row
    return indexed


def ranking(root=DATA):
    """Rank the released components, retaining the original names for joins."""
    sources = {r["model"]: r for r in legacy._rows(root, "asis", 103)}
    labels = legacy._rows(root, "labels", 102)
    names = [r["model"] for r in labels]
    if (len(sources) != 103 or len(set(names)) != 102 or
            {r["source"] for r in labels} | {"DINOv3 / ViT-B/16"} != set(sources)):
        raise ValueError("Unexpected ASIS population")
    columns = []
    for task in TASKS:
        scores = [float(sources[r["source"]][task]) for r in labels]
        columns.append(legacy.ranks(scores, lower=task == "nyuv2"))
    means = [sum(row) / len(TASKS) for row in zip(*columns)]
    overall = legacy.ranks(means, lower=True)
    computed = {name: (rank, mean, *scores)
                for name, rank, mean, *scores in zip(names, overall, means, *columns)}
    reported = _by(root, "rankings", 102, "model")
    for (name,), row in reported.items():
        if computed.get(name) != tuple(float(row[k]) for k in ("overall", "mean", *TASKS)):
            raise ValueError(f"Figure 1 disagrees with the task scores for {name}")
    return sorted(names, key=lambda name: computed[name][0])


def _training_changes(root, name):
    """Count changed scores by epoch after pairing each method by name."""
    tasks = TASKS if name == "controlled" else tuple(t for t in TASKS if t != "coco")
    old, new = [_by(folder, name, 96, "epochs", "method") for folder in (legacy.DATA, root)]
    if old.keys() != new.keys():
        raise ValueError(f"Unpaired {name} inputs")
    counts = Counter()
    for (epoch, method), row in new.items():
        for task in tasks:
            value = float(row[task])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {task} score")
            if value != float(old[epoch, method][task]):
                counts[epoch] += 1
    return dict(counts)


def _interventions(root):
    old, new = [_by(folder, "interventions", 78, "task", "condition")
                for folder in (legacy.DATA, root)]
    changes = Counter()
    if new.keys() != old.keys():
        raise ValueError("Unpaired intervention conditions")
    for key, row in new.items():
        for column, value in row.items():
            if column in ("rho_raw", "rho_standard"):
                if not -1 <= float(value) <= 1:
                    raise ValueError("Invalid rank correlation")
                if value != old[key][column]:
                    changes[key[0]] += 1
            elif value != old[key][column]:
                raise ValueError(f"Unexpected change in {key}, {column}")
    if changes != {"ade": 35, "nyu": 21, "ssv2": 43}:
        raise ValueError("Unexpected changes in rank correlations")
    return sum(changes.values())


def _extended(root):
    _, wins = legacy.extended(root, models=MODELS)
    old, new = [{(r["method"], int(r["setting_metric"].split(".")[0])): r
                 for r in legacy._rows(folder, "extended", 80)}
                for folder in (legacy.DATA, root)]
    changes = {(key, model) for key in old for model in MODELS
               if float(new[key][model]) != float(old[key][model])}
    if changes != {((track, 30), m) for track in ("LP", "AP") for m in MODELS}:
        raise ValueError("Expected changes only on SpaceNet 2 Vegas for all four models")
    return wins, len(changes)


def _annotations(root):
    asis = _by(root, "asis", 103, "table", "model")
    notes = _by(root, "annotations", 12, "table", "model", "task")
    standardized = set()
    failed = set()
    for key, row in notes.items():
        table, model, task = key
        if row["annotation"] == "standardized":
            if (table, model) not in asis or task not in ("coco", "ade20k", "ssv2"):
                raise ValueError("Invalid standardized readout")
            standardized.add(key)
        elif row["annotation"] == "not converged":
            failed.add(key)
        else:
            raise ValueError("Unknown score annotation")
    expected = {(str(t), "Context Encoder", "ssv2") for t in (21, 22, 23)}
    expected.update(("29", "VGGT-Ω", s) for s in ("12", "23"))
    if failed != expected:
        raise ValueError("Missing or unexpected non-convergence labels")
    return {"standardized_asis": len(standardized), "not_converged": len(failed)}


def summary(root=DATA):
    cells = _by(root, "unified", 68, "model", "task", "method")
    earlier = _by(legacy.DATA, "unified", 85, "model", "task", "method")
    if cells != {key: row for key, row in earlier.items() if key[0] in MODELS}:
        raise ValueError("Figure 3 differs from the retained three-seed experiments")
    probes = legacy._verify_probes(legacy.DATA, cells.values(), omit=("RAEv2",))
    metrics = probes["verified_probe_cells"]
    metrics["table32"] = metrics.pop("table30")

    def difference(a, b, method):
        return float(cells[a, "SSv2", method]["mean"]) - float(cells[b, "SSv2", method]["mean"])

    reversals = sum(difference(a, b, "LP") * difference(a, b, "AP") < 0
                    for a, b in combinations(MODELS, 2))
    order = ranking(root)
    wins, changes = _extended(root)
    controlled = _training_changes(root, "controlled")
    raw = _training_changes(root, "raw")
    if controlled != {"100": 34, "200": 32, "300": 30} or set(raw.values()) != {12} or len(raw) != 3:
        raise ValueError("Unexpected CTRL changes by training epoch")
    frontier = v68_frontier.report()
    for (model,), row in _by(root, "frontier", 4, "method").items():
        if {t: float(row[t]) for t in TASKS} != frontier.get(model):
            raise ValueError(f"Table 31 mismatch for {model}")
    return {**probes, **_annotations(root), "heads": v68_heads.verify(root),
            "frontier": frontier, "first": order[0], "ranked": len(order), "extended_wins": {
                probe: {m: counts[m] for m in MODELS} for probe, counts in wins.items()},
            "extended_changes": changes, "ssv2_reversals": reversals,
            "controlled_changes": controlled, "raw_changes": sum(raw.values()),
            "changed_correlations": _interventions(root)}


if __name__ == "__main__":
    print(json.dumps(summary(), ensure_ascii=False, indent=2))
