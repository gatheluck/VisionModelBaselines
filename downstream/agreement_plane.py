"""Rebuild Figure 7 and Appendix D.2 from the revised agreement observations."""

import json

import numpy as np

from downstream.arxiv54 import DATA, _rows, geometry
from downstream.representation_nested import TASKS as DENSE
from downstream.representation_nested import _predictions, _relative_ranks, analyze
from downstream.representation_plane import _correlation, rotate_directions
from downstream.representation_reference import _values


def patch_agreement(maps, *, center_positions=False, chunk_size=1024):
    """Compare aligned NCHW 7x7 grids with model-specific zero-vector masks."""
    import torch
    from downstream.representation_neighbors import nearest_neighbors, patch_vectors

    sets = []
    for grid in maps:
        vectors, images = patch_vectors(grid, center_positions=center_positions)
        valid = vectors.norm(dim=1) > 0
        if sets and (valid.shape != sets[0][0].shape or valid.device != sets[0][0].device):
            raise ValueError("patch grids must be aligned on one device")
        rows = valid.nonzero().flatten()
        if len(rows) <= 10:
            raise ValueError("too few nonzero patches for ten neighbors")
        indices = nearest_neighbors(vectors[valid], image_ids=images[valid],
                                    chunk_size=chunk_size, pre_normalized=True)
        # Compare original patch IDs even if the two compacted grids differ.
        neighbors = torch.full((len(valid), 10), -1, device=images.device, dtype=torch.long)
        neighbors[valid] = rows[indices]
        sets.append((valid, neighbors))
    if not sets:
        raise ValueError("empty patch collection")
    result = np.eye(len(sets))
    for i, (valid, left) in enumerate(sets):
        for j, (other, right) in enumerate(sets[:i]):
            common = valid & other
            if not common.any():
                raise ValueError("no common nonzero queries")
            matches = (left[common, :, None] == right[common, None, :]).any(2)
            result[i, j] = result[j, i] = float(matches.double().mean())
    return result


def _rank_designs(columns, train, test):
    """Project both splits on training midranks."""
    return [np.column_stack([np.ones(mask.sum()), *(
        _relative_ranks(c[train], c[mask]) for c in columns)]) for mask in (train, test)]


def _predict(columns, target, train, test):
    return _predictions(_rank_designs(columns, train, test), target[train], len(columns))


def _local(columns, scores, families):
    predictions = np.empty(len(scores))
    for family in np.unique(families):
        held = families == family
        predictions[held] = _predict(columns, scores, ~held, held)
    return _correlation(predictions, scores)


def _population(root):
    rows = _rows(root, "plane", 105)
    dense = _rows(root, "plane_dense", 106)
    models = [r["model"] for r in rows] + ["π³"]
    if len(set(models)) != 106 or [r["model"] for r in dense] != models:
        raise ValueError("dense observations must follow population order")
    if any(value for row in dense[:-1] for key, value in row.items() if key.startswith("reference_")):
        raise ValueError("only the reference row may contain finite reference scores")
    patches = {task: _column(dense, task + "_patches")[:-1] for task in DENSE}
    return rows, dense[-1], models, patches


def _column(rows, key):
    return _values([float(r[key]) for r in rows], (len(rows),), agreement=True)


def fixed(root=DATA):
    """Return relative angles, global and fold-local correlations and dense checks."""
    rows, _, _, patches = _population(root)
    fits = geometry(root)
    report = rotate_directions(fits, rotation_degrees=-fits["imagenet"]["theta"])
    rotation = report["display_rotation_deg"]
    report["order"] = sorted(fits, key=lambda name: fits[name]["theta"])
    x, y = (_column(rows, key) for key in ("image_agreement", "patch_agreement"))
    report["spearman_x_y"] = _correlation(x, y)
    report["dense_rho"] = {task: _correlation(y, patches[task])
                           for task in DENSE}
    for name, fit in fits.items():
        item = report["tasks"][name]
        ids = fit["indices"]
        families = np.array([rows[i]["family"] for i in ids])
        target = np.asarray(fit["target"])
        item.update(n=fit["n"], rho_x=fit["rho_x"], rho_xy=fit["rho_xy"],
                    refits={f["family"]: f["theta"] + rotation for f in fit["folds"]},
                    local_x=_local([x[ids]], target, families),
                    local_xy=_local([x[ids], y[ids]], target, families))
        if name in DENSE:
            item["families"] = {}
            for family in sorted(set(families)):
                mask = families == family
                if mask.sum() >= 4:
                    item["families"][str(family)] = {
                        "n": int(mask.sum()),
                        **{"rho_" + key: _correlation(np.asarray(fit["predictions_" + key])[mask],
                                                       target[mask]) for key in ("x", "xy")}}
    tasks = report["tasks"]
    report["fold_order"] = {
        family: sorted(tasks, key=lambda t: tasks[t]["refits"][family])
        for family in tasks["imagenet"]["refits"]}
    ranges = [tasks[t]["fold_range"] for t in report["order"]]
    report["adjacent_overlap"] = [max(a, c) <= min(b, d)
                                  for (a, b), (c, d) in zip(ranges, ranges[1:])]
    report["max_local_change"] = max(abs(task["local_xy"] - task["rho_xy"])
                                     for name, task in tasks.items() if name not in DENSE)
    return report


def _matrix(rows, models):
    if list(rows[0])[-len(models):] != models:
        raise ValueError("patch columns must follow population order")
    return _values([[float(r[m]) for m in models] for r in rows],
                   (len(rows), len(models)), agreement=True)


def _select(x, scores, families, models, candidates, raw):
    """Select inside each outer training split, excluding the candidate's own row."""
    chosen = {}
    predictions = np.empty(len(scores))
    for family in np.unique(families):
        held = families == family
        best = None
        for candidate, patch in zip(candidates, raw):
            if family in candidate["blocked"].split("|"):
                continue
            train = ~held & (models != candidate["model"])
            rho = _local([x[train], patch[train]], scores[train], families[train])
            if best is None or rho > best[0]:
                best = rho, candidate["model"], patch, train
        _, chosen[str(family)], patch, train = best
        predictions[held] = _predict([x, patch], scores, train, held)
    return {"rho": _correlation(predictions, scores), "chosen": chosen, "predictions": predictions.tolist()}


def nested(root=DATA):
    """Include the patch reference in the population for both nested analyses."""
    rows, ref, models, _ = _population(root)
    x = np.append(_column(rows, "image_agreement"), _column([ref], "reference_image"))
    families = np.array([r["family"] for r in rows] + ["geo_3d4d"])
    scores = {task: _values([float(r[task]) for r in rows] + [float(ref["reference_" + task])],
                             (106,)) for task in (*DENSE, "imagenet", "ssv2")}
    candidates = _rows(root, "plane_candidates", 142)
    centered = _rows(root, "plane_centered", 106)
    names = [r["model"] for r in candidates]
    if len(set(names)) != 142 or not set(models) <= set(names):
        raise ValueError("unique patch candidates must include every model")
    if [r["model"] for r in centered] != models:
        raise ValueError("centered rows must follow population order")
    memberships = {model: {family} for model, family in zip(models, families)}
    memberships.update({"CLIP ViT-B/32": {"vssl", "vlm"},
                        "CLIP (ImageNet label-text adaptation)": {"vssl", "vlm"},
                        "DINOv3-7B": {"vssl"}, "RGB blocks": set()})
    extra = set(names) - set(memberships)
    if len(extra) != 32 or not all(name.startswith("CTRL ") for name in extra):
        raise ValueError("Expected the 32 CTRL candidates")
    for row in candidates:
        blocks = set(row["blocked"].split("|")) if row["blocked"] else set()
        if blocks != memberships.get(row["model"], {"vssl"}):
            raise ValueError("incorrect candidate family")
    raw = _matrix(candidates, models)
    subset = raw[[names.index(m) for m in models]]
    pcoa = analyze({"model_ids": models, "families": families, "patch_raw": subset,
                    "patch_pc": _matrix(centered, models), **{t: scores[t] for t in DENSE}})
    if not np.array_equal(subset[-1, :-1], _column(rows, "patch_agreement")):
        raise ValueError("inconsistent fixed patch reference")
    selected = {t: _select(x, -s if t == "nyuv2" else s, families, np.asarray(models),
                           candidates, raw) for t, s in scores.items()}
    return {"selected": selected, "reference_free": pcoa["tasks"]}


if __name__ == "__main__":
    print(json.dumps({"fixed": fixed(), **nested()}, allow_nan=False, indent=2))
