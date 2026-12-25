"""Appendix H.11 controls on the same descriptor panels as Table 48."""
import argparse
import json

import numpy as np

from downstream.checkpoint_controls import _euclidean, partial
from downstream.weight_diagnostics import _matrix, neighbour_rates, summary_blocks
from downstream.weight_features import compare


def report(data, *, draws=0):
    scores = _matrix(data["scores"])
    if scores.shape != (24, 4):
        raise ValueError("Expected four probe scores for each of 24 methods")
    blocks = summary_blocks(data["balance"], data["function"])
    balance = blocks["balance"]
    per_block = balance[:, 1:].reshape(72, 12, 10)
    gains = per_block[:, :, :4].reshape(72, 48)
    nearest = _euclidean(gains)[2::3, ::3].argmin(1)
    gain_mean = per_block[2::3, :, :4:2].mean((1, 2))
    effective = blocks["mean_log_effective_rank"][2::3, 0]
    gain_rank = partial(gain_mean, effective)

    rng = np.random.default_rng(20261221)
    runs = np.arange(24).repeat(3)
    subsets = []
    for _ in range(200):
        sample = balance[:, rng.choice(121, 20, replace=False)]
        subsets.append(round(72 * neighbour_rates(sample, runs)["own_run"]))

    final = {name: blocks[name][2::3] for name in ("balance", "function")}
    fold = {name: compare(x, scores, distances=_euclidean(x), draws=1, scaling="fold")["mean"]
            for name, x in final.items()}
    pairs = np.triu_indices(24, 1)
    target = _euclidean(scores)[pairs]
    a, b = (_euclidean(final[name])[pairs] for name in ("balance", "function"))
    qk = _euclidean(per_block[2::3, :, 6:8].reshape(24, 24))[pairs]
    adjusted = dict(balance=partial(a, target, b), function=partial(b, target, a),
                    query_key=partial(qk, target, b))
    extra = {}
    if draws:
        from downstream.composition_report import permutation
        extra["permutations"] = {
            key: permutation(x, target, control, draws=draws, seed=1)
            for key, x, control in (("balance", a, b), ("function", b, a), ("query_key", qk, b))}
    return dict(**extra, gain_matches=int((nearest == np.arange(24)).sum()), gain_rank=gain_rank,
                subsets=subsets, fold=fold, partial=adjusted)


def study_report(data, method_ids):
    """Reorder complete runs as in the seeded H.11 verification."""
    ids = np.asarray(method_ids)
    if ids.shape != (24,) or ids.dtype.kind not in "iu" or len(np.unique(ids)) != 24:
        raise ValueError("Expected 24 distinct integer study identifiers")
    order = ids.argsort()
    rows = (3 * order[:, None] + np.arange(3)).ravel()
    ordered = {}
    for key in ("scores", "balance", "function"):
        x = _matrix(data[key])
        index = order if key == "scores" else rows
        if len(x) != len(index):
            raise ValueError("Mismatched study rows")
        ordered[key] = x[index]
    return report(ordered, draws=10000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("--study", action="store_true", help="run 10,000 permutations per comparison")
    args = parser.parse_args()
    with np.load(args.archive, allow_pickle=False) as archive:
        result = study_report(archive, archive["method_ids"]) if args.study else report(archive)
        print(json.dumps(result, indent=2, allow_nan=False))
