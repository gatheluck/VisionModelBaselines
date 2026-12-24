"""Appendix H.11 controls on the same descriptor panels as Table 48."""
import argparse
import json

import numpy as np

from downstream.checkpoint_controls import _euclidean, partial
from downstream.weight_diagnostics import _matrix, neighbour_rates, summary_blocks
from downstream.weight_features import compare


def report(data):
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
    return dict(gain_matches=int((nearest == np.arange(24)).sum()), gain_rank=gain_rank,
                subsets=subsets, fold=fold, partial=adjusted)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    with np.load(parser.parse_args().archive, allow_pickle=False) as archive:
        print(json.dumps(report(archive), indent=2, allow_nan=False))
