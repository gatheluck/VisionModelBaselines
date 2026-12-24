"""Compare the H.13 composition and alignment descriptors on matched CTRL runs."""
import argparse
import json

import numpy as np

from downstream.checkpoint_controls import _cosine, _euclidean, partial, statistics
from downstream.weight_diagnostics import _normalize
from downstream.weight_features import compare


def report(data):
    def logarithms(name, shape):
        values = np.asarray(data[name], dtype=float)
        if (values.shape != shape or not np.isfinite(values).all()
                or np.any(values <= 0) or np.any(values > 1 + 1e-12)):
            raise ValueError(f"Invalid ratios for {name}")
        return np.log(values)

    composition = logarithms("composition", (72, 59))
    alignment = logarithms("alignment", (72, 45))
    copies = logarithms("copies", (24, 45))
    spectra = statistics(data["matrix_spectra"])
    families = np.asarray(data["families"])
    scores = np.asarray(data["scores"], dtype=float)
    if families.shape != (24,) or scores.shape != (24, 4) or spectra["rank"].shape != (24, 3):
        raise ValueError("Expected 24 aligned methods")

    def evaluate(logs):
        final = _normalize(logs, logs)[0][2::3]
        distances = np.linalg.norm(final[:, None] - final, axis=-1)
        euclidean = compare(final, scores, distances=distances, draws=1, scaling="raw")
        cosine = compare(final, scores, distances=_cosine(final), draws=1, scaling="raw")
        return dict(concordance=euclidean["mean"], euclidean=euclidean["rho"], cosine=cosine["rho"])

    delta = alignment[2::3] - copies
    wins = [int((delta[:, i::4].mean(1) > 0).sum()) for i in range(4)]
    trained = alignment[2::3].mean(1)
    copied = copies.mean(1)
    inside = (trained.min() <= copied) & (copied <= trained.max())
    if np.any(copies >= 0):
        raise ValueError("Copy scores must be below the alignment ceiling")
    normalized = (delta / -copies).mean(1)
    pairs = np.triu_indices(24, 1)
    target = _euclidean(scores)[pairs]
    rank = spectra["rank"][:, 2]
    mean = composition.mean(1)
    design = np.vander(rank, 4)
    residual = mean[2::3] - design @ np.linalg.lstsq(design, mean[2::3], rcond=None)[0]

    def gap(x):
        return np.abs(x[pairs[0]] - x[pairs[1]])

    controls = (gap(rank), gap(np.log(spectra["energy"][:, 2])),
                (families[pairs[0]] != families[pairs[1]]).astype(float))
    gain = delta.mean(1)
    normalized_distance = gap(normalized)
    return dict(normalized_median=float(np.median(normalized)), inside_range=int(inside.sum()),
                normalized_profile=partial(normalized_distance, target),
                composition=evaluate(composition), alignment=evaluate(alignment),
                wins=wins, median_gain=float(np.median(gain)),
                gain_range=[float(gain.min()), float(gain.max())],
                rank_association=partial(mean, spectra["rank"].ravel()),
                adjusted=partial(gap(mean[2::3]), target, *controls),
                cubic=partial(gap(residual), target, *controls))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    with np.load(parser.parse_args().archive, allow_pickle=False) as archive:
        print(json.dumps(report(archive), indent=2, allow_nan=False))
