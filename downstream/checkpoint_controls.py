"""Appendix H.3 and H.13 diagnostics for CTRL descriptors."""
import numpy as np

from downstream.weight_diagnostics import _normalize
from downstream.weight_features import compare


def statistics(spectra):
    """Recover per-block energy and shape from the 49 matrix spectra."""
    a = np.asarray(spectra, dtype=np.float64)
    if (a.ndim != 4 or a.shape[1:] != (3, 49, 8) or not np.isfinite(a).all()
            or np.any(a[..., [0, 1, 5]] <= 0) or np.any(a[..., 1] > 1)):
        raise ValueError("Expected three epochs and 49 valid spectra per method")
    energy = a[..., 0]**2 / a[..., 1]
    return {"energy": energy.sum(-1), "rank": np.log(a[..., 5]).mean(-1),
                "blocks": energy[..., 1:].reshape(len(a), 3, 12, 4).sum(-1),
                "shape": a[..., 1:7].reshape(len(a), 3, 294)}


def _counts(distance):
    d = distance.copy()
    np.fill_diagonal(d, np.inf)
    idx = np.arange(len(d))
    nn = d.argmin(1)
    return {"own_run": int((nn//3 == idx//3).sum()), "same_epoch": int((nn%3 == idx%3).sum())}


def _cosine(x):
    lengths = np.linalg.norm(x, axis=1, keepdims=True)
    if not (lengths > 0).all():
        raise ValueError("Undefined cosine distance")
    unit = x / lengths
    return .5 * np.sum((unit[:, None] - unit)**2, axis=-1)


def compression(original, equalized):
    """Distinguish the appendix distance statistic from related alternatives."""
    a, b = (np.asarray(x, dtype=np.float64) for x in (original, equalized))
    if a.shape != b.shape or a.ndim != 3 or a.shape[1] != 3 or len(a) < 2:
        raise ValueError("Expected matched panels at three epochs")

    def endpoints(panel):
        distances = _cosine(panel[:, (0, 2)].reshape(len(panel)*2, -1))
        return distances[::2, 1::2].diagonal()

    x, y = endpoints(a), endpoints(b)
    if not (np.isfinite(x).all() and np.isfinite(y).all() and (y > 0).all()):
        raise ValueError("Undefined endpoint ratio")
    lower, upper = (len(x) - 1)//2, len(x)//2
    ratios = np.sort(x) / np.sort(y)
    # Diagnostic only. Rounding a relative distance before taking its
    # reciprocal can change the last printed significant digit.
    change = np.median(y / x) if np.all(x > 0) else None
    early = float(format(1 / float(format(change, ".2g")), ".2g")) if change is not None else None
    return {"rounded_before_inversion": early,
                "ratio_of_medians": float(np.median(x) / np.median(y)),
                "inverse_median_change": float(1 / change) if change is not None else None,
                "median_of_ratios": float(np.median(x / y)),
                "lower_middle_ratio": float(ratios[lower]),
                "upper_middle_ratio": float(ratios[upper])}


def geometry(panel):
    x = np.asarray(panel, dtype=np.float64)
    if x.ndim != 3 or len(x) < 2 or x.shape[1] != 3 or not np.isfinite(x).all():
        raise ValueError("Expected finite vectors at three epochs")
    d = _cosine(x.reshape(len(x)*3, -1))
    runs = np.arange(len(d)) // 3
    other = runs[:, None] != runs
    own = ~other & ~np.eye(len(d), dtype=bool)
    nearest = np.where(own, d, np.inf).min(1)
    if not nearest.all() or not np.median(d[other]):
        raise ValueError("Degenerate checkpoint distances")
    counts = _counts(d)
    return dict(**counts, own_run_lift=counts["own_run"] / len(d) * (len(d)-1)/2,
                same_epoch_lift=counts["same_epoch"] / len(d) * (len(d)-1)/(len(x)-1),
                endpoint_median=float(np.median(d[::3, 2::3].diagonal())),
                spread=float(np.median(d[own])/np.median(d[other])),
                nearest_other_over_same=float(np.median(np.where(other, d, np.inf).min(1)/nearest)))


def _euclidean(x):
    z, _ = _normalize(x, x)
    return np.linalg.norm(z[:, None] - z, axis=-1)


def partial(x, y, *controls):
    """Pearson correlation of residual ranks, including a fitted intercept."""
    from downstream.representation_plane import percentile_rank
    ranks = np.column_stack([percentile_rank(v) for v in (x, y, *controls)])
    design = np.column_stack((np.ones(len(ranks)), ranks[:, 2:]))
    residual = ranks[:, :2] - design @ np.linalg.lstsq(design, ranks[:, :2], rcond=None)[0]
    if np.min(residual.std(0)) < 1e-12:
        raise ValueError("No rank variation after adjustment")
    return float(np.corrcoef(residual.T)[0, 1])


def retrieval(panel, copies, *, final=False):
    """Search all original checkpoints, retaining the source itself."""
    x, y = (np.asarray(z, dtype=np.float64) for z in (panel, copies))
    step = 3 if final else 1
    if x.ndim != 3 or x.shape[1] != 3 or y.shape != x[:, step-1:].shape:
        raise ValueError("Expected matching runs, epochs and feature dimensions")
    bank = x.reshape(-1, x.shape[-1])
    queries = y.reshape(-1, x.shape[-1])
    d = _cosine(np.concatenate((bank, queries)))
    matches = d[len(bank):, :len(bank)]
    source = np.arange(step-1, len(bank), step)
    nearest = matches.argmin(1)
    gaps = d[np.arange(0, len(bank), 3), np.arange(2, len(bank), 3)]
    if not gaps.all():
        raise ValueError("Source endpoints must differ")
    return {"source": int((nearest == source).sum()),
                "own_run": int((nearest//3 == source//3).sum()),
                "relative_distance": float(np.median(matches[np.arange(len(source)), source])/np.median(gaps))}


def random_targets(energy):
    """Nine trained energies for the seed-zero experiment in H.6."""
    e = np.asarray(energy, dtype=np.float64)
    if e.shape != (24, 3) or not np.isfinite(e).all() or (e <= 0).any():
        raise ValueError("Expected 72 positive matrix energies")
    targets = {f"q{i}": float(np.percentile(e, i)) for i in (10, 25, 50, 75, 90)}
    return dict(min=float(e.min()), **targets, max=float(e.max()),
                median_e100=float(np.median(e[:, 0])), median_e300=float(np.median(e[:, 2])))


def random_probe(panel, queries):
    """An independent random network is external to all 24 training runs."""
    x, y = (np.asarray(v, dtype=np.float64) for v in (panel, queries))
    if (x.ndim != 3 or x.shape[:2] != (24, 3) or y.ndim != 2 or y.shape[1] != x.shape[2]
            or not np.isfinite(x).all() or not np.isfinite(y).all() or not len(y)):
        raise ValueError("Inconsistent random queries")
    pool = x.reshape(72, -1)
    distances = _cosine(np.vstack([pool, y]))
    nearest = distances[72:, :72].argmin(1)
    trained = distances[:72, :72]
    np.fill_diagonal(trained, np.inf)
    design = pool - pool.mean(0)
    gram = design @ design.T
    if gram.trace() == 0:
        raise ValueError("No variation in training embeddings")
    weights = np.linalg.solve(gram + np.eye(72)*gram.trace()/72, np.tile([-100, 0, 100], 24))
    prediction = 200 + (y - pool.mean(0)) @ (design.T @ weights)
    return {"nearest": nearest.tolist(), "cosine": (1-distances[72:, :72].min(1)).tolist(),
                "trained_median": float(np.median(1-trained.min(1))), "epoch": prediction.tolist()}


def report(data):
    values = statistics(data["matrix_spectra"])
    energy = values["energy"]
    if energy.shape != (24, 3):
        raise ValueError("Expected 24 CTRL methods")
    middle = np.median(energy)
    factors = np.sqrt(middle / energy)
    result = {"random_targets": random_targets(energy), "median_energy": float(middle), "factors": [float(factors.min()), float(factors.max())],
                  "decreasing": int((np.diff(energy, axis=1) < 0).all(1).sum()),
                  "ratio": np.median(energy/energy[:, :1], axis=0).tolist()}
    for name, x in (("energy", np.log(energy)), ("blocks", np.log(values["blocks"])),
                    ("shape", values["shape"])):
        result[name] = _counts(_euclidean(x.reshape(72, -1)))

    def evaluate(x, distances, scaling="raw"):
        return compare(x, data["scores"], distances=distances, scaling=scaling)

    for name, panel in (("log_energy", np.log(energy)), ("mean_log_rank", values["rank"]),
                        ("matrix_shape", values["shape"])):
        x = panel[:, 2].reshape(24, -1)
        result[name] = evaluate(x, _euclidean(x), "fold" if name == "matrix_shape" else "raw")
    pairs = np.triu_indices(24, 1)
    families = np.asarray(data["families"])
    if families.shape != (24,) or not np.all(families != "") or len(set(families)) < 2:
        raise ValueError("Expected one family per run")
    family = (families[:, None] != families)[pairs].astype(float)
    target = _euclidean(data["scores"])[pairs]
    log_gap = _euclidean(np.log(energy[:, 2:]))[pairs]
    rank_gap = _euclidean(values["rank"][:, 2:])[pairs]
    shape_gap = _euclidean(values["shape"][:, 2])[pairs]
    result["partial_shape_rank"] = partial(shape_gap, target, rank_gap)
    result["partial_shape_all"] = partial(shape_gap, target, rank_gap, log_gap, family)
    for size in ("200M", "1B", "3B"):
        for kind in ("published", "equalized"):
            key = kind + "_" + size
            panel = data[key].astype(np.float64)
            if panel.shape != (24, 3, 128):
                raise ValueError("Unexpected Theta panel")
            metrics = geometry(panel)
            final = panel[:, 2]
            result[key] = dict(**metrics, **evaluate(final, _cosine(final)))
        result[key]["partial"] = partial(_cosine(final)[pairs], target, log_gap, family)
        original = data["published_" + size]
        result["permutation_" + size] = retrieval(original, data["permutation_" + size])
        spectral = data["spectral_" + size].astype(float)
        result["spectral_" + size] = dict(
            **retrieval(original, spectral[:, None], final=True),
            **evaluate(spectral, _cosine(spectral)))
        variants = compression(original, data["equalized_" + size])
        result[size + "_compression"] = variants["ratio_of_medians"]
        result[size + "_sensitivity"] = variants
    return result


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel")
    args = parser.parse_args()
    with np.load(args.panel, allow_pickle=False) as archive:
        print(json.dumps(report(archive), indent=2, allow_nan=False))
