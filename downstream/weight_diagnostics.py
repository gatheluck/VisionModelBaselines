"""Checkpoint diagnostics for the revised weight-space appendix."""

from itertools import combinations

import numpy as np


def _matrix(x):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2 or len(a) < 2 or not a.shape[1] or not np.isfinite(a).all():
        raise ValueError("expected finite descriptor rows")
    return a


def _normalize(train, test):
    mu, sd = train.mean(0), train.std(0)
    active = sd > np.maximum(1e-15, 1e-12 * abs(mu))
    if not active.any():
        raise ValueError("no varying coordinates")
    return tuple((a[:, active] - mu[active]) / sd[active] for a in (train, test))


def neighbour_rates(x, runs, epochs=None):
    """Table 48 uses standardized Euclidean distance. Supply epochs for Table 49 cosine."""
    x = _matrix(x)
    labels = {"own_run": np.asarray(runs)}
    if epochs is None:
        z, _ = _normalize(x, x)
        distance = ((z[:, None] - z[None, :]) ** 2).sum(axis=-1)
    else:
        labels["same_epoch"] = np.asarray(epochs)
        lengths = np.linalg.norm(x, axis=1)
        if not lengths.all():
            raise ValueError("cosine requires nonzero rows")
        unit = x / lengths[:, None]
        distance = 1 - unit @ unit.T
    if any(v.shape != (len(x),) for v in labels.values()):
        raise ValueError("expected a label per checkpoint")
    np.fill_diagonal(distance, np.inf)
    neighbours = distance.argmin(1)
    return {k: float(np.mean(v == v[neighbours])) for k, v in labels.items()}


def _grid(x, y, train, test):
    """Train-only PCA ridge with a free intercept for all 11 penalties."""
    a, b = _normalize(x[train], x[test])
    kernel = a @ a.T / a.shape[1]
    eigen, vectors = np.linalg.eigh(kernel)
    keep = np.flatnonzero(eigen > max(1., eigen[-1]) * 1e-12)[-16:]
    basis = vectors[:, keep]
    penalty = np.logspace(-6, 4, 11) * eigen[keep].sum() / len(train)
    center = y[train].mean(0)
    projected = basis.T @ (y[train] - center)
    transfer = b @ a.T @ basis / a.shape[1]
    return center + transfer @ (projected / (penalty[:, None] + eigen[keep])[..., None])


def nested_pairs(descriptors, scores):
    """Table 47. One common model per held pair, separate penalty per task."""
    x, y = _matrix(descriptors), _matrix(scores)
    if len(x) < 8 or y.shape != (len(x), 4) or not (np.ptp(y, axis=0) > 0).all():
        raise ValueError("expected four varying scores per method and at least eight methods")
    indices = np.arange(len(x))
    wins = []
    for i, j in combinations(indices, 2):
        train = np.delete(indices, [i, j])
        order = np.random.default_rng(20261212).permutation(train)
        errors = np.zeros((11, 4))
        for val in np.array_split(order, 5):
            predicted = _grid(x, y, np.setdiff1d(train, val), val)
            errors += np.square(predicted - y[val]).sum(1)
        predicted = _grid(x, y, train, [i, j])
        diff = (predicted[:, 0] - predicted[:, 1])[errors.argmin(0), np.arange(4)]
        truth = np.sign(y[i] - y[j])
        wins.append(np.where(truth == 0, np.nan, (1 + np.sign(diff) * truth) / 2))
    rates = np.nanmean(wins, axis=0)
    return {"pairs": len(wins), "concordance": rates.tolist(), "mean": float(rates.mean())}


def summary_rates(balance, function, runs):
    """Table 48 own-run rates from the two released split descriptor blocks."""
    blocks = summary_blocks(balance, function)
    _, counts = np.unique(runs, return_counts=True)
    if len(counts) != 24 or not (counts == 3).all():
        raise ValueError("expected three checkpoints per method")
    return {name: neighbour_rates(x, runs)["own_run"] for name, x in blocks.items()}


def summary_blocks(balance, function):
    """Split the 72 rows into the five observed descriptor sets of Table 48."""
    g, f = _matrix(balance), _matrix(function)
    if g.shape != (72, 121) or f.shape != (72, 120):
        raise ValueError("expected 72 checkpoints with 121 and 120 coordinates")
    ranks = f.reshape(72, 12, 10)[:, :, [2, 4, 6, 8]]
    return {
        "balance": g,
        "function": f,
        "combined": np.column_stack((g, f)),
        "mean_log_effective_rank": ranks.mean(axis=(1, 2))[:, None],
        "residual": g[:, :1],
    }
