"""Paired leave-one-method-out standard errors for Appendix H."""
import numpy as np

from downstream.weight_features import compare


def jackknife_se(drops):
    """Standard error from leave-one-method-out refits, one row per deletion."""
    se = np.std(drops, axis=0) * np.sqrt(len(drops) - 1)
    return np.where(np.ptp(drops, axis=0) == 0, 0., se)


def paired_summary(first, drop_first, second, drop_second):
    """Summarize concordance and profile correlation, in this order."""
    a, b, x, y = map(lambda v: np.asarray(v, dtype=float),
                     (first, second, drop_first, drop_second))
    if (a.shape != (2,) or b.shape != (2,) or x.ndim != 2 or x.shape != y.shape
            or len(x) < 2 or x.shape[1] != 2 or not all(np.isfinite(v).all() for v in (a, b, x, y))):
        raise ValueError("Expected two metrics and corresponding finite method deletions")

    def summary(estimate, drops):
        se = jackknife_se(drops)
        return {"estimate": estimate.tolist(), "se": se.tolist()}

    return {"first": summary(a, x), "second": summary(b, y),
            "difference": summary(a - b, x - y)}


def _measure(panel, scores, indices):
    results = []
    for embeddings in panel:
        subset = embeddings[indices]
        norms = np.linalg.norm(subset, axis=1, keepdims=True)
        if not (norms > 0).all():
            raise ValueError("Cosine distance requires nonzero embeddings")
        unit = subset / norms
        # The permutation p value is unused here.
        report = compare(subset, scores[indices], distances=1 - unit @ unit.T, draws=1)
        results.append([report["mean"], report["rho"]])
    return np.mean(results, axis=0)


def compare_embeddings(first, second, scores):
    """Compare two checkpoint variants, optionally averaging across Theta sizes."""
    y = np.asarray(scores, dtype=float)
    if y.ndim != 2 or len(y) < 5 or y.shape[1] != 4:
        raise ValueError("Expected four scores for each of at least five methods")

    def panel(values):
        array = np.asarray(values, dtype=float)
        if array.ndim == 2:
            array = array[None]
        if array.ndim != 3 or not len(array) or array.shape[1] != len(y):
            raise ValueError("Expected [size, method, feature] or [method, feature]")
        return array

    left, right = panel(first), panel(second)
    if left.shape != right.shape:
        raise ValueError("Both variants must have matching dimensions")
    rows = np.arange(len(y))

    def evaluate(values):
        full = _measure(values, y, rows)
        drops = [_measure(values, y, np.delete(rows, i)) for i in rows]
        return full, drops

    return paired_summary(*evaluate(left), *evaluate(right))
