"""Compare transformed public models and the random-scale CTRL panel."""
import numpy as np

from downstream.checkpoint_controls import _cosine
from downstream.weight_diagnostics import _matrix


def public(original, permuted, spectral, families, eligible, scale_ids, scaled):
    """All originals remain in the bank, even models without a permitted permutation."""
    x, y, z, query = map(_matrix, (original, permuted, spectral, scaled))
    n = len(x)
    family = np.asarray(families)
    if (x.shape != y.shape or x.shape != z.shape or family.shape != (n,)
            or query.shape != (len(scale_ids), x.shape[1])):
        raise ValueError("Unaligned public models")

    def indices(values):
        a = np.asarray(values)
        if (a.ndim != 1 or a.dtype.kind not in 'iu' or not len(a)
                or len(set(a)) != len(a) or a.min() < 0 or a.max() >= n):
            raise ValueError("Expected distinct public model indices")
        return a

    copies, subset = indices(eligible), indices(scale_ids)
    if not np.array_equal(np.delete(x, copies, axis=0), np.delete(y, copies, axis=0)):
        raise ValueError("Ineligible models must be unchanged")

    def neighbours(rows):
        d = _cosine(rows)
        np.fill_diagonal(d, np.inf)
        return float(np.mean(family == family[d.argmin(1)])), d.min(1)

    def compare(rows, source):
        d = _cosine(np.vstack([x, rows]))[n:, :n]
        return int((d.argmin(1) == source).sum()), d[np.arange(len(rows)), source]

    base, within = neighbours(x)
    hits, shifts = compare(query, subset)
    return dict(original=base, permuted=neighbours(y)[0],
                chance=float((np.equal.outer(family, family).sum()-n)/(n*(n-1))),
                permutation_source=compare(y[copies], copies)[0],
                spectral_source=compare(z, np.arange(n))[0], scaled_source=hits,
                farther=int((shifts > within[subset]).sum()))


def reverse(trained, random, factors, passed, seed_cosine):
    """Compare recorded best cosines against trained and unscaled random banks."""
    t, r, c = [np.asarray(v, dtype=np.float64) for v in (trained, random, factors)]
    ok = np.asarray(passed)
    if (t.ndim != 1 or not len(t) or t.shape != r.shape or t.shape != c.shape
            or t.shape != ok.shape or ok.dtype.kind != "b" or not np.all(np.abs(t) <= 1)
            or not np.all(np.abs(r) <= 1) or not -1 <= seed_cosine < 1
            or not (np.isfinite(c) & (c > 0)).all()):
        raise ValueError("Invalid nearest similarities or transformation metadata")
    closer = r > t
    gap = float(np.median(1-r))
    return dict(random=int(closer.sum()), shrunk=int((c < 1).sum()), passed=int(ok.sum()),
                shrunk_random=int(closer[c < 1].sum()), passed_random=int(closer[ok].sum()),
                distance=gap, relative_distance=gap/(1-seed_cosine))
