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


def norm_descriptor(state):
    """Return 42 log-RMS quantiles followed by log size and matrix energy."""
    groups = ([], [])
    count = 0
    energy = 0.
    for tensor in state.values():
        if not tensor.is_floating_point():
            continue
        count += tensor.numel()
        if not tensor.ndim:
            continue
        x = tensor.detach().double().square()
        rms2 = float(x.mean())
        if not np.isfinite(rms2):
            raise ValueError("Invalid floating-point tensor")
        groups[int(tensor.ndim == 1)].append(.5 * np.log(max(rms2, 1e-24)))
        if tensor.ndim >= 2:
            energy += float(x.sum())
    if not all(groups) or not 0 < energy < np.inf:
        raise ValueError("Expected vectors and nonzero matrix energy")
    parts = [np.percentile(group, np.arange(0, 101, 5)) for group in groups]
    return np.concatenate([*parts, np.log([count, energy])])


def _unit_rows(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("Expected finite nonzero embeddings")
    return x / norms


def norm_report(descriptors, families, embeddings):
    """Compare family retrieval and pairwise distances on the 36-model panel."""
    from downstream.representation_plane import _correlation
    x, f = _matrix(descriptors), np.asarray(families)
    sizes = ("200M", "1B", "3B")
    if x.shape != (36, 44) or f.shape != (36,) or set(embeddings) != set(sizes):
        raise ValueError("Incomplete public comparison")
    pairs = np.triu_indices(36, 1)
    distances = {}
    for size in sizes:
        z = _unit_rows(_matrix(embeddings[size]))
        if len(z) != len(f):
            raise ValueError("Unaligned public embeddings")
        distances[size] = (1 - z @ z.T)[pairs]
    out = {}
    for label, values in (("quantiles", x[:, :42]), ("extended", x)):
        u = _unit_rows((values-values.mean(0))/(values.std(0)+1e-12))
        d = 1 - u @ u.T
        np.fill_diagonal(d, np.inf)
        out[label] = dict(family_hit=float(np.mean(f == f[d.argmin(1)])))
        for size in sizes:
            out[label][size] = float(_correlation(d[pairs], distances[size]))
    return out


def retrieval(query, bank, source, target):
    """Score an H.9 query against all candidates including the source."""
    b = _matrix(bank)
    q = np.asarray(query, dtype=float)
    if (q.shape != b.shape[1:] or source == target or not 0 <= target < len(b)
            or not 0 <= source < len(b)):
        raise ValueError("Expected distinct indices and matching widths")
    scores = _unit_rows(b) @ _unit_rows(q[None])[0]
    d = np.linalg.norm(b-q, axis=1)
    scale = np.linalg.norm(b[target])
    return dict(target=float(scores[target]), source=float(scores[source]),
                nearest=int(scores.argmax()), rank=1+int((scores > scores[target]).sum()),
                norm_ratio=float(np.linalg.norm(q)/scale), relative_l2=float(d[target]/scale),
                l2_rank=1+int((d < d[target]).sum()))


def transfer(root=None):
    """Read each of ten fitted transformations on three evaluation encoders."""
    from downstream.arxiv54 import DATA, _rows
    rows = _rows(DATA if root is None else root, "transfer", 30)
    sizes = ("200M", "1B", "3B")
    expected = {(size, trained, query, target) for size in sizes for trained in sizes
                for query in ("primary", "secondary") for target in ("different", "earlier", "random")
                if trained == "200M" or (query == "primary" and target != "random")}
    for row in rows:
        key = tuple(row[k] for k in ("evaluated", "trained", "query", "target"))
        if key not in expected:
            raise ValueError("Unexpected or repeated transfer")
        expected.remove(key)
        n = 73 if row["target"] == "random" else 72
        if int(row["pool"]) != n or row["source_nearest"] not in ("0", "1"):
            raise ValueError("Invalid candidate bank")
        row["pool"] = n
        row["source_nearest"] = bool(int(row["source_nearest"]))
        for k in ("start", "rank", "l2_rank", "raw_rank", "spectral_rank"):
            row[k] = int(row[k])
            if not 1 <= row[k] <= n:
                raise ValueError("Rank outside bank")
        for k in ("norm_ratio", "relative_l2"):
            row[k] = float(row[k])
            if not np.isfinite(row[k]) or row[k] < 0 or (k == "norm_ratio" and row[k] == 0):
                raise ValueError("Invalid distance or norm")
    return rows
