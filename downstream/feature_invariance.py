"""Recompute Appendix H.14 feature maps and agreement-plane sensitivity."""
from fractions import Fraction
import json

import numpy as np

from downstream.agreement_plane import _local, _rank_designs
from downstream.arxiv54 import DATA, _rows, geometry
from downstream.representation_plane import _correlation, fit_task

VARIANTS = ("raw", "center", "standard", "whiten")


def transform(features, kind):
    """Fit each map separately on the supplied population, then normalize rows."""
    import torch
    if (kind not in VARIANTS or features.ndim != 2 or len(features) < 2
            or not features.shape[1] or not torch.isfinite(features).all()):
        raise ValueError("Expected a known transform and finite feature matrix")
    x = features.float()
    if kind != "raw":
        x = x - x.mean(0)
    if kind == "standard":
        scale = x.std(0)
        active = scale > scale.max() * 1e-6
        if not active.any():
            raise ValueError("No varying channels")
        x = x[:, active] / scale[active]
    elif kind == "whiten":
        centered = x.double()
        values, basis = torch.linalg.eigh(centered.T @ centered / (len(x) - 1))
        if values.mean() <= 0:
            raise ValueError("Zero covariance")
        scale = values.clamp_min(.01 * values.mean()).sqrt()
        x = ((centered @ basis) / scale).float()
    return torch.nn.functional.normalize(x)


def measure(features, reference, labels, kind, *, chunk_size=None):
    """Rows must identify the same images in order. Labels are ImageNet class IDs."""
    import torch
    n = len(features)
    if chunk_size is None:
        chunk_size = n
    if (n <= 20 or len(reference) != n or labels.shape != (n,) or labels.dtype != torch.long
            or labels.min() < 0 or labels.max() >= 1000 or chunk_size < 1
            or reference.device != features.device or labels.device != features.device):
        raise ValueError("Need aligned features, labels and at least 21 samples")
    model, ref = (transform(matrix, kind) for matrix in (features, reference))
    hits = correct = 0
    for start in range(0, n, chunk_size):
        batch = slice(start, min(start + chunk_size, n))

        def neighbors(vectors):
            scores = vectors[batch] @ vectors.T
            scores[:, batch].fill_diagonal_(-torch.inf)
            return scores.topk(20, dim=1)

        similarities, ids = neighbors(model)
        comparison = neighbors(ref).indices
        hits += int((ids[:, :10, None] == comparison[:, None, :10]).any(2).sum())
        classes = labels[ids]
        votes = similarities.new_zeros((len(ids), 1000))
        support = torch.zeros_like(votes)
        votes.scatter_add_(1, classes, torch.ones_like(similarities))
        support.scatter_add_(1, classes, similarities.clamp_min(0))
        winners = (votes + .001 * support).argmax(1)
        correct += int((winners == labels[batch]).sum())
    return {"agreement": hits / (10*n), "accuracy": correct / n}


def _exact_local(columns, target, family):
    """Solve the one- or two-coordinate rank fit without splitting prediction ties."""
    predictions = [None] * len(target)
    for group in np.unique(family):
        held = family == group
        denominator = int((~held).sum()) + 1

        def ranks(column):
            # Twice the centered midrank is integral even for unseen test values.
            train = np.sort(column[~held])
            return (train.searchsorted(column) + train.searchsorted(column, side="right")
                    + 1 - denominator)

        x = ranks(columns[0])
        y = ranks(target)

        def dot(a, b):
            return int(a[~held] @ b[~held])

        xx, xy = dot(x, x), dot(x, y)
        if len(columns) == 1:
            numerator, determinant = xy * x, xx
        else:
            z = ranks(columns[1])
            zz, xz, zy = dot(z, z), dot(x, z), dot(z, y)
            determinant = xx * zz - xz**2
            numerator = x * (xy * zz - zy * xz) + z * (zy * xx - xy * xz)
        if not determinant:
            raise ValueError("Singular family fit")
        # The intercept 1/2 and common factor 1/2 do not affect rank ordering.
        for i in np.flatnonzero(held):
            predictions[i] = Fraction(int(numerator[i]), determinant * denominator)
    order = {p: i for i, p in enumerate(sorted(set(predictions)))}
    return _correlation([order[p] for p in predictions], target), len(order)


def qr_diagnostic(columns, target, family):
    """Measure sensitivity to QR fitting and an alternate dot-product order."""
    from downstream.representation_nested import _relative_ranks
    predictions = np.empty(len(target))
    for group in np.unique(family):
        held = family == group
        train, test = _rank_designs(columns, ~held, held)
        q, r = np.linalg.qr(train)
        weights = np.linalg.solve(r, q.T @ _relative_ranks(target[~held], target[~held]))
        order = [2, 0, 1]
        predictions[held] = np.einsum("ij,j->i", np.ascontiguousarray(test[:, order]), weights[order])
    return _correlation(predictions, target)


def report(root=DATA):
    tasks = geometry(root)
    rows = _rows(root, "plane", 105)
    variants = _rows(root, "plane_invariant", 105)
    return compare_transforms(rows, variants, tasks)


def compare_transforms(rows, variants, tasks):
    """Refit after replacing only the image-level agreement coordinate."""
    if [r["model"] for r in variants] != [r["model"] for r in rows]:
        raise ValueError("Unaligned model order")
    family = np.array([r["family"] for r in rows])
    y = np.array([float(r["patch_agreement"]) for r in rows])
    raw = np.array([float(r["image_agreement"]) for r in rows])
    rho, scores = {}, {}
    for kind in VARIANTS:
        x = raw if kind == "raw" else np.array([float(r[kind]) for r in variants])
        if not ((x >= 0) & (x <= 1)).all():
            raise ValueError("Invalid agreement")
        rho[kind] = _correlation(x, raw)
        scores[kind] = {}
        for task in tasks:
            keep = np.array([bool(r[task]) for r in rows])
            target = np.array([float(r[task]) for r in rows if r[task]])
            if task == "nyuv2":
                target *= -1
            a, b, f = x[keep], y[keep], family[keep]
            fit = fit_task(a, b, target, f)
            exact, count = _exact_local([a, b], target, f)
            scores[kind][task] = dict(n=len(f), angle=fit["theta"],
                                      global_x=fit["rho_x"], global_xy=fit["rho_xy"],
                                      local_x=_exact_local([a], target, f)[0],
                                      local_xy=exact, distinct_local_xy=count,
                                      qr_local_xy=qr_diagnostic([a, b], target, f),
                                      float_local_xy=_local([a, b], target, f))
    change = {key: max(abs(scores[k][t][key] - scores["raw"][t][key])
                       for k in VARIANTS[1:] for t in tasks)
              for key in ("global_x", "global_xy", "local_x", "local_xy")}
    return dict(rho=rho, scores=scores, max_change=change)


if __name__ == "__main__":
    print(json.dumps(report(), allow_nan=False, indent=2))
