"""Recompute Appendix H Tables 46-49 from aligned checkpoint descriptors."""
import argparse
import json

import numpy as np

from downstream.weight_diagnostics import _normalize, neighbour_rates, nested_pairs, summary_blocks
from downstream.weight_features import compare
from downstream.weight_space import epoch_summary
from downstream.weight_uncertainty import _measure, jackknife_se


def nested_row(x, scores):
    """Table 47. Repeat model selection after each method deletion."""
    result = nested_pairs(x, scores)
    drops = [nested_pairs(np.delete(x, i, 0), np.delete(scores, i, 0))["mean"]
             for i in range(len(x))]
    result["se"] = float(jackknife_se(drops))
    return result


def embedding_row(panel, scores):
    """Table 49. Neighbours use all epochs. Both jackknives use the last epoch."""
    methods = np.arange(len(panel))
    rates = neighbour_rates(panel.reshape(len(panel) * 3, -1), methods.repeat(3),
                            np.tile([100, 200, 300], len(panel)))
    final = panel[None, :, 2]
    mean, rho = _measure(final, scores, methods)
    drops = [_measure(final, scores, np.delete(methods, i)) for i in methods]
    se, rho_se = jackknife_se(drops)
    return dict(rates, mean=float(mean), rho=float(rho), se=float(se), rho_se=float(rho_se))


def summary_row(block, scores):
    """Table 48. Compute Euclidean summary distances and the standardized ridge."""
    rates = neighbour_rates(block, np.arange(24).repeat(3))
    final = block[2::3]
    z, _ = _normalize(final, final)
    dist = np.linalg.norm(z[:, None] - z[None], axis=2)
    values = compare(final, scores, distances=dist, draws=1)
    return dict(rates, coordinates=block.shape[1], mean=values["mean"], rho=values["rho"])


def report(data, table, *, null_seed=None):
    """Read only the requested table's arrays. Validate the entire panel before fitting."""
    def array(name, shape):
        if name not in data:
            raise ValueError(f"Missing array {name}")
        values = data[name]
        if (values.shape != shape or values.dtype.kind not in "iuf"
                or not np.isfinite(values).all()):
            raise ValueError(f"Expected finite {name} with shape {shape}")
        return values.astype(float, copy=False)

    if table not in (46, 47, 48, 49):
        raise ValueError("Expected Table 46, 47, 48 or 49")
    if null_seed is not None and table != 48:
        raise ValueError("The Gaussian null is only defined for Table 48")
    if table != 46:
        scores = array("scores", (24, 4))
    if table == 48:
        blocks = summary_blocks(array("balance", (72, 121)), array("function", (72, 120)))
        rows = {k: summary_row(v, scores) for k, v in blocks.items()}
        if null_seed is not None:
            rng = np.random.default_rng(null_seed)
            null = [summary_row(rng.normal(size=(72, 121)), scores) for _ in range(200)]
            stats = {"seed": null_seed, "draws": len(null)}
            for key in ("own_run", "mean", "rho"):
                values = [row[key] for row in null]
                stats[key] = {"mean": float(np.mean(values)), "p95": float(np.percentile(values, 95))}
            rows["gaussian_null"] = stats
        return rows

    variants = {46: ("published", "equalized"), 47: ("published",),
                49: ("published", "equalized", "canonical")}
    panels = {name: array(name, (24, 3, 128)) for size in ("200M", "1B", "3B")
              for name in (f"{variant}_{size}" for variant in variants[table])}
    if table == 46:
        return {k: epoch_summary(v) for k, v in panels.items()}
    if table == 47:
        final = {k: v[:, 2] for k, v in panels.items()}
        for name, width in (("spectra", 1200), ("log_ln", 50), ("global_norm", 1)):
            final[name] = array(name, (24, width))
        return {k: nested_row(v, scores) for k, v in final.items()}
    return {k: embedding_row(v, scores) for k, v in panels.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive")
    parser.add_argument("--table", type=int, required=True, choices=(46, 47, 48, 49))
    parser.add_argument("--null-seed", type=int, help="Draw 200 new Gaussian panels for Table 48")
    args = parser.parse_args()
    with np.load(args.archive, allow_pickle=False) as data:
        print(json.dumps(report(data, args.table, null_seed=args.null_seed), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
