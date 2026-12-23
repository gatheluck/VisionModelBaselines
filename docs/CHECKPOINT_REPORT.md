# Recompute the checkpoint comparisons in Appendix H

The [package scope](SUBMISSION_SCOPE.md) describes the earlier distribution.
The [report command](../downstream/checkpoint_report.py) needs NumPy and
checkpoint descriptors supplied separately. It reads numeric arrays from
one NPZ archive and prints JSON. It never loads a model or a pickle.

## Prepare the input

Use the same 24 eligible CTRL methods in the same order in every array.
Use the experiment's method order for the seeded inner folds in Table 47.
Keep the three checkpoints of each run together in 100, 200, 300 epoch
order. For arrays with 72 rows the order is method first, then epoch.
Match the run and epoch identifiers before stacking. The command checks
dimensions and finite entries. It cannot detect a row permutation after
identifiers have been removed.

| NPZ key | Shape | Meaning | Tables |
| --- | --- | --- | --- |
| `published_SIZE` | 24 × 3 × 128 | Theta pooled embeddings of the original checkpoints | 46, 47, 49 |
| `equalized_SIZE` | 24 × 3 × 128 | Theta embeddings after [energy equalization](WEIGHT_SPACE.md) | 46, 49 |
| `canonical_SIZE` | 24 × 3 × 128 | Theta embeddings of the [canonical copies](WEIGHT_FEATURES.md) | 49 |
| `scores` | 24 × 4 | Unrounded standardized CTRL readout scores at epoch 300 | 47, 48, 49 |
| `spectra` | 24 × 1200 | Eight spectral statistics per tensor for 150 tensors at epoch 300 | 47 |
| `log_ln` | 24 × 50 | Log L2 norms of LayerNorm gains and offsets, including the final pair | 47 |
| `global_norm` | 24 × 1 | L2 norm across all parameter tensors at epoch 300 | 47 |
| `balance` | 72 × 121 | Scale and balance summaries, starting with log patch norm | 48 |
| `function` | 72 × 120 | Ten function summaries per block | 48 |

Replace `SIZE` with each of `200M`, `1B` and `3B`. The score columns
are ImageNet-1K top-1, ADE20K mIoU, NYUv2 RMSE and SSv2 top-1. Leave
COCO out. Reversing the sign of RMSE reverses both the target and its
linear prediction, preserving concordance and profile distances. The
rounded values in the [CTRL table](arxiv54/controlled.csv) lose precision.
For example, given two aligned summary matrices and the full-precision
scores, Table 48 needs only `np.savez("panel.npz", balance=balance, function=function, scores=scores)`.

## Run one table at a time

Each command reads only the keys listed for its table.

```sh
python3 -m downstream.checkpoint_report panel.npz --table 46
python3 -m downstream.checkpoint_report panel.npz --table 47
python3 -m downstream.checkpoint_report panel.npz --table 48
python3 -m downstream.checkpoint_report panel.npz --table 49
```

* Table 46 measures cosine nearest neighbours over all 72 checkpoints,
  excluding the query. The epoch probe withholds an entire run. Its
  predictions are averaged by epoch and also rounded to the nearest
  saved epoch to compute accuracy.
* Table 47 withholds each of the 276 method pairs at epoch 300. The
  [nested ridge](WEIGHT_DIAGNOSTICS.md) selects the penalty on the other
  22 methods. Each jackknife deletion repeats the entire selection and
  prediction procedure. The output includes four task concordances, their
  mean and its standard error (`se`).
* Table 48 standardizes each coordinate over 72 rows for Euclidean
  nearest neighbours. The 300-epoch analysis standardizes over the 24
  final rows, then computes the [standardized ridge and profile
  correlation](WEIGHT_FEATURES.md). The column `mean` is average task
  concordance. The column `rho` is Spearman correlation between descriptor
  distances and distances between standardized task profiles.
* Table 49 uses cosine distances for neighbours and profile correlations,
  with the standardized ridge for concordance. Both standard errors
  (`se`, `rho_se`) omit one method at a time and refit. Use
  [paired uncertainty](WEIGHT_UNCERTAINTY.md) to compare two variants
  across sizes.

## Checks against the revised tables

Starting from the stored summary arrays and full-precision scores, all
six observed rows in Table 46, six in Table 47, five in Table 48 and nine
in Table 49 agreed at the printed precision. These include the six
concordance standard errors in Table 47 and the 18 standard errors in
Table 49. This check starts after checkpoint training and encoding.
See [Theta verification](THETA_REPLAY.md) for the independent extraction
check. The four task evaluations were not repeated here.

The optional Gaussian control draws 200 new panels of 72 × 121 independent
standard normal coordinates. The original random seed was unavailable.
For a reproducible independent check, run

```sh
python3 -m downstream.checkpoint_report panel.npz --table 48 --null-seed 0
```

With the same CTRL scores, seed 0 gave the following results. The original
Table 48 simulation has different values.

| Statistic | Mean of new draws | 95th percentile |
| --- | ---: | ---: |
| Own-run rate | 0.0262 | 0.0562 |
| Pair concordance | 0.5037 | 0.6314 |
| Profile correlation | 0.0007 | 0.1764 |
