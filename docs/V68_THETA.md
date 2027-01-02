# Recompute Table 53 from Theta embeddings

Table numbers refer to v68 unless otherwise stated. For the earlier submission, see the [package scope](SUBMISSION_SCOPE.md).

Use the log directory of the revised study with Python and NumPy:

```sh
python3 -m downstream.v68_theta /path/to/logs
```

The command reads ten external tab-separated files. Embeddings and original
checkpoints are not distributed by this command. Supply these paths relative
to the log directory:

- `weights_ridge/scores_300.tsv` with columns `method`, `ImageNet-1K`,
  `ADE20K`, `NYUv2`, `SSv2`. Use the original 24 full-precision CTRL rows
  at epoch 300. Supply depth error in metres. The reader negates it.
- `weights_energy/theta_{size}_stored.tsv` for the published checkpoints.
- `weights_energy/theta_{size}_equalized.tsv` for energy equalization.
- `weights_canonical/theta_{size}_canonical.tsv` for the canonical form.

Replace `{size}` with each of `200m`, `1b` and `3b`. Each embedding table
has 72 rows with columns `method`, `epochs`, `z0` through `z127`. The
[loader](../downstream/v68_theta.py) aligns the 24 method names across
tables and requires epochs 100, 200 and 300 exactly once per method.
Keep the embeddings from the same revision as the scores. A matching label
does not establish checkpoint identity.

For each size and form, cosine nearest neighbours exclude the query.
The first two rates measure matches of training duration and method,
respectively. The other statistics use the 300-epoch embeddings only.
The [checkpoint comparison](../downstream/checkpoint_report.py)
standardizes embedding coordinates across methods, then fits ridge
regression on the other 22 methods to order each of the 276 pairs. The
concordance averages the four task rates. The profile statistic is the
Spearman correlation of cosine distances with Euclidean distances between
standardized four-task profiles. Delete each method in turn and recompute
the comparison, including standardization, for the jackknife standard errors.

The output contains the six unrounded estimates per row. Each discrepancy
lists the expected value from [Table 53](arxiv68/theta.csv). Exit status 1
indicates a mismatch after rounding to three decimals. Malformed inputs
raise an error.

A single-process replay using the calculation functions on the saved
embeddings and original score table matched all 54 printed values,
including the 18 standard errors. The CLI was separately tested on
synthetic files with deliberately different results. This checks the
analysis after embedding extraction. It does not regenerate transformed
weights or run the Theta encoder.
