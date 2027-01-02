# Recompute Tables 49 and 53 from Theta embeddings

Table numbers refer to v68 unless otherwise stated. For the earlier submission, see the [package scope](SUBMISSION_SCOPE.md).

Use the log directory of the revised study with Python and NumPy:

```sh
python3 -m downstream.v68_epochs /path/to/logs
python3 -m downstream.v68_theta /path/to/logs
```

The first command needs the six energy panels and the scores. The second
reads all ten external tab-separated files. Embeddings and original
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

## Table 49 and Appendix H.3

The epoch command performs cosine neighbour searches over all 72 rows,
excluding the query. Split only the queries into two groups of 12 methods
by median ImageNet score at epoch 300. Each contributes 36 checkpoints.
Fit the epoch probe again for each size and energy condition, withholding
all three checkpoints of the query method together. Check rates to three
decimals and mean probe readings to one. A mismatch returns exit status 1.

The saved descriptors reproduce the 36 measurements and all 12 group
counts. Equalization leaves just one nearest neighbour from another method,
at 3B. Jigsaw Puzzles at 100 epochs selects Context Encoder at 100 epochs.
For each method take the cosine distance between its normalized 100-
and 300-epoch embeddings. Divide the median of the 24 original distances
by the median of the 24 equalized distances. The selected study script
first converts the ratio to two significant figures, then formats that
number as an integer. For example, 243.5625024 becomes 240. Averaging
per-run ratios or rounding the raw result directly to an integer changes
the comparison.

| Size | Ratio of medians | Printed ratio | Spread before | Spread after | Nearest other / own |
| --- | ---: | ---: | ---: | ---: | ---: |
| 200M | 13.3825313 | 13 | 33% | 6.4% | 10.3 |
| 1B | 243.5625024 | 240 | 85% | 4.0% | 22.3 |
| 3B | 264.6524868 | 260 | 101% | 5.6% | 13.7 |

Spread uses all three distinct epoch pairs within each method. Divide
the median of those distances by the median between different methods.
The final column uses the equalized panel only. For each query take the
distance to the nearest other method divided by the distance to the
nearest other checkpoint of the same method, then take the median of
the 72 ratios. All twelve comparisons matched the text at the displayed
precision. The CLI includes the ratios in the equalized rows and reports
the median endpoint distance and spread for both conditions.

## Table 53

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
