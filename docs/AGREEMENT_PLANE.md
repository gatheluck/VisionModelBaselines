# Figure 7 and Appendix D.2

See the [package scope](SUBMISSION_SCOPE.md) and the [revised analysis guide](ARXIV_54.md).
From the repository root, run `python3 -m downstream.agreement_plane` with NumPy.
It prints JSON for the fixed references, reference selection and reference-free
analysis. It reads aggregate observations and requires no checkpoints or images.

## Reading the results

The horizontal coordinate compares pooled features to DINOv3-7B on 10,000
ImageNet-1K validation images. The vertical coordinate compares 7 × 7 spatial
features to π³ (Pi3X weights) on 2,000 of those images. Their Spearman
correlation over 105 models is 0.0345. The displayed arrows and fold ranges
share a rotation of −3.395 degrees to place ImageNet-1K at zero. The points
stay in their original coordinates.

| Task | Display angle | Image only | Image and patch | Both, ranks in training families |
| --- | ---: | ---: | ---: | ---: |
| ImageNet-1K | 0° | 0.90 | 0.89 | 0.87 |
| SSv2 | 15° | 0.67 | 0.70 | 0.67 |
| COCO | 44° | 0.29 | 0.54 | 0.55 |
| ADE20K | 57° | 0.15 | 0.73 | 0.75 |
| NYUv2 | 73° | −0.12 | 0.73 | 0.78 |

Each correlation compares pooled predictions across seven held-out families
with observed task ranks. Lower NYUv2 RMSE gets a higher rank. The first
two correlations use ranks shared across folds. The last column ranks
each training split separately. For a held-out value, count the training
values below it (`b`) and equal to it (`e`). Its percentile is
`(b + e/2 + 1/2) / (n_train + 1)`. The JSON also gives correlations within
individual families with at least four members for the two dense tasks.
The fold ranges describe refitted directions, not confidence intervals.

## Inputs and reference selection

- [Fixed coordinates and task scores](arxiv54/plane.csv) follow Table 31.
  The two reference models are excluded. COCO omits the untrained detectors
  for CaiT and HighwayNet, leaving 103 rows. Use these task scores for this
  figure because 24 models use the separate protocol F.
- [Additional observations](arxiv54/plane_dense.csv) give patch agreement
  with π³ on 2,000 ADE20K and 1,449 NYUv2 images. Both rankings correlate
  at 0.97 with the ImageNet-1K patch ranking. The final row adds π³ and
  its image coordinate and scores for the 106-model analyses.
- [Candidate patch agreements](arxiv54/plane_candidates.csv) compare 142
  representations with the 106 models in column order. The `blocked` field
  lists families that cannot use that row as a reference when held out.
  The two additional CLIP candidates each belong to two families. RGB
  blocks have no family. Candidate order breaks ties.
- [Position-centered agreements](arxiv54/plane_centered.csv) cover the same
  106 models. The centered and original matrices supply the reference-free
  comparison.

For Tables 32 and 33, each outer fold selects a patch reference by pooled
prediction across its six training families. Exclude the candidate itself
from training and rank within each training split at both levels. The
selected references give 0.52 on ADE20K and 0.72 on NYUv2. The earlier
`representation_reference` evaluator uses a different ranking convention.
The reference-free comparison selects a matrix, distance transform and
two to four principal coordinates within each outer training split. It
gives 0.66 and 0.56 respectively.

## Starting with features

For pooled image features, use `nearest_neighbors(features, search_k=20)`
from `downstream.representation_neighbors` for each model, followed by
`agreement_matrix` on the resulting list. This retains the first ten cosine
neighbors after excluding the query. For spatial maps, use PyTorch and
pass aligned, already pooled tensors in image, channel, row, column order.
This small example checks that two identical grids give agreement one.

```sh
python3 -c 'import torch; from downstream.agreement_plane import patch_agreement; x = torch.randn(3, 8, 7, 7); print(patch_agreement([x, x])[0, 1])'
```

The search excludes every patch of the query image. With
`center_positions=True`, subtract the per-position mean across images
after normalization and normalize again. Exclude zero vectors from each
model's search and average the shared fraction of ten neighbors only over
queries valid in both models. Reindex neighbors to the original grid before
comparing them. Exact ties can depend on the backend and on the removal of
zero rows. The example checks the calculation on synthetic inputs. The
release does not include the original feature tensors or repeat extraction.

## Model size in Appendix H.14

Run `python3 -m downstream.parameter_plane` with NumPy. The
[model summaries](arxiv54/plane_ranks.csv) cover 104 models. LeNet-5 lacks
a qualifying matrix with both dimensions at least 32. COCO uses 102 models
after the detector check. Hold out one family at a time. Global ranks use the
whole eligible population. Local ranks use only the training families as
references. Rank parameter counts directly since taking logs preserves order.

Adding size changes global Spearman correlation from 0.721 to 0.846 for
ADE20K and 0.717 to 0.805 for NYUv2. Local results are 0.744 to 0.878 and
0.772 to 0.813. On NYUv2 the global change is −0.014 without supervised
models, +0.002 without visual self-supervision and −0.186 without both.

The two additional columns average log rank divided by dimension in the
form `mean(log(rank / min(rows, columns)))` over eligible matrices.
Stable rank uses squared Frobenius norm divided by squared spectral norm.
Effective rank uses the exponential of entropy of normalized singular values,
following H.11. This is a sensitivity check across 9,788 matrices. The exact
H.14 effective-rank convention and power-law fits remain unverified.

## Feature transformations in Appendix H.14

Run `python3 -m downstream.feature_invariance` with NumPy to recompute the
four variants for five tasks. The [three additional coordinates](arxiv54/plane_invariant.csv)
follow the 105 rows of the main plane. The patch coordinate remains fixed.
The two failed COCO detectors are omitted before ranking. The same order of
task directions holds in all four variants.

To measure a new coordinate, call `measure(features, reference, labels, kind)`
from that module with PyTorch. Supply the same 10,000 images in the same order
in two float32 feature matrices and a matching int64 ImageNet label vector.
The two widths may differ. Fit each transform separately. Use `raw`, `center`,
`standard` or `whiten`. Standardization drops channels at or below one
millionth of the largest sample standard deviation. Whitening floors covariance
eigenvalues at one percent of their mean. Normalize rows, exclude self,
measure overlap among ten neighbors and compute accuracy by voting among
twenty. Positive similarity contributes a small tie breaker. The default
uses a full similarity matrix as in the source. Passing a smaller
`chunk_size` reduces memory and can affect neighbors at numerical ties.

The local rank fit uses integer midranks and rational predictions for the
one- and two-coordinate fits. This keeps exactly equal predictions tied
before computing Spearman correlation. The maximum changes for the image
coordinate and both coordinates are 0.06769 and 0.05913 globally, 0.09714
and 0.05035 locally. For whitened COCO the ordinary least-squares calculation
can split four groups of tied predictions at about 1.1e−16. The report
retains `float_local_xy` for comparison. The observed floating-point change
of 0.05206 depends on the numerical environment. The exact result satisfies
the draft bound of 0.051. The additional `qr_local_xy` diagnostic
fits by QR decomposition and adds the patch term, intercept and image
term in an alternative evaluation order. On the tested system this
reproduced the source notes' change of 0.050030 (0.548699 to 0.598729).
This is a sensitivity check. The original numerical environment remains
unknown, so the exact tied result stays primary.

## Power-law sensitivity in H.14

The original per-matrix exponent fitter is unavailable. To compare
explicit alternatives, use the positive squared singular values of each
weight matrix with both dimensions at least 32. Fit a continuous Pareto
tail by maximum likelihood. Try each lower cutoff through the 80th
percentile (index rounded down). `left` minimizes the maximum absolute
difference at the left edge of each empirical CDF step. `two_sided`
uses both edges. `fixed` uses only the final cutoff. Discard no matrices
silently. A constant spectrum cannot define this fit.

Given a mapping from each of the 104 model names in
[the parameter table](arxiv54/plane_ranks.csv) to its eligible singular
value vectors, run:

```python
import numpy as np
from downstream.parameter_plane import power_law, power_report

panel = {name: np.mean([power_law(s, "left") for s in spectra], axis=0)
         for name, spectra in by_model.items()}
print(power_report(panel))
```

Each row averages the exponent and the product of the exponent with
the base-10 logarithm of that matrix's largest eigenvalue. To analyze
known estimates directly, supply those two means in the same order.
The output is the change in held-out correlation when adding one
statistic to image agreement, patch agreement and model size.
The three checks below use 9,788 matrices. All fits hold out families.

| Cutoff | SSv2 global, exponent | ADE20K local, weighted | NYUv2 local, weighted |
|---|---:|---:|---:|
| Study record | 0.005735 | 0.018044 | 0.017244 |
| Left | 0.004961 | 0.017735 | 0.016135 |
| Two-sided | 0.005388 | 0.017170 | 0.016540 |
| Fixed | 0.005895 | 0.019912 | 0.018706 |

None matches all three recorded values. Treat the alternatives as
sensitivity checks until the original fitter or estimates are available.
