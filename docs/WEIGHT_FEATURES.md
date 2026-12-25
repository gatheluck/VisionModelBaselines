# From ViT weights to the checkpoint comparisons

Appendix H of v54 uses 24 CTRL runs at epochs 100, 200 and 300. Supply the
headless pre-LayerNorm state in the [weight-space format](WEIGHT_SPACE.md).
Use PyTorch for these operations and NumPy for the statistics.

```python
from downstream.weight_features import alignment, canonical, composition, descriptors

balance, function = descriptors(state, heads=12)
transformed, multiplier = canonical(state)
ratios = composition(state, heads=12)
mean_log_alignment = alignment(state).log().mean().item()
```

- **Table 48.** Stack the 121 scale and balance coordinates and 120 function
  coordinates separately across checkpoints. Use the original states.
  The scale coordinates start with log patch norm. Each block contributes
  four statistics of log absolute gains, two offset RMS values and four
  balance statistics. The function coordinates include log effective ranks
  relative to the smaller matrix dimension. Pass both arrays to
  [summary_rates](WEIGHT_DIAGNOSTICS.md).
- **Table 49.** The independent FP64 copy has patch norm 26.66, unit gains
  and zero offsets in block normalization layers. Each query/key and
  value/output pair is balanced with the affine bias included on the QKV
  side. To check functional equivalence, compare this model at its usual
  LayerNorm epsilon to an original copy using epsilon divided by the square
  of the returned multiplier throughout. Table 48 divides the output
  projection by the patch norm, so its value/output log balance need not
  vanish on this copy. Supply a Theta encoder separately for embeddings.
- **Section H.13.** The 45 alignment ratios omit the three missing outgoing
  comparisons in the last block. Each row starts with attention to MLP,
  then MLP to attention, attention to attention and MLP to MLP.

## Composition and alignment

For H.13, `composition` uses the Frobenius norm of each product
divided by the product of the two Frobenius norms. Fold the input
LayerNorm gains into QKV and the first MLP projection. Ignore biases.
Each block contributes the median output/value and query/key ratios
across heads, the MLP product and the attention-to-MLP product. All
but the last also contribute the MLP-to-next-QKV product. This yields
59 values. The 45 spectral alignment scores above use a different denominator.

Run `python3 -m downstream.composition_report panel.npz` on a local
NumPy archive. Use the same 24 methods in all arrays. Provide the
[checkpoint controls](CHECKPOINT_CONTROLS.md) arrays `matrix_spectra`
(24, 3, 49, 8), `families` (24) and `scores` (24, 4). Add positive
`composition` (72, 59) and `alignment` (72, 45) arrays in method-major
order, epochs 100, 200, 300, and `copies` (24, 45) for the matched
300-epoch random singular-vector controls. Supply ratios before taking
logs and omit absent final-block transitions.

Standardize log columns across all 72 checkpoints, then compare the
24 final checkpoints (every third row). The alignment profile
correlation is 0.787889 with cosine distance and 0.772002 with Euclidean
distance. The cubic diagnostic regresses the mean log composition ratio
on mean log effective rank at epoch 300. Adjust pair ranks for differences
in rank, log energy and family. This gives 0.102461. These choices recover
the reported rounded values. The supplementary verification
scripts use separate permutation counts.

Run `python3 -m downstream.composition_report panel.npz --study`.
Use the original panel order, as listed in the
[checkpoint index](arxiv54/study_order.csv), without sorting by ID.
Restart the generator at seed 20261219 for each one-sided test. Permute
the predictor's rows and columns together and refit any controls. Count
ties as exceedances and add one to both count and denominator.

| Comparison | Draws | Exceedances | Corrected p |
| --- | ---: | ---: | ---: |
| Normalized alignment | 10,000 | 2,610 | 0.261074 |
| Cubic adjustment | 2,000 | 318 | 0.159420 |

These match the archived statistics for v54. Using `--draws 10000` for
both instead gives 0.16518 for the cubic test. The normalized correlation
0.063461 rounds directly to 0.063. Rounding to four decimals first can
give the reported 0.064. The original rounding order is unknown.

## Compare the 300-epoch descriptors

```python
import numpy as np
from downstream.weight_features import compare

unit = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
report = compare(embeddings, scores, distances=1 - unit @ unit.T)
```

Supply one row per method in matching order. Scores are ImageNet top-1,
ADE20K mIoU, NYUv2 RMSE and SSv2 top-1. The sign of RMSE cancels in
both metrics. Ridge uses all-method descriptor standardization followed
by training-only centering and a penalty equal to the mean kernel diagonal
for each held pair. The profile statistic compares user-supplied distances
(cosine for embeddings in the example) with Euclidean distances between
standardized scores. A one-sided Mantel test permutes method identities.
Specify the recorded distance matrix for other descriptors. This calculation
does not estimate jackknife errors, run Theta or retrain a backbone.

See the [earlier package scope](SUBMISSION_SCOPE.md) for the portable release.
