# From ViT weights to the checkpoint comparisons

Appendix H of v54 uses 24 CTRL runs at epochs 100, 200 and 300. Supply the
headless pre-LayerNorm state in the [weight-space format](WEIGHT_SPACE.md).
Use PyTorch for these operations and NumPy for the statistics.

```python
from downstream.weight_features import alignment, canonical, descriptors

balance, function = descriptors(state, heads=12)
transformed, multiplier = canonical(state)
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
