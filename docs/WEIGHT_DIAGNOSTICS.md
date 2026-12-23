# Checkpoint comparisons in Tables 47–49

Use NumPy and precomputed descriptors. For Table 47, call
`nested_pairs(descriptors, scores)` from `downstream.weight_diagnostics`.
Supply one 300-epoch row per method, in the experiment's order. Score columns
are ImageNet-1K top-1, ADE20K mIoU, NYUv2 RMSE and SSv2 top-1.
Each of the 276 held pairs shares one fit per task. Five inner folds select
the ridge penalty after training-only standardization and PCA (up to 16
components). True ties are excluded and predicted ties earn half credit.

For Table 48 use the 72 checkpoint summaries in the release's split archive.
The first block contains residual scale followed by ten scale and balance
statistics per layer. The second contains ten function statistics per layer,
with log effective ranks at zero-based positions 2, 4, 6 and 8.

```python
import numpy as np
from downstream.weight_diagnostics import summary_rates

with np.load("split.npz", allow_pickle=False) as data:
    runs = [item.split("_e")[0] for item in data["ids"]]
    print(summary_rates(data["gauge"], data["function"], runs))
```

Expected own-run counts out of 72 are 65 for scale and balance, 64 for
function, 69 combined, 12 for mean log effective rank and 7 for residual
scale. For Table 49 call `neighbour_rates(embeddings, runs, epochs)` separately
for each encoder size and each checkpoint variant. Passing epochs selects
cosine distance and reports both same-epoch and own-run rates.

The [checkpoint report](CHECKPOINT_REPORT.md) runs these calculations on
aligned inputs supplied separately. It adds the 300-epoch comparisons,
method-level jackknife refits and an optional Gaussian simulation. All
observed rows matched the revised tables at printed precision. The
original simulation seed was unavailable.

For the files included in the earlier portable release, see the [package scope](SUBMISSION_SCOPE.md).

For extraction, canonicalization and profile correlations use
[weight features](WEIGHT_FEATURES.md). See also
[paired jackknife estimates](WEIGHT_UNCERTAINTY.md).
