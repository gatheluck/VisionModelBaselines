# Weight-space experiments

[Weight-space functions](../downstream/weight_space.py) cover Figure 8's
rescaling, the Table 46 summaries and Table 50's paired aggregation. They
take user-provided tensors, embeddings or validation records. They do not
train models or run Theta. For Tables 47–49, see the separate
[checkpoint comparisons](WEIGHT_DIAGNOSTICS.md).

## Change the parameterization

Use a headless, pre-LayerNorm CTRL ViT-B/16 state with fused QKV, no
LayerScale, no query/key normalization and no rotary embeddings. Use
CPU float64 tensors. The full arm multiplies the patch projection and
four matrices per block by the same factor. Its matrix energy therefore
changes by the square of that factor. The residual arm scales only the
52 residual writes. The LayerNorm arm uses the paired channel multipliers
from the two-seed CIFAR-100 experiment.

```python
from downstream.weight_space import matrix_energy, equalize, rescale
from statistics import median

# states contains all 72 original states, in method-major epoch order.
target = median(matrix_energy(s) for s in states)
balanced = equalize(states[0], target)
shrunk = rescale(states[0], 0.646)
residual = rescale(states[0], 0.25, arm="residual")
layer_norm = rescale(states[0], arm="lngain")
```

Before encoding, compare the final tokens of the transformed model at
the original epsilon with the original model evaluated using epsilon
divided by the squared residual scale in **all** LayerNorms, including
the final one. At unchanged epsilon the two outputs can differ. For the
LayerNorm-only arm the residual scale is one.

## Summarize the measurements

```python
from downstream.weight_space import epoch_summary, paired_accuracy

# Two panels per Theta size, each shaped (24, 3, 128).
for panel in (original_embeddings, equalized_embeddings):
    print(epoch_summary(panel))

# One record per method, arm and seed.
print(paired_accuracy(records))
```

For each method supply the raw embeddings at epochs 100, 200 and 300.
Cosine neighbours exclude the query. The ridge probe holds out a complete
run, centers training features and uses the mean training Gram diagonal
as its penalty. Fit a separate probe on each panel.

For the five-epoch run, each record supplies a method name, an arm
(`orig`, `resid0.25`, `resid4`, `resid16`, `lngain`), seed 0 or 1,
`final_top1` in percent, and `history` ending with
`{"epoch": 5, "val_top1": ...}`. Keep full precision until displaying
the mean with two decimals. Do not mix additional seeds, alternate
learning rates, or longer runs into the paired comparison.

For the files included in the earlier portable release, see the [package scope](SUBMISSION_SCOPE.md).
