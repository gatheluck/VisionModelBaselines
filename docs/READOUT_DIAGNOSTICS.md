# Measuring frozen features and first-layer gradients

These table numbers refer to the revised study (v54). The [earlier submission](SUBMISSION_SCOPE.md) uses different numbering. See [frozen readout training](STANDARDIZED_READOUT.md) for the related controls.

## Final LayerNorm (Table 37)

Call `layer_norm_report(layer, training)` from
[readout diagnostics](../downstream/readout_diagnostics.py) on the final affine
LayerNorm and its **inputs**, containing only the ADE20K training patch tokens
with channels last. Use the actual checkpoint's epsilon. Count every token
once. Repeat at 100, 200 and 300 epochs. The output contains the offset to
gain norm ratio, the residual norm relative to the output mean, and the mean
square across channels of the dataset mean before the affine transform.
The latter is recovered from the output mean by subtracting the offset
and dividing by the gain. Zero gains make this recovery undefined.

The recorded comparison excludes SplitBrain and CMC. Show SimCLR v1,
SimCLR v2, Barlow Twins and SwAV separately. For the other 26 methods
take the maximum offset to gain ratio and the minimum relative residual
at each epoch.

## Adam gradient measurements (Table 38)

Use a fresh Adam head at each condition with the 300-epoch checkpoint,
seed 0 and matched training order. Fit each intervention on the training
split. Use the mean after the intervention. Record the gradient after each
backward pass before clipping or updating. Pass the same first biased
linear or ungrouped 1-by-1 convolution layer on every step.

This small CPU example uses synthetic features and a linear projection.

```python
import torch
from downstream.standardized_readout import fit_channels
from downstream.readout_diagnostics import GradientRatio, shift_vector

torch.manual_seed(0)
x = torch.randn(32, 8)
shift = shift_vector(fit_channels([x]), "dense", 10)
features = x + shift
meter = GradientRatio(fit_channels([features]).mean)
layer = torch.nn.Linear(8, 3)
optimizer = torch.optim.Adam(layer.parameters(), lr=0.001)
for batch in features.split(8):
    optimizer.zero_grad()
    layer(batch).square().mean().backward()
    meter.update(layer)
    optimizer.step()
print(meter.report())
```

For raw features omit the shift. For a single channel use `"axis"` at
10, selecting the lower median spread in stable order. The dense direction
uses seed 20261215. Each shift has length ten times the norm of channel
standard deviations including the variance regularizer. The dense helper
also supports 3 and 30 for the additional controls.

The meter removes the bias gradient times the input mean from the weight
gradient. It accumulates both squared gradients over all steps before
taking the square root of their ratio. Coordinates with zero denominator
are counted separately. The small-weight fraction and small-column count
use a strict threshold of 0.1. Pass a dictionary mapping 32 method names
to their reports into `population` once per task and condition. The percentage
is the median of the 32 fractions multiplied by 100.

The nine groups of saved measurements reproduce the dense-shift percentages
of 70.6, 37.2 and 47.3 for ADE20K, NYUv2 and SSv2 respectively. The tests
exercise the measurement on small CPU inputs. The helper does not rerun
the training jobs, select the first projection automatically or bootstrap
the association with score changes.
