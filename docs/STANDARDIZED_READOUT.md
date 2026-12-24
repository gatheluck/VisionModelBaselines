# Frozen feature comparisons

Table numbers here refer to v54. They differ from the earlier submission
linked in the [reproduction guide](PAPER_REPRODUCTION_GUIDE.md).

The revised study uses two distinct experiments. The ImageNet comparison in
Table 35 trains three classifiers on one frozen representation. The controlled
readouts in Appendix G instead use statistics fitted once on the training split.
These helpers consume features directly and leave existing training entry points unchanged.

## Three ImageNet heads

For the full training loop, see [Table 35 from images](PROBE_IMAGES.md).

Use the model's pooled **unnormalized** FP32 features with the frozen backbone in
evaluation mode. Pass the initialized LP classifier to create three independent
copies with identical parameters. The outputs are L2, BatchNorm alone, and L2
followed by BatchNorm. Both BatchNorm layers use no affine parameters, epsilon
0.000001 and momentum 0.1. Each learns its own running statistics.

Run this small CPU example from the repository root with PyTorch installed.

```python
import torch
from downstream.standardized_readout import ImageNetReadouts

torch.manual_seed(0)
probe = ImageNetReadouts(torch.nn.Linear(8, 1000))
optimizer, schedule = probe.optimization(steps_per_epoch=1)
features = torch.randn(32, 8)
labels = torch.arange(32)
optimizer.zero_grad(set_to_none=True)
outputs = probe(features)
probe.loss(outputs, labels).backward()
optimizer.step()
schedule.step()
probe.eval()
print({k: tuple(v.shape) for k, v in probe(features[:1]).items()})
```

For the comparison use seed 0, 100 epochs, SGD with momentum 0.9, no weight
decay, initial rate 0.1 and cosine decay to zero after the final step. Use the
actual number of steps per epoch. The reported global batch is 256, with 32
examples per rank on eight ranks and no accumulation. When distributed
training is initialized the module gathers equal-sized features for common
BatchNorm statistics and returns local logits. Wrap the probe in
DistributedDataParallel for gradient synchronization, invoke the wrapper for
the forward pass and call the underlying module's loss on the outputs. Drop
incomplete training batches. At evaluation, the module uses running statistics
and performs no collective. The AP column is a separate reference experiment.

## Controlled readouts and channel diagnostics

Use rows of pooled SSv2 features or channel-last dense grids. Statistics count
each training token once, including the final partial batch. The variance is
the population second moment minus the squared mean, clamped at zero. Counts
use inclusive thresholds before adding 0.000001 to the variance. Never fit on
validation features.

```python
import torch
from downstream.standardized_readout import ControlledPair, fit_channels

train = torch.randn(16, 32)
stats = fit_channels(train.split(8))
print(stats.low_variance())
head = torch.nn.Linear(32, 174)
torch.nn.init.normal_(head.weight, std=0.01)
torch.nn.init.zeros_(head.bias)
pair = ControlledPair(head, stats)
for batch in train.split(8):
    print(pair.step(batch, torch.arange(8), torch.nn.functional.cross_entropy))
pair.heads.eval()
with torch.no_grad():
    validation = torch.randn(4, 32)
    for mode, model in pair.heads.items():
        print(mode, model(stats.apply(validation, mode)).shape)
```

For the reported comparison use 30 epochs, identical example order for both
arms, AdamW at 0.001 with weight decay 0.01 and final weights. Use batch 8
for SSv2 and 16 for ADE20K and NYUv2. Dense callers supply task heads accepting
channel-last input and the corresponding loss. The main SSv2 comparison uses
168,913 training clips. The intervention subset uses 33,784 clips.
Additional transformations available via `stats.apply` are `center`, `scale`,
`rms` and `householder`. The last maps the training mean onto the first
coordinate while preserving pairwise inner products.

## Verification scope

The December 22 release supplied the three-head probe, SSv2 standardizer,
variance counts and dense training-statistics implementation. With synthetic CPU
inputs, both training steps, gradients, updated parameters and evaluation logits
matched the three-head reference exactly at a fixed learning rate. The cosine
schedule is tested separately. Dense normalization and video moments also matched.
The rank-slicing test simulates a collective. No full training, multi-GPU comparison
or new estimate of the published accuracies is implied by these checks.

## Recomputing correlations from scores

Run the following from the repository root. Methods are matched by name at
each pre-training epoch. The comparison assigns average ranks to ties, ranks
lower RMSE first, and recomputes ranks after removing SimCLR v1, SimCLR v2,
Barlow Twins and SwAV for the sensitivity analysis.

```python
import csv
from downstream.standardized_readout import rank_comparison

with open("docs/arxiv54/raw.csv") as a, open("docs/arxiv54/controlled.csv") as b:
    result = rank_comparison(csv.DictReader(a), csv.DictReader(b))
for task, report in result[300].items():
    print(task, round(report["rho"], 2), report["ranks"]["SwAV"])
```

Tables 39–41 paired with Tables 20–22 reproduce the 300-epoch correlations
of 0.75 on ADE20K, 0.81 on NYUv2 and 0.72 on full SSv2. Printed scores can
tie after rounding. For example, the NYUv2 sensitivity estimate from the CSV
is 0.98480 versus 0.986 in the text. Table 42 uses unrounded values.
COCO has no corresponding raw column.

For an original diagnostic CSV, use
`intervention_report(csv.DictReader(stream), "ssv2")`. It selects epoch 300,
seed 0, the raw and standardized v3 recipes and both geom shifts at k = 10.
Against both single-precision diagnostic exports, the AdamW rows of Table 36
matched at printed precision for all three tasks and all five summary columns.
The reference correlations in Tables 43–45 were 0.75, 0.81 and 0.71.
For SSv2 this last value comes from the intervention subset. The two full-split
CSVs cannot recover that result. The diagnostic exports are separate inputs.
This calculation does not reproduce the LayerNorm or gradient measurements in
Tables 37–38 or the other optimizer and intervention rows.

For the files included in the earlier portable release, see the [package scope](SUBMISSION_SCOPE.md).

## Rebuilding the intervention tables

The [training CLI](READOUT_CLI.md) fits the paired heads. See also
[gradient diagnostics](READOUT_DIAGNOSTICS.md) and [interventions](INTERVENTION_CLI.md).
To rebuild [Tables 43–45](arxiv54/interventions.csv) from per-method
exports, run

```sh
python3 -m downstream.intervention_tables diagnostics.csv optimizers.json
```

The CSV has set, method, epoch, task, recipe, seed and value fields. Only
epoch 300 and seed 0 are used. The JSON contains tasks, then ade, nyu
and ssv2, then grid10, then a methods list of method and values records.
Appendix G specifies two LayerNorm epsilon settings for VAE, Colorization
and Rotation. Use the following inputs for those methods.

- In `diagnostics.csv`, the raw and standardized Readout rows use 1e-5.
  The remaining diagnostic scores, including the final LayerNorm controls,
  use 1e-6.
- In `optimizers.json`, use 1e-6 for both the optimizer interventions and
  their paired AdamW raw and standardized references. Each method's
  `values` map must include both references alongside the optimizer scores.
  The keys are `A_truth` and `A_truth_std` for ADE20K, `N_truth` and
  `N_truth_std` for NYUv2 and `S_truth` and `S_truth_std` for SSv2.

Check epsilon in the feature extraction records. The aggregator cannot
infer it from scores. Only the first two rows of each table use the CSV
references. Every other row uses the paired JSON references, including
the intervention scores supplied in the CSV. Missing methods are errors.
Only the final LayerNorm controls exclude CMC and SplitBrain. Rank
unrounded scores again on each eligible set.

For example, on NYUv2 the raw-reference Spearman correlations for a dense
shift of 30 and an SGD dense shift of 10 are 0.916056 and 0.976906.
They print as 0.92 and 0.98 in Table 44. Mixing in the standalone
references swaps Rotation with SeLa and VAE with Context Encoder in the
raw ranking, giving 0.91 and 0.97 instead.

To compare all 35,960 four-method exclusions, call
`downstream.intervention_tables.removal(raw, standard)` with two dictionaries
keyed by all 32 method names. The full-clip and subset SSv2 comparisons
require separate dictionaries. Using the unrounded 300-epoch exports gives
0.96223 for ADE20K, 0.98632 for NYUv2, 0.91735 for all SSv2 clips and
0.89984 for the SSv2 subset after removing the four named outliers.
