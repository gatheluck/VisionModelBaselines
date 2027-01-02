# Checking the additional linear probes in Tables 24 and 38

Table numbers refer to v68 unless otherwise stated. For the earlier submission, see the [package scope](SUBMISSION_SCOPE.md).

From the repository root, use the standard library to recompute both tables.

```sh
python3 -m downstream.v68_heads
```

The command checks 537 learning-rate trials, 96 selected rates, 48 video
trials and 16 three-seed means. It also checks the CTRL and Unified
reference columns against the [CTRL scores](arxiv68/controlled.csv) and
[Unified scores](arxiv68/unified.csv).

## Table 24 — ImageNet-1K rate selection

[The grid](arxiv68/grid.csv) records the per-rate validation Top-1
percentages from the standardized CTRL sweep, and the reference, selected
accuracy and effective rate printed on pages 42–43. The study logs supply
one score per rate. They cannot independently identify the selected epoch.

For fresh results, pass a mapping from each effective learning rate to
its sequence of validation percentages to
`downstream.v68_heads.select(method, trials)`. For example:

```python
from downstream.v68_heads import select

trials = {0.0001: [1, 2], 0.001: [3, 4], 0.01: [22, 7], 0.1: [9, 10], 1: [5, 6]}
assert select("Rotation", trials) == (0.1, 10)
assert select("CMC", trials) == (0.01, 22)
```

This example uses artificial percentages. Rotation uses the final epoch.
The other methods maximize over epochs. Each checkpoint uses its method's
full grid, extended where needed. All recorded maxima are unique and
interior. The checker rejects ties and endpoint winners for review.
For DINO the stored rates already include the batch multiplier of four.
This additional comparison selects on validation scores. It is separate
from held-out tuning. The command does not retrain the 32 CTRL backbones
or fit ImageNet classifiers.

## Table 38 — Four SSv2 heads

[The video scores](arxiv68/heads.csv) use the final Top-1 of the four
heads at the preset rate 0.1, seeds 0–2. The LP and AP references come from
Tables 25 and 26. The L2 column in Table 38 uses cached views and can differ
from the LP reference. Each rounded seed value must be within 0.002 of an
integer when converted back to a correct count out of 24,777 clips.

Use PyTorch to run the heads on your own cached clip features:

```sh
python3 -m downstream.v68_heads --features clips.pt --device cuda
```

Supply a PyTorch tensor dictionary for one frozen model. Use `views` with
shape (8, 168913, width), one randomly sampled crop and temporal view per
clip per view index. Keep clips in identical order across views. Supply
`val` with shape (24777, width) and one view per clip, and `labels` and
`targets` as one-dimensional int64 training and validation labels (0–173).
Smaller inputs with at least 256 training clips are supported for testing.
Feature extraction, ordering and checkpoint identity are the caller's
responsibility. Features are converted to float32 before normalization.

The four independent zero-initialized classifiers share each batch. Their
inputs are L2-normalized, batch-normalized, L2 then batch-normalized, or
unchanged. The two BatchNorm modules keep separate running statistics,
use epsilon 1e-6 and have no affine parameters. Start each clip at a random
view (seed 777 plus the run seed), then advance cyclically. Shuffle with
the seed plus the zero-based epoch, dropping the last incomplete batch.
Use SGD for 50 epochs with batch 256, momentum 0.9 and weight decay 0.0001.
Warm up from 1e-6 for five epochs, then decay by cosine to zero. Round the
matrix product and bias separately in bfloat16. Evaluate the final epoch
with running statistics. The CLI prints four scores per seed. To retain
the classifiers, call `train(views, labels, val, targets, seed=0)` and save
the returned module's state dictionary.

The study's cached-feature experiment and training settings were checked
against its per-seed summaries. The public training loop was tested on
synthetic caches, including two optimizer updates against individual
classifiers. Original Table 38 classifier weights were unavailable. No
full-cache retraining or comparison to those weights is claimed.
