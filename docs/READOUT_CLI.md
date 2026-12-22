# Train frozen-feature readouts

These instructions use v54 table numbers, which differ from the earlier submission.
From the repository root, use Python with NumPy and PyTorch. For NYUv2 also
install the [downstream dependencies](../downstream/requirements.txt).
Use a fresh output directory for each command.

```sh
python3 -m downstream.readout_cli ssv2 --cache clips --out results/ssv2
python3 -m downstream.readout_cli ade20k --cache segments --out results/ade20k
python3 -m downstream.readout_cli nyuv2 --cache depth --out results/nyuv2
python3 -m downstream.readout_cli imagenet --cache pooled --out results/imagenet
```

## Input contract

Each folder holds train_x.npy, train_y.npy, val_x.npy and val_y.npy.
Save arrays without pickle. Keep feature rows aligned with targets and verify
split membership before running. The command checks dimensions and counts
but cannot establish the identity of examples. Features must be finite FP32.
Use the last representation before any classifier-side normalization.

| Task | Train / evaluation | Features | Targets |
|---|---|---|---|
| SSv2 | 168,913 / 24,777 | N by C, pooled clips | N integer labels 0–173 |
| ADE20K | 20,210 / 2,000 | N by 14 by 14 by C | N by 224 by 224 integer classes 0–149, void 255 |
| NYUv2 | 795 / 654 | N by 14 by 14 by C | N by 1 by 224 by 224 FP32 meters, invalid 0 |
| ImageNet-1K | 1,281,167 / 50,000 | N by C, before L2 | N integer labels 0–999 |

For the three controlled tasks the command fits training statistics once,
copies the same head for raw and standardized features, and trains both
for 30 epochs. The default seed is zero. Use --seed 1 for a second fit.
Validation pools counts across the split before computing top-1, mIoU
or depth RMSE. For optimizer interventions the SSv2 subset instead has
33,784 clips. See [intervention training](INTERVENTION_CLI.md).

For the three ImageNet heads in Table 35 this is a **cached feature control**.
It uses the full batch of 256 examples in one process, 100 epochs and
per-step cosine decay. The command cannot replay the original random crops
or the eight-rank sampler. The AP comparison score is from a separate run.

The default device is CPU. Use --device cuda on one GPU. The output contains
metrics.json with the final validation scores, heads.pt with the learned state
and, for controlled tasks, statistics.pt with the mean and population variance.
For inference apply the training transform before passing inputs to the
appropriate controlled head. Save the input provenance separately.

## Local example

This checks a single epoch of the pipeline using small arrays and a batch
size of eight. Its outputs are labeled as smoke results.

```sh
python3 - <<'PY'
import numpy as np
from pathlib import Path

root = Path("example-bank")
root.mkdir()
rng = np.random.default_rng(12)
for split, n in [("train", 17), ("val", 6)]:
    np.save(root / (split + "_x.npy"), rng.normal(size=(n, 8)).astype("float32"))
    np.save(root / (split + "_y.npy"), np.arange(n) % 3)
PY
python3 -m downstream.readout_cli ssv2 --cache example-bank --out example-run --smoke
```

See the [v54 guide](ARXIV_54.md) and the [earlier submission](SUBMISSION_SCOPE.md).
