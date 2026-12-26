# Train the three ImageNet probes from images (v54 Table 35)

Table numbers here refer to v54 and can differ from those in the
[earlier submission](SUBMISSION_SCOPE.md).

Use this Python interface when the training crop must change each epoch.
The [cached feature command](READOUT_CLI.md) is a separate control.
The attentive probe score comes from a different experiment.

## Inputs and outputs

Install [the downstream dependencies](../downstream/requirements.txt).
Use a local ImageNet-1K folder with `train/<class>/` and `val/<class>/`
in the same class order. Check the split contents independently. The loader
checks class names and counts, not the identity of each image.

Call `downstream.probe_images.train_probes(root, encoder, width, workers)`
in each of eight CUDA processes after selecting the local GPU and initializing
the PyTorch process group. Supply a frozen module on that GPU or a zero-argument
factory that builds one after rank seeding. Return one FP32 vector of length
`width` per image **before** L2 normalization. For example, wrap the RAEv2
generator's `global_feat(images, normalize=False)` in a module. Check the weights
and pooling separately. Set `workers` according to the protocol below.

The function returns the trained `ImageNetReadouts` module in evaluation mode
and one dictionary per epoch, indexed by `l2`, `bn` and `l2bn`. Each entry
contains `n`, `top1` and `top5` (percent). Save the module state and scores
on rank zero. The function seeds Python, NumPy and PyTorch in the calling
process. It does not load checkpoints, record provenance or resume training.

## Protocol

The image and sampling settings follow the five training engines and the
shared Table 35 probe loop in the December 22 research release.

- Use seed 0 for the distributed sampler and 17 times the rank for the process.
  Shuffle per epoch. Drop incomplete local batches. Each rank reads 32 images
  per update, with two workers for `dino` and `rae` or eight for `siglip`,
  `vjepa` and `vggt`. The 1,281,167 training images yield 5,004 updates per epoch.
- Draw a bilinear random resized crop at 224 pixels (area 0.08 to 1,
  aspect ratio 3/4 to 4/3) and flip horizontally with probability 0.5.
  For validation resize the short side to 256 and center crop to 224.
  Both splits use ImageNet mean and standard deviation.
- Train three zero-initialized linear classifiers for 100 epochs with the
  same frozen features. Use BF16 autocast, FP32 cross entropy, batch
  statistics across all 256 images and gradient averaging across ranks.
  SGD starts at 0.1 with momentum 0.9, no weight decay and per-update cosine decay.
- Evaluate 50,000 images after every epoch. Assign complete four-image batches
  to ranks in turn to preserve position-dependent noise. In the final epoch,
  every rank evaluates every image. Combine counts without inflating the sample size.

## CPU example

Run from the repository root. This checks one small epoch with four training
images per batch and a toy encoder. It does not measure a paper score.

```sh
python3 - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image
from torch import nn
from downstream.probe_images import train_probes

with TemporaryDirectory() as folder:
    for split in ("train", "val"):
        for i in range(8):
            path = Path(folder) / split / str(i % 2)
            path.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (256, 256), (30 * i, 30, 80)).save(path / f"{i}.png")
    encoder = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
    probes, history = train_probes(folder, encoder, 3, 8, smoke=True)
    assert history[0]["bn"]["n"] == 8
PY
```

See [the v54 guide](ARXIV_54.md) and [the earlier submission](SUBMISSION_SCOPE.md).

## Verify saved training histories

For each model, pass the three original training summaries and the
independent ImageNet LP Top-1 scores for seeds 0, 1 and 2, in that order,
from [the probe trials](arxiv54/probe_trials.csv). For example, given
the DINOv3-7B summaries in the current directory:

```python
import json
from pathlib import Path
from downstream.probe_history import audit

records = {key: json.loads(Path(key + ".json").read_text())
           for key in ("l2", "bn", "l2bn")}
print(audit(records, [86.546, 86.56, 86.56]))
```

The [history check](../downstream/probe_history.py) expects the original
summary format including optimizer, checkpoint digests, run attempts,
learning rates and the comparison with the three original seeds. The
compact history returned by `train_probes` alone lacks this information.
Run `python3 -m unittest tests.test_probe_history` for a synthetic example.

Use final validation Top-1, rounded half up to two decimals. In 14 of
the 15 histories the first best epoch preceded the last. The L2 score
must be within the observed three-seed range of seed zero and within
0.02 percentage points of the displayed three-seed mean.

| Model | L2 | Batch normalization | L2 then batch normalization |
| --- | ---: | ---: | ---: |
| DINOv3-7B | 86.55 | 85.00 | 85.04 |
| SigLIP 2-G | 84.62 | 86.23 | 86.22 |
| RAEv2 | 81.42 | 84.16 | 84.03 |
| V-JEPA 2.1-g | 57.58 | 75.81 | 75.84 |
| VGGT-Ω | 10.78 | 79.79 | 79.91 |

All 1,500 epoch entries matched the 500 individual epoch files for the
five models. These are checks on recorded runs. Full training from images
has not been repeated.
