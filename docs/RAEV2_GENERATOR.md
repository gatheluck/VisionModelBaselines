# RAEv2 generator features for Unified LP and AP

Use [RAEv2Generator](../downstream/raev2_generator.py) with initialized,
trusted [RAEv2](https://github.com/nanovisionx/RAEv2) modules. Load the
official K=7 DINOv3-L Stage 1 encoder with latent statistics and the
trained 28+2 block DiTwDDTHeadIG on the same device as the inputs.
The wrapper takes ownership of both modules, freezes them and switches
them to float32 and evaluation mode. It does not load checkpoints,
verify their identity, run the reconstruction decoder or select a head.

```python
from downstream.raev2_generator import RAEv2Generator

features = RAEv2Generator(stage1, dit)
image_lp = features.global_feat(images)
image_ap = features.patch_tokens(images)
dense = features.patch_grid(images)
video_lp = features.video_global(clips)
video_ap = features.video_frame_tokens(clips)
```

Images are float RGB tensors in BCHW order with ImageNet normalization.
For a detector, normalize the padded RGB batch before passing it in.
Clips have shape (batch, 16, 3, height, width). Stage 1 handles resizing
to 256. The input to the generator is 90% normalized latent plus 10%
Gaussian noise. The device generator resets to seed zero on each call.
Preserve the original batch order and grouping, including flattened
video frames. Chunking changes the noise assignment.

The readout uses null class 1000, time 0.1 and zero-based block 29,
then the learned final RMSNorm before modulation or prediction.
It returns 256 tokens of width 2048 or a 16 by 16 feature grid.
Image LP uses an L2-normalized spatial mean. Video LP averages over
space and time before one L2 normalization. Video AP keeps one
unnormalized spatial mean per frame, in order.

This is the generator path of Tables 23–24. DPT and LoRA continue
to use the tokenizer encoder. For NYUv2 the published LP/AP RMSE
uses squared errors pooled across valid pixels before the square
root, not the mean of per-image RMSE values.

## Apply a trained task head

Pass the initialized feature extractor above and a mapping of **trainable
parameters only**. Extract these from a trusted checkpoint beforehand.
Do not pass optimizer state, frozen weights, buffers or a resume bundle.

```python
import torch
from downstream.raev2_probes import build_probe, load_head

probe = build_probe(features, "ssv2", "AP")
load_head(probe, head_tensors)
probe = probe.to(clips.device).eval()
with torch.inference_mode():
    logits = probe(clips)
```

Use one extractor per probe. The methods are LP and AP. The task keys
are `imagenet1k`, `ssv2`, `ade20k`, `nyuv2` and `coco`. The loader accepts
the study parameter names or the module's own names. Missing, duplicate,
extra, nonfinite, wrong-shape or wrong-dtype parameters fail before loading.
For COCO, pass a list of RGB tensors in [0, 1] to the detector. It resizes
to a short side of 800 with a maximum long side of 1333. The backbone
produces a fixed grid. Anchor strides and region sampling use the padded
batch height and width independently. Compare boxes in original image
coordinates, including detection order, labels and scores.

## Verification limits

The first feature check used three validation images and a repeated frame.
A second H200 comparison used three real inputs per task, including three
distinct 16-frame clips, with LP and AP at seeds 0–2. The study and ported
components shared frozen modules and input loading. All 90 outputs matched
exactly, including 1,209 detections. This used a separate assembly script
and final resume files alongside the selected results. Training-time hashes
of those files were unavailable. The public builder and parameter loader
were separately compared on synthetic inputs for all ten task/method pairs.
These checks do not repeat training or compute full validation metrics.

For the files included in the earlier portable release, see the [package scope](SUBMISSION_SCOPE.md).
