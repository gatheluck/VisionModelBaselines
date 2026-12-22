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

The tests exercise the call sequence with lightweight components.
We also compared the port with the study extractor on an H200 with
PyTorch 2.5.1 and CUDA 12.4. Both used the same frozen weights. All
12 comparisons matched element for element, including patch features
from three ImageNet validation images before initializing the port.
The video input repeated a single image for 16 frames. This checks
batching and feature extraction only. Real video, downstream heads
and full validation metrics remain unverified in this comparison.

For the files included in the earlier portable release, see the [package scope](SUBMISSION_SCOPE.md).
