# Final LayerNorm controls

Tables 43–45 in the revised study use ADE20K, NYUv2 and the SSv2
intervention subset. For the [earlier submission](SUBMISSION_SCOPE.md)
the table numbering differs. See also the [training measurements](READOUT_DIAGNOSTICS.md).

## Patch features

Call [patch_inputs](../downstream/norm_controls.py) with a frozen encoder
in evaluation mode, its single final affine LayerNorm and a preprocessed
batch. The endpoint must return a 14-by-14 channel-first map for 224-pixel
inputs. The helper checks the last 196 patch tokens against the actual
output. Use `repeat_last=True` only for MSN's repeated final normalization.
The returned tensor contains channel-last tokens **before** normalization.

The following example shows the four within-model settings on synthetic
patches and a fifth setting using another layer's gain and offset.

```python
import torch
from downstream.norm_controls import control

patches = torch.randn(2, 14, 14, 8)
layer = torch.nn.LayerNorm(8)
donor = torch.nn.LayerNorm(8)
for mode in ("native", "noaffine", "nogamma", "nobeta"):
    print(mode, control(patches, layer, mode).shape)
print("swap", control(patches, layer, "swap", donor).shape)
```

For the donor controls supply the final layer of DINO or SwAV at 300 epochs.
The receiving layer determines epsilon in all cases. The original native
affine serves as a check. Removing a gain sets it to one and removing an
offset sets it to zero. For SSv2 the recorded pipeline pools the normalized
tokens spatially and averages four frames before applying the affine terms.
Call `video_control(patches, layer, mode, donor)` on batches with
shape (batch, 4, 14, 14, channels) to preserve this ordering.

## Recorded scores

Pass a CSV dictionary reader over the diagnostic export to
`norm_summary(rows, "ade20k")`, or select `nyuv2` or `ssv2`. Use a fresh
iterator for each task. The function selects epoch 300 and seed 0.
It pairs the 32 raw and standardized reference scores by method, then
excludes CMC and SplitBrain from both references. Each of the six controls
must cover exactly the remaining 30 methods. Donor labels affine23 and
affine17 denote DINO and SwAV respectively.

The five reported controls per task matched all 30 Spearman correlations
and 90 selected scores at printed precision when recomputed from the
recorded export. This comparison uses saved measurements. It does not
rerun feature extraction or train a new probe.
