# Revision 54 controls and scaling

See the [revision guide](../../docs/ARXIV_54.md) and [package scope](../../docs/SUBMISSION_SCOPE.md).

## Inputs and cross-checks

- Compared the COCO eligibility rule to the detector analysis and all twelve
  losses for each of 105 models. The second through twelfth epochs must
  improve on the first by more than one percent. Reject ambiguous rounding.
  The resulting 103 scored models agree with the published table.
- Checked the scaling plot against Table 30 and the underlying probe records.
  The chart uses four sizes and five tasks with sample deviations.
- Checked parameter counts for active layers against per-model summaries.
  Recomputed rank features from 9,788 saved matrix spectra. A second
  implementation verified the eleven H.14 size comparisons. Details and
  limits are in the [agreement guide](../../docs/AGREEMENT_PLANE.md).
- Compared both transformations to the original experiment code on a small
  12-block ViT at three checkpoint indices. All 150 tensors agreed in each
  comparison. Verified the panel calculations independently with saved
  features for 24 runs at three epochs and three encoder sizes. Also checked
  36 public models and reverse scaling using recorded similarities.
  See [differences from the draft](../../docs/CHECKPOINT_CONTROLS.md).
  No new full-scale training or embedding generation was performed.

## Regression checks

Before implementation the targeted checks failed on missing functionality
and a single-family assignment that leaked a dual-family reference.
The chart test also caught labels inside the plotting area. Run from the
repository root with NumPy, PyTorch and timm installed.

```sh
python3 -m unittest tests.test_revision_controls tests.test_parameter_plane tests.test_checkpoint_controls tests.test_copy_comparisons
python3 -m downstream.parameter_plane
python3 -m downstream.scaling_plot > scaling.svg
cmp docs/arxiv54/scaling.svg scaling.svg
```

The final mutation runs detected 44 changes in the detector, plotting and
checkpoint calculations and eight in the size comparisons. A simultaneous
reversal of both the regression target and scoring direction cannot establish
the direction from correlation alone. The sign test reverses the scoring
direction independently. Missing and nonfinite inputs are checked separately.
