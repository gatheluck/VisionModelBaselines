# Reproducing the v68 results

Table numbers refer to v68 unless otherwise stated. For the earlier submission, see the [package scope](SUBMISSION_SCOPE.md).

Use these commands from the repository root. The first three need only
Python 3.12. They read the supplied numerical observations without calling a
model service, fetching checkpoints or starting training.

```sh
python3 -m downstream.arxiv68
python3 -m downstream.v68_heads
python3 -m downstream.v68_frontier
```

Install NumPy for the following analyses:

```sh
python3 -m downstream.v68_controls
python3 -m downstream.v68_sensitivity
python3 -m downstream.v68_plane
```

The [v54 guide](ARXIV_54.md) and its inputs remain available to reproduce
earlier comparisons. Table numbers below refer to v68. A matching table
checks the specified observations and calculation. It does not establish
the accuracy of a newly trained model.

## Rankings and transfer

- **Figures 1 and 2.** [Tables 13–20](arxiv68/asis.csv) contain 103 ASIS
  configurations. Use [component names](arxiv68/labels.csv) to distinguish
  identically named families. Omit DINOv3 ViT-B/16 from the ranking. Rank
  depth errors in ascending order and the other four scores in descending
  order. Ties share the first position. Rank the five-task means and check
  [all 102 rows](arxiv68/rankings.csv) against Figure 1.
- **Figure 3 and Table 32.** The [68 estimates](arxiv68/unified.csv) retain
  four models from Tables 25–28. The command reuses the common
  [probe trials](arxiv54/probe_trials.csv) and
  [LoRA and DPT trials](arxiv54/adaptation_trials.csv), excluding RAEv2.
  It recomputes means and sample standard deviations from three seeds.
  The 165 probe trials include 45 additional runs for
  [DINOv3 scaling](arxiv54/scaling.csv). There are 84 adaptation trials.
  For depth, pool squared errors over valid pixels within each probe run.
  The extra models in the earlier study remain in the historical files.
  [Generate 36 training configurations and compare 28 adaptation cells](LORA_FULL_REPRODUCTION.md).
  Select v68 in both the generator and comparison plan.
- **Figure 5.** [Tables 29–30](arxiv68/extended.csv) compare four models
  on 40 settings each for LP and AP. For each setting and probe, divide
  percentages by 100, convert errors to 1/(1+error), then divide all four
  qualities by their maximum. Include tied wins. All eight retained
  SpaceNet 2 Vegas scores changed. The remaining 312 agree with v54.
- **Figure 6.** [Score the matched subsets](V68_FRONTIER.md), including
  separate calibration and evaluation sets for category presence. Native
  COCO in the other comparisons remains bounding-box detection.
- **Figure 7.** [Fit directions on held-out families](V68_PLANE.md).
  The fixed-reference analysis uses 96 models, 95 for video. Per-fold
  reference selection includes the patch reference for a total of 97.

[Score annotations](arxiv68/annotations.csv) retain standardized ASIS heads
and non-converged CTRL and extended classification heads. The latter keep
their final scores. The task column for Table 29 is the setting number.
Table 33 handles the non-converged video score separately.

## Controlled experiments

[Standardized](arxiv68/controlled.csv) and [raw](arxiv68/raw.csv)
measurements pair each of 32 methods at epochs 100, 200 and 300. Compare
them by method and epoch. Jigsaw Puzzles++, CMC and I-JEPA have revised
training records. Other changes in these tables concern COCO. Do not use
the historical model names alone to choose interchangeable checkpoints.
The source records also describe changes to ASIS normalization and detector
resolution. The tables report their results without rerunning those models.

- [ImageNet grid and SSv2 classifiers](V68_HEADS.md) cover Tables 24 and 38,
  including training the four video classifiers from cached features.
- [Rank sensitivity](V68_SENSITIVITY.md) covers Table 45 and Appendix F.
- For Tables 46–48, the controls command reads [2,484 individual
  observations](arxiv68/readouts.csv). It uses the standalone LayerNorm
  epsilon of 1e-5 for the raw and standardized rows of VAE, Colorization
  and Rotation. Comparisons with interventions use matched references at
  1e-6. Recompute both Spearman correlations on each row's eligible methods
  and compare six displayed scores against the [78 rows](arxiv68/interventions.csv).
  All 624 values match. From v54, 99 correlations changed.
- [Tables 49 and 53](V68_THETA.md) need the separate study embeddings and
  scores. The epoch probe and the nine-panel comparison reuse those inputs.
  The [distance comparisons](V68_THETA.md#table-49-and-appendix-h3) in
  Appendix H.3 round the ratios of medians to two significant figures,
  giving 13, 240 and 260.
- [Appendix H.14](V68_PLANE.md#appendix-h14) uses the Figure 7 command
  above for parameter counts, matrix ranks and image transformations.
- For Table 54 and the paired controls, run
  `python3 -m downstream.finetune_trials --revision v68`. It checks 30
  two-seed means and the seed-level contrasts in Appendix H.15. A mismatch
  gives exit status 1. The default remains v54.

### Rectangular ViT detection input

For [the three frozen scaling providers](SCALING_BASIC5_EVALUATION.md),
set `profile` to `capture_basic5_components`, `adaptation` to `frozen` and
`detector_profile` to `v68_controlled_detection` in the COCO JSON. Use
four positive integer anchor sizes and a matching local encoder export.
Run `python3 -m downstream.coco --config detector.json --out new-run`.
The detector records the selected profile in `results.json`. Other
providers cannot opt in. The earlier native profile remains available.

For compatible CTRL encoders with a single class token, a square learned
position grid and a stride-16 convolutional patch projection, use the
following explicit PyTorch and timm path. Supply the initialized encoder
and the normalized, padded batch. The original detector wrappers have
their own preprocessing rules.

```python
from downstream.frozen_vit import V68ControlledViT

backbone = V68ControlledViT(encoder)
feature_map = backbone.forward_detection_features(images)
```

Add the class position even when the patch count changes. Only patch
positions undergo bicubic interpolation, with aligned corners and
antialiasing both disabled. This option affects the detection method only.
The older public wrapper already kept the class position but used a
different interpolation filter. The comparison covers synthetic
rectangular inputs, class gradients and small detection runs through all
three task entry points. Full COCO training remains unverified.

## Scope and remaining checks

Table 54 covers six methods and five arms. MAE is a separate experiment
reported in the text of Appendix H.15. Its learning-rate control agrees with the
[trial counts](arxiv54/finetune_trials.csv): 2,858 and 2,961 correct
out of 10,000 at one quarter of the base learning rate give 29.095%.
Rounding half up yields the printed 29.10%. For Table 54, average
the two binary floating-point percentages before formatting each mean.
BYOL and MoCo v3 differ by exactly 1.755 points from integer counts.
Subtracting the two floating-point means gives 1.7549999999999955,
which displays as 1.75. This explains one way to obtain the printed
value without establishing the authors' rounding procedure.
The [v54 discrepancy](WEIGHT_SPACE.md#appendix-h15-controls) concerns the
previous manuscript.

No full retraining, new closed-model answers or checkpoint distribution
are included. The FLUX.2 video record counts seven repeated entries
(24,784 versus 24,777 in the revised procedure). The original Context
Encoder first 100 epochs have incomplete provenance. The original
power-law fitter in H.14 remains unresolved. The v54 weight analyses are not substitutes
for the revised observations. See each linked guide for its required inputs.
