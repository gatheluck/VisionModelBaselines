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
- [Table 53](V68_THETA.md) needs the separate study embeddings and scores.
  Its CLI checks nine panels. This does not regenerate the embeddings.

### Rectangular ViT detection input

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
rectangular inputs, class gradients and the frozen output path. It does
not replace every provider or certify end-to-end detector training.

## Scope and remaining checks

The archived Table 54 MAE control now agrees with the
[trial counts](arxiv54/finetune_trials.csv): 2,858 and 2,961 correct
out of 10,000 at one quarter of the base learning rate give 29.095%.
The [v54 discrepancy](WEIGHT_SPACE.md#appendix-h15-controls) concerns the
previous manuscript.

No full retraining, new closed-model answers or checkpoint distribution
are included. The FLUX.2 video record counts seven repeated entries
(24,784 versus 24,777 in the revised procedure). The original Context
Encoder first 100 epochs have incomplete provenance. The original
power-law fitter in H.14 and the rounding order for the 240-fold distance
change remain unresolved. The v54 weight analyses are not substitutes
for the revised observations. See each linked guide for its required inputs.
