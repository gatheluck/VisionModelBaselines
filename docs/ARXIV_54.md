# Reproducing the revised study (v54)

Table numbers here refer to v54 and can differ from those in the
[earlier submission](SUBMISSION_SCOPE.md).

Run these commands from the repository root. The first uses the Python standard
library. The second adds NumPy for leave-one-family-out prediction.

```sh
python3 -m downstream.arxiv54
python3 -m downstream.arxiv54 --geometry
```

The inputs below are study results at reported precision and aggregate inputs
for the prediction experiment. The commands recompute comparisons from these
inputs. They do not download models, train networks or infer missing scores.

## Training and analysis

- [Train from frozen features](READOUT_CLI.md) for SSv2, ADE20K, NYUv2
  or a cached ImageNet comparison. Use the [intervention CLI](INTERVENTION_CLI.md)
  for Adam, AdamW and SGD. These are separate from end-to-end training.
- [Feature statistics and gradient ratios](READOUT_DIAGNOSTICS.md) and
  [final LayerNorm controls](NORM_CONTROLS.md) cover the appendix measurements.
- [Extract checkpoint descriptors and canonicalize weights](WEIGHT_FEATURES.md)
  before comparing representations. Use [paired uncertainty](WEIGHT_UNCERTAINTY.md)
  to estimate the standard error of differences.
- [Recalculated Tables 43–45](arxiv54/interventions.csv) give six selected
  scores and two correlations per condition. All 624 match at printed precision.
  For Table 44 the raw and SGD correlations on NYUv2 at dense shifts
  30 and 10 are 0.92 and 0.98. Compare interventions against their own
  raw reference with matching LayerNorm epsilon (1e-6). The standalone
  readout rows use 1e-5 for VAE, Colorization and Rotation.
- [Theta extraction and rescaling](THETA_REPLAY.md) covers the Table 2
  queries and the original panel in Appendix H.

## Results and inputs

- **Figures 1 and 2.** The [ASIS table](arxiv54/asis.csv) includes LeNet-5.
  Removing it gives 113 plotted setups. The ranking also excludes DINOv3
  ViT-B/16. The program ranks the [112 inputs](arxiv54/ranking_scores.csv)
  separately per task and compares all five ranks, their mean and overall
  rank against the [reported table](arxiv54/rankings.csv). Ties share a
  position. Lower NYUv2 error is better. RAEv2 ranks first overall.
- **Figure 3, Tables 23–26.** The [85 reported cells](arxiv54/unified.csv)
  cover five models, five tasks and four methods. DPT applies only to
  segmentation and depth. COCO uses object detection. See the
  [RAEv2 feature extractor](RAEV2_GENERATOR.md) for the generator LP and AP
  paths. The LoRA and DPT paths retain the tokenizer encoder.
- **Figure 4 and Appendix G.** Pair [controlled scores](arxiv54/controlled.csv)
  with [raw readouts](arxiv54/raw.csv) by method and epoch. The
  [readout examples](STANDARDIZED_READOUT.md) cover the separate ImageNet
  comparison, channel statistics, rank correlations and intervention inputs.
  For Table 35, [train all three classifiers from images](PROBE_IMAGES.md)
  or [check the training histories](PROBE_IMAGES.md#verify-saved-training-histories).
- **Figure 5.** The [40 settings](arxiv54/extended.csv) have two probes
  and five models each. For each probe and setting, divide percentages by
  100 or convert errors to 1/(1+error), then divide by the best quality.
  Count all tied winners. DINOv3-7B leads on 29 LP settings.
- **Figure 6, Table 29.** The [matched subset](arxiv54/frontier.csv)
  uses 500 examples per task. COCO here measures image-level prompt
  responses separately from native detection. DINOv3-7B LP gets 77 of
  500 SSv2 examples correct (15.40%).
- **Figure 7.** The [prediction inputs](arxiv54/plane.csv) contain 105
  models from seven families. Only COCO drops CaiT and HighwayNet.
  Compare the held-out Spearman correlations with image agreement alone
  and with both image and patch agreement. On ADE20K these round to
  0.15 and 0.73. The command reports fitted angles before display rotation.
  The [12 detector losses per model](arxiv54/plane_coco_losses.csv)
  determine inclusion for COCO. The best loss in epochs 2–12 must be
  strictly below 99% of epoch 1. Two of 105 models miss this cutoff.
  Run `python3 -m downstream.agreement_plane` for [Figure 7 and Appendix
  D.2](AGREEMENT_PLANE.md), using [additional observations](arxiv54/plane_dense.csv),
  [candidate patch agreements](arxiv54/plane_candidates.csv) and
  [position-centered agreements](arxiv54/plane_centered.csv).
- **Table 30 and Figure 3 probes.** The default command checks all 36
  [scaling results](arxiv54/scaling.csv) and 50 LP/AP cells from the
  [195 probe trials](arxiv54/probe_trials.csv). Five DINOv3-7B LP results
  occur in both comparisons. To recreate [Figure 17](arxiv54/scaling.svg), run
  `python3 -m downstream.scaling_plot > scaling.svg`. It plots the
  five primary metrics from the checked rows. Error bars show sample
  standard deviations. This does not fit a scaling law or rerun training.
- **Weight-space analysis.** See [parameter transformations and
  measurements](WEIGHT_SPACE.md) for the inputs required to analyze
  existing embeddings and probe outputs. See [checkpoint reports](CHECKPOINT_REPORT.md)
  for Tables 46–49 and [five-epoch fine-tuning](WEIGHT_SPACE.md)
  for Table 50.

## Replay held-out selection across tasks

The [47 recorded decisions](arxiv54/heldout.csv) give the selected rate,
raw validation score and printed value. For the 41 available conditions
the last column lists the attempted rates in ascending order. Run the
following on one or more saved result files, one per condition.

```sh
python3 -m downstream.heldout_selection run1/result.json run2/result.json
```

The JSON output separates an exact rate and score match (`matches`) from
a match at printed precision (`display_matches`). It lists every condition
omitted from the invocation under `unverified`. Exit status 0 covers only
the supplied records. A discrepancy returns 1. Invalid histories, repeated
conditions and missing or unverified grids return 2.

| Selection rule | Conditions | Held-out criterion |
| --- | ---: | --- |
| count | 19 | Most correct predictions on cached 3D and 4D features |
| percentage | 1 | Highest raw ImageNet Top-1 for V-JEPA, allowing the upper endpoint 10 |
| maximum | 18 | Highest Top-1 or segmentation mIoU |
| minimum | 9 | Lowest NYUv2 RMSE in metres |

Use the final epoch and break ties toward the smaller learning rate.
The two dense tasks use 40 epochs. ADE20K holds out 1,010 training images
and NYUv2 holds out 80. Keep divergent trials in the grid and exclude them
from selection. The final validation score never selects a rate.

Across the 41 available records, all 301 trials were accounted for,
including ten divergent attempts. All 41 selected rates, raw scores and
displayed values matched. Six v54 records were removed in a later
release. Both classification tasks for MonST3R and D²USt3R and the
NYUv2 and SSv2 runs for Cosmos 3 Super retain their reported scores
with blank grids. They have not been independently replayed.

### Check a repeat with an extended grid

Use `compare_passes(previous, current)` from
[heldout_selection](../downstream/heldout_selection.py) on two decoded
JSON records. The second must contain the first sweep's comparison
record. Verify that the same model, checkpoint and training split were
used, then compare the signed held-out and validation differences at
every repeated rate. The tolerance is 0.000001. The records alone cannot
establish file identity. Check the original digests separately.

The 11 pairs share 88 rates. All 176 differences agree with the saved
comparisons. Ten pairs match exactly. The largest absolute difference,
about 7.78 × 10⁻⁹, occurs for LTX on NYUv2. Where supplied, the replay also
checks evaluation ID uniqueness, protocol and metric consistency,
neighboring rates and the unrounded classification winner. Divergence
requires integer epoch and update counters.

### Check the 3D and 4D classification sweeps

For one saved ASIS classification result with cached features, run

```sh
python3 -c 'import json, sys; from downstream.heldout_selection import audit_selection; print(audit_selection(json.load(sys.stdin)))' < result.json
```

The [selection code](../downstream/heldout_selection.py) checks the
`heldout_lr_v1` record, split sizes, learning rates, training histories and
final validation score. For ImageNet-1K use 10,000 held-out training
images and 100 epochs. For SSv2 use 8,450 held-out examples and 50 epochs.
Convert the last held-out percentage to a correct count (within 0.01 of an
integer). Prefer the lower rate on ties. Only then read validation Top-1.

Start with 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05 and 0.1. Extend to
0.5 and 1 if the upper endpoint wins, then to 5 and 10 if 1 wins.
The recorded ImageNet run for π³ stopped at 1. Do not apply this grid
to the generative or world-model sweeps.

Of 19 v54 conditions, the 15 available records cover 151 trials. The
selected rates and validation scores match the study records. The later
release removed both tasks for MonST3R and D²USt3R. These four conditions
remain unverified for v54. Checking trial summaries cannot establish
feature identity or replace retraining.

## Recompute the probe tables

Each model, task and probe has seeds 0, 1 and 2. The trial table uses the
revised SSv2 runs for V-JEPA 2.1-g and the repeated ImageNet seed 1 for
DINOv3-L and H. For example, the earlier three SSv2 attentive trials
average 70.72%, while the revised trials give 70.92%. These inputs
reproduce the printed values. The choice between identical rounded
aggregates cannot be inferred from the manuscript alone.

The primary scores are ImageNet and SSv2 top-1, COCO box AP and ADE20K
mIoU, all on a 0–100 scale. For NYUv2, divide summed squared error by
valid pixel count **within each seed**, then take the square root.
The secondary column for scaling holds top-5 accuracy, pixel accuracy
or absolute relative error as applicable. Compare the arithmetic mean
and sample standard deviation with the paper after rounding to three
decimal places for depth and two otherwise. A repeated seed or a
difference raises an error. For the other 35 cells the same command compares
the [105 LoRA and DPT trials](arxiv54/adaptation_trials.csv) with
the reported estimates. Use box AP for detection and unaligned RMSE
in meters for depth. The DINOv3-7B LoRA results use the shortened
50-epoch ImageNet and 24-epoch SSv2 schedules. Together the two
files cover all 85 Figure 3 cells. Table 30 adds 45 trials to the
255 used in Figure 3.

## Table 30 frozen backbones and depth scores

For DINOv3-B, L and H+ (H in the table), use the following backbone object
in a frozen Basic Five component configuration. Supply a local Transformers
checkpoint directory. No download is performed.

```json
{"kind":"dinov3_scale","arch":"released","encoder":"/path/to/local/model","img_size":224,"patch_size":16}
```

Width, depth and head count must be 768/12/12, 1024/24/16 or 1280/32/20.
The last variant requires a gated MLP. All three use four register tokens.
Keep the existing 7B provider for the largest model. Use profile
`capture_basic5_components`, adaptation `frozen` and the native COCO detector.
Explicit dense execution uses the revised COCO gradient clipping rule.
The integration covers component readouts. It does not establish equivalence
to the original distributed training or confirm checkpoint identity by shape.

For NYUv2, run `python3 -m downstream.nyuv2 --config config.json --out run`
with that component profile. In `results.json`, use `revision_depth.pooled`
for the revised RMSE. The existing `final.rmse` averages batch metrics.
The additional summary counts images, valid images and pixels, sums squared
errors in double precision and reports the mean of per-image RMSE values.
An empty mask contributes only to image count. Check 654 valid test images
and 32,815,104 pixels at 224 × 224 for comparison with the 39 probe trials.

## Weight and model-size controls

See [Appendix H checkpoint comparisons](CHECKPOINT_CONTROLS.md) for input
arrays, transformations and discrepancies. For H.14 use the
[104 model summaries](arxiv54/plane_ranks.csv) and the
[family holdouts](AGREEMENT_PLANE.md#model-size-in-appendix-h14).

Run `python3 -m downstream.feature_invariance` to compare the
[transformed image coordinates](arxiv54/plane_invariant.csv) with the fixed
patch coordinate. See [tie handling](AGREEMENT_PLANE.md#feature-transformations-in-appendix-h14).

## Scope

The [earlier reproduction guide](PAPER_REPRODUCTION_GUIDE.md) remains
available for previous runs. Its task counts, table numbers and archived
training commands refer to that release. The new feature and readout
modules take initialized networks or features as inputs. Existing training
commands do not automatically select the revised experiments. Checkpoint
inference, extraction of neighborhood agreements and full training require
separate inputs. Matching a table does not establish a fresh training run.

## SSv2 attentive probing

Sample 16 segments per clip, choosing a random frame per segment in
training and its center at evaluation. Use 224-pixel inputs. Given patch
features in batch, time, patch, channel order, pass the context to one
[query reader](../downstream/attention.py) without position embeddings.

```python
from downstream.arxiv54 import video_context
from downstream.attention import QueryReader

context = video_context("SigLIP 2-G", patch_features)
reader = QueryReader(context.size(-1)).to(context)
features = reader(context)
```

Use the [v54 SSv2 configuration](SSV2_EXECUTION.md#revised-attentive-probes)
for the four direct providers and the generator path for RAEv2.
The reader takes 16 spatial means for DINOv3-7B, SigLIP 2-G and RAEv2.
The generator's video_frame_tokens already returns these means. V-JEPA
2.1-g and VGGT-Ω keep all spatiotemporal tokens, allowing temporal
compression in the encoder. The [older SSv2 runs](SSV2_EXECUTION.md)
used a separate self-attention step for two models. Do not select that
reader for the revised comparison.

For the files included in the earlier portable release, see the [package scope](SUBMISSION_SCOPE.md).

## Appendix figures and checks

For H.9 and H.10, see [directed retrieval](WEIGHT_SPACE.md#directed-retrieval-h9-and-h10)
for the two parameterizations, update counts and saved ranks. See also
[the 366 controls](arxiv54/retrieval.csv),
[how to replay them](WEIGHT_SPACE.md#retrieval-controls) and
[power-law sensitivity](AGREEMENT_PLANE.md#power-law-sensitivity-in-h14).
See [public weight statistics and transfer](CHECKPOINT_CONTROLS.md#public-weight-statistics)
for the [36 public checkpoints](arxiv54/public_models.csv),
[copy generation](CHECKPOINT_CONTROLS.md#offline-public-checkpoint-controls) and
the [30 transfer trials](arxiv54/transfer.csv).
For H.13, [composition ratios and alignment](WEIGHT_FEATURES.md#composition-and-alignment)
are separate comparisons with 59 and 45 coordinates. For H.14 the
[tie diagnostics](AGREEMENT_PLANE.md#feature-transformations-in-appendix-h14)
distinguish exact ranks and floating-point sensitivity.

```sh
python3 -m downstream.appendix_plots 14 > ranks.svg
python3 -m downstream.appendix_plots 15 > correlations.svg
python3 -m downstream.appendix_plots 16 > trajectories.svg
python3 -m downstream.readout_sensitivity
python3 -m downstream.scale_controls panel.npz
python3 -m downstream.finetune_trials
```

Figures 14–16 use the scores linked above. These SVGs reproduce the
comparisons with a simplified layout. Colors in Figures 14 and 15 use the
source table (12–19). Figure 14 retains tied ranks. Figure 15 excludes
AlayaWorld v1.1, keeping 111 configurations, and uses native scores
including depth error. Figure 16 joins 100, 200 and 300 epochs within
each of 32 methods. The vertical axis places better scores higher.

Appendix F uses the [Table 42 ranks](arxiv54/readout_ranks.csv) for
ADE20K, NYUv2 and the SSv2 subset. Rounded depth scores introduce ties.
For all SSv2 clips use the raw and controlled 300-epoch scores. Enumerating
all 35,960 exclusions per comparison reproduces the single better NYUv2
alternative (0.987411 versus 0.986316).

Appendix H.11 uses the [Table 48 archive](CHECKPOINT_REPORT.md) with
72 checkpoint rows and 24 final probe profiles. The command reports
nearest matches from epoch 300 to 100, gain and rank association, partial
correlations and fold-specific scaling. For the random check it samples 20
of 121 coordinates without replacement 200 times with NumPy seed 20261221.
Supply the archive separately. To recompute the three H.11 p-values,
add an integer vector named `method_ids` using the
[study identifiers](arxiv54/study_order.csv) aligned to your 24 methods.
Run `python3 -m downstream.scale_controls panel.npz --study`.
Only this verification sorts entire runs by study ID. Each comparison
starts a fresh NumPy generator at seed 1 and permutes predictor labels
10,000 times. The numbers of draws at or above the observed correlations
are 3,410 (balance), 2 (function) and 0 (query/key). Add one to the
count and denominator to obtain 0.341066, 0.000300 and 0.000100.
Do not change the row order for H.13.

[Final validation counts](arxiv54/finetune_trials.csv) support Table 50
and the [H.15 controls and learning-rate discrepancy](WEIGHT_SPACE.md#appendix-h15-controls).
