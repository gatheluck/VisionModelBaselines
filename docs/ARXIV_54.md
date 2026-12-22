# Reproducing the revised study (v54)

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
  scores and two correlations per condition. Of 624 entries, 622 match at
  printed precision. In Table 44 the NYUv2 raw-reference correlation for a
  dense shift of 30 is 0.91 (manuscript 0.92). For the SGD dense shift of
  10 it is 0.97 (manuscript 0.98). The experiment export and generated
  source table agree with the recalculation. The reason for the two
  manuscript differences is unresolved.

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
- **Table 30.** The [scaling results](arxiv54/scaling.csv) are reference
  measurements. The command does not refit a scaling law.
- **Weight-space analysis.** See [parameter transformations and
  measurements](WEIGHT_SPACE.md) for the inputs required to analyze
  existing embeddings and probe outputs. See [checkpoint comparisons](WEIGHT_DIAGNOSTICS.md) for Tables 47–49.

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

The reader takes 16 spatial means for DINOv3-7B, SigLIP 2-G and RAEv2.
The generator's video_frame_tokens already returns these means. V-JEPA
2.1-g and VGGT-Ω keep all spatiotemporal tokens, allowing temporal
compression in the encoder. The [older SSv2 runs](SSV2_EXECUTION.md)
used a separate self-attention step for two models. Do not select that
reader for the revised comparison.

For the files included in the earlier portable release, see the [package scope](SUBMISSION_SCOPE.md).
