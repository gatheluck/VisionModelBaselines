<h1 align="center">Revisiting Vision Model Baselines in the Deep Learning Era</h1>

<p align="center">
  <a href="https://hirokatsukataoka.net/">Hirokatsu Kataoka</a> ·
  <a href="https://kohsukeide.github.io/">Kohsuke Ide</a> ·
  <a href="https://github.com/gatheluck">Yoshihiro Fukuhara</a> ·
  <a href="https://shumpei-takezaki.github.io/">Shumpei Takezaki</a> ·
  <a href="https://researchmap.jp/nakamasa_inoue">Nakamasa Inoue</a> ·
  <a href="https://yukimasano.github.io/">Yuki M Asano</a> ·
  <a href="https://www.cs.ox.ac.uk/people/christian.rupprecht/">Christian Rupprecht</a>
</p>

<p align="center">
  <strong>Paper</strong> (arXiv forthcoming) ·
  <a href="https://gatheluck.github.io/VisionModelBaselines/">Project Page</a> ·
  <a href="https://gatheluck.github.io/VisionModelBaselines/leaderboard.html#leaderboard">Interactive rankings</a> ·
  <a href="#citation">Citation</a> ·
  <a href="https://github.com/gatheluck/VisionModelBaselines/actions/workflows/tests.yml?query=branch%3Amain">Tests on main</a>
</p>

<p align="center">
  <a href="#highlights">Highlights</a> ·
  <a href="#model-rankings">Model rankings</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#results">Results</a> ·
  <a href="#repository-guide">Repository guide</a>
</p>

[**Explore the v68 experiments**](docs/ARXIV_68.md) · [All 40 extended settings](docs/arxiv68/extended.csv) · [Unified results](docs/arxiv68/unified.csv)

Across 40 evaluation settings, DINOv3-7B ranks first on **29 with LP** and **31 with AP**. Each setting compares the same four models using frozen features, with a task head (LP) or an attentive reader or spatial adapter (AP).

<details>
<summary>Earlier release: extended transfer chart</summary>

<p align="center">
  <a href="docs/figures/extended-transfer.png"><img src="docs/figures/extended-transfer.png" alt="Earlier release: extended transfer results for DINOv3-7B, VGGT-Ω, RAEv2, V-JEPA 2.1-G and SigLIP 2-G on 40 evaluation settings. Each panel shows linear or task-head probing and attentive probing."></a>
</p>

[Open the full-resolution figure](docs/figures/extended-transfer.png). This image predates the revised results. See the [current scores](docs/arxiv68/extended.csv) for comparisons.

</details>

<a name="key-results"></a>

## Highlights

- **Rankings vary by task.** DINOv3-7B ranks first on ADE20K segmentation and fifth on SSv2 video recognition in the historical comparison.
- **Probing methods can give different rankings.** Switching from LP to AP reverses 2 of 6 model pairs on SSv2 and none on COCO. [Readout comparison](docs/arxiv68/unified.csv).
- **Patch similarity improves predictions on two tasks.** Adding patch-level agreement to image-level agreement raises Spearman rank correlation on held-out model families from 0.12 to 0.68 on ADE20K and from −0.39 to 0.66 on NYUv2. These estimates use fixed reference models. [Prediction analysis](docs/ARXIV_68.md).

## Model rankings

31 of 102 model configurations are shown below, through overall rank 30. Overall rank comes from averaging the five task ranks. Rank 1 is best. Each entry uses its own family’s evaluation protocol.

SSv2 is Something-Something v2. On narrow screens, scroll within the table to see all five tasks.

| Overall | Model | ImageNet-1K | COCO | ADE20K | NYUv2 | SSv2 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | DINOv3-7B | 1 | 5 | 1 | 17 | 5 |
| 2 | DINOv2 | 7 | 9 | 4 | 5 | 14 |
| 3 | SigLIP 2-G | 2 | 1 | 3 | 64 | 7 |
| 4 | Franca | 11 | 25 | 5 | 11 | 29 |
| 5 | V-JEPA 2.1 | 45 | 3 | 14 | 19 | 1 |
| 6 | ConvNeXt-L | 4 | 17 | 20 | 33 | 25 |
| 7 | CaiT | 9 | 22 | 9 | 21 | 45 |
| 8 | ConvNeXt V2 | 12 | 31 | 16 | 27 | 35 |
| 9 | CLIP | 17 | 7 | 6 | 86 | 9 |
| 10 | InternVideo2 | 31 | 2 | 2 | 24 | 73 |
| 11 | MambaVision | 10 | 41 | 18 | 45 | 22 |
| 12 | AIM | 22 | 12 | 11 | 12 | 85 |
| 12 | VMamba | 15 | 11 | 33 | 51 | 32 |
| 14 | VGGT-Ω | 52 | 6 | 51 | 3 | 31 |
| 15 | Swin-B | 8 | 37 | 19 | 49 | 36 |
| 16 | I-JEPA | 38 | 44 | 12 | 16 | 41 |
| 16 | ViT-L/16 | 35 | 13 | 39 | 37 | 27 |
| 18 | SwinV2-B | 6 | 49 | 22 | 40 | 37 |
| 19 | ConvNeXt | 19 | 54 | 30 | 32 | 20 |
| 20 | MAE | 51 | 16 | 8 | 10 | 71 |
| 21 | DUSt3R | 75 | 40 | 10 | 14 | 24 |
| 22 | Focal Transformer | 23 | 29 | 31 | 47 | 43 |
| 23 | π³ | 65 | 28 | 63 | 1 | 18 |
| 24 | ResNet-50 | 26 | 19 | 60 | 52 | 19 |
| 25 | ResNet-152 | 37 | 8 | 42 | 60 | 30 |
| 26 | SWAG | 34 | 21 | 37 | 37 | 50 |
| 26 | ViT-B/16 | 28 | 33 | 48 | 31 | 39 |
| 28 | MAGE | 33 | 23 | 7 | 57 | 63 |
| 29 | Swin V2 | 18 | 51 | 32 | 48 | 38 |
| 30 | MASt3R | 78 | 32 | 23 | 8 | 47 |
| 30 | ThinkingViT | 20 | 45 | 24 | 50 | 49 |

[All 102 configurations and their exact ranks](docs/BASIC_FIVE_RANKS.md) · [Interactive rankings](https://gatheluck.github.io/VisionModelBaselines/leaderboard.html#leaderboard) (the project site may show an earlier release)

## Comparison settings

- **Original settings (ASIS).** Evaluate released or reproduced models using protocols specific to each family.
- **Controlled pre-training (CTRL).** Train 32 self-supervised methods under shared pre-training conditions and compare standardized readouts.
- **Unified evaluation.** Compare selected models on the same downstream tasks, data splits and metrics, using model-specific features.

[Study settings and terminology](docs/PAPER_TERMINOLOGY.md)

<a name="quick-verification"></a>

## Quick start

From the repository root, run this command with Python 3.12 to generate sample LoRA training files. It uses the Python standard library and requires a new output directory.

```sh
python3 -m downstream.figure3_lora_configs --revision v68 --paths configs/figure3-lora-v68.example.json --out figure3-configs
```

The command writes **36 JSON files** in `figure3-configs/` for three tasks, four encoders and three random seeds. Open one to inspect the dataset path, encoder and seed. For training, supply real paths and follow the [LoRA run instructions](docs/LORA_FULL_REPRODUCTION.md). To exercise the evaluators on local fixtures, follow the [environment setup and smoke tests](OPERATING_GUIDE.md#quick-verification).

## Results

For each model, compare linear probing (LP) and LoRA on the same five tasks. LP trains a task head on a frozen backbone. LoRA trains rank-16 attention adapters and the task head while keeping the original backbone weights fixed.

Each cell shows mean ± standard deviation over three runs. ↑ Higher is better. ↓ Lower is better. ImageNet-1K and SSv2 report top-1 accuracy (%), COCO reports bounding-box mean average precision (0–100), ADE20K reports mean intersection over union (%), and NYUv2 reports root mean squared depth error (m). On narrow screens, scroll within the table to see all five tasks.

| Model | Method | ImageNet-1K ↑ | COCO ↑ | ADE20K ↑ | NYUv2 ↓ | SSv2 ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| DINOv3-7B | LP | 86.56<br><sub>±0.01</sub> | 41.33<br><sub>±0.02</sub> | 47.18<br><sub>±0.05</sub> | 0.657<br><sub>±0.002</sub> | 11.75<br><sub>±0.01</sub> |
| DINOv3-7B | LoRA | 87.90<sup>†</sup><br><sub>±0.03</sub> | 52.63<br><sub>±0.04</sub> | 51.67<br><sub>±0.16</sub> | 0.396<br><sub>±0.002</sub> | 56.12<sup>†</sup><br><sub>±0.11</sub> |
| VGGT-Ω | LP | 10.77<br><sub>±0.01</sub> | 23.34<br><sub>±0.02</sub> | 37.39<br><sub>±0.37</sub> | 0.583<br><sub>±0.017</sub> | 5.40<br><sub>±0.02</sub> |
| VGGT-Ω | LoRA | 85.49<br><sub>±0.05</sub> | 42.61<br><sub>±0.16</sub> | 44.46<br><sub>±0.24</sub> | 0.418<br><sub>±0.003</sub> | 68.12<br><sub>±0.10</sub> |
| V-JEPA 2.1-g | LP | 57.60<br><sub>±0.02</sub> | 36.35<br><sub>±0.05</sub> | 37.68<br><sub>±0.16</sub> | 0.620<br><sub>±0.004</sub> | 20.71<br><sub>±0.00</sub> |
| V-JEPA 2.1-g | LoRA | 83.88<br><sub>±0.03</sub> | 46.82<br><sub>±0.04</sub> | 44.99<br><sub>±0.13</sub> | 0.461<br><sub>±0.003</sub> | 75.72<br><sub>±0.20</sub> |
| SigLIP 2-G | LP | 84.63<br><sub>±0.01</sub> | 37.23<br><sub>±0.07</sub> | 37.26<br><sub>±0.06</sub> | 0.874<br><sub>±0.008</sub> | 9.54<br><sub>±0.02</sub> |
| SigLIP 2-G | LoRA | 87.31<br><sub>±0.10</sub> | 49.70<br><sub>±0.09</sub> | 49.08<br><sub>±0.23</sub> | 0.479<br><sub>±0.005</sub> | 48.92<br><sub>±0.29</sub> |

† DINOv3-7B LoRA used 50 epochs on ImageNet-1K and 24 on SSv2. Other models used 100 and 50 epochs, respectively.

<details>
<summary>Sources and run notes</summary>

The 40 scores come from Figure 3 and Appendix Tables 25 and 28. COCO LP uses a detection head. NYUv2 uses no median alignment. [All four tracks](docs/arxiv68/unified.csv).

For the previous experiments with RAEv2, see the [v54 guide](docs/ARXIV_54.md). See the [v68 guide](docs/ARXIV_68.md) for the scope of the implementation. The [earlier reproduction guide](docs/PAPER_REPRODUCTION_GUIDE.md#figure-3--unified-readout-and-adaptation) and [run audit](docs/BASIC5_V1_AUDIT.md) describe the earlier release.

</details>

<a name="methods"></a>

<a name="reproduction-scope"></a>

## Repository guide

| I want to… | Start here |
| --- | --- |
| Check that the tools run | [Quick start](#quick-start) and [local smoke tests](OPERATING_GUIDE.md#quick-verification) |
| Find a model implementation | [Method index](OPERATING_GUIDE.md#methods) |
| Train a model | [Prepare training settings](OPERATING_GUIDE.md#reproducibility-the-resolved-config) and [run training](OPERATING_GUIDE.md#training-a-method) |
| Run a downstream evaluation | [Task guide](docs/DOWNSTREAM.md) and [output checks](OPERATING_GUIDE.md#checking-an-adapters-output-against-the-contract) |
| Reproduce a reported result | [v68 guide](docs/ARXIV_68.md), [earlier reproduction guide](docs/PAPER_REPRODUCTION_GUIDE.md), [package scope](docs/SUBMISSION_SCOPE.md) and [study terminology](docs/PAPER_TERMINOLOGY.md) |
| Run an extended evaluation | [Image classification](docs/EXTENDED_CLASSIFICATION.md), [semantic segmentation](docs/EXTENDED_SEGMENTATION.md) or [video](docs/EXTENDED_VIDEO.md) |

<a name="find-a-figure-or-table"></a>

<details>
<summary>Earlier release: figure and table index</summary>

These links and counts refer to the earlier release. For revised tables and new analyses, see the [v68 guide](docs/ARXIV_68.md).

| Figure | Question and companion tables | Instructions | Code or protocol |
| --- | --- | --- | --- |
| Figure 1 | How do 109 models rank across five tasks? | [Five-task ranks](docs/PAPER_REPRODUCTION_GUIDE.md#figure-1--five-task-ranks) | [Original self-supervised evaluation protocols](docs/initial_protocols/INITIAL_STEP1_v1.md) |
| Figure 2 | How do scores vary across 113 checkpoint and evaluation setups? Tables 10, 12–18 | [ASIS scores and procedures](docs/PAPER_REPRODUCTION_GUIDE.md#figure-2--historical-transfer) | [Native detection](downstream/native_detection.py) |
| Figure 3 | How do frozen-model probes and LoRA compare? Tables 22–26 | [Unified readout and adaptation](docs/PAPER_REPRODUCTION_GUIDE.md#figure-3--unified-readout-and-adaptation) | [LoRA training settings](downstream/figure3_lora_configs.py) |
| Figure 4 | How do scores differ between the original settings (ASIS) and controlled pre-training (CTRL)? Tables 19–21 | [Controlled pre-training](docs/PAPER_REPRODUCTION_GUIDE.md#figure-4--controlled-pre-training) | [Paired comparison](downstream/controlled_comparison.py) |
| Figure 5 | How do models perform across 40 downstream evaluation settings? Tables 27–28 | [Extended transfer](docs/PAPER_REPRODUCTION_GUIDE.md#figure-5--extended-transfer) | [Transfer comparison](downstream/transfer_comparison.py) |
| Figure 6 | How do frontier systems perform on the same test examples? Table 29 | [Frontier matched subsets](docs/PAPER_REPRODUCTION_GUIDE.md#figure-6--frontier-matched-subsets) | [Prediction scorer](downstream/frontier.py) |
| Figure 7 | How well does similarity between model features predict task rankings? Tables 31–32 | [Representation geometry](docs/PAPER_REPRODUCTION_GUIDE.md#figure-7--representation-geometry) | [Nested analysis](downstream/representation_nested.py) |

Figure 2 counts each combination of model checkpoint, the features used and the evaluation protocol as one setup. Its plotted set includes DINOv3 ViT-B/16, MAGE, JiT and Wan2.2, which are outside Figure 1’s ranking. Wan2.2 has no reported ADE20K score.

For Table 30 (model scaling) and the supplement's separately numbered figures, use the [supplement reading order](docs/PAPER_REPRODUCTION_GUIDE.md#supplement-reading-order).

</details>

<a name="evaluation-protocols"></a>

<details>
<summary>Evaluation protocols</summary>

The original protocol files and execution notes below document earlier experiments. In the earlier release’s Table 26, 18 of 25 full fine-tuning entries have three runs, VGGT-Omega on SSv2 has one run, and six entries are blank. See [COCO metrics and completed FT repeats](docs/BASIC5_V1_AUDIT.md#coco-evaluation-and-completed-repeats). In v68, Table 28 covers LoRA.

| Method | Protocol | Training and evaluation details |
| --- | --- | --- |
| Linear probing (LP) | [Markdown](docs/current_protocols/BASIC5_LINEAR_v1.md) · [JSON](docs/current_protocols/BASIC5_LINEAR_v1.json) | Frozen encoder with a trained task-specific head, including Faster R-CNN for COCO object detection. See the [optimization and evaluation audit](docs/BASIC5_V1_AUDIT.md#what-was-compared). |
| Attentive probing (AP) | [Markdown](docs/current_protocols/BASIC5_ATTENTIVE_v1.md) · [JSON](docs/current_protocols/BASIC5_ATTENTIVE_v1.json) | For SSv2 in Figure 3, see the [attention module and input features used for each model](docs/SSV2_EXECUTION.md#figure-3-attentive-probes). |
| Full fine-tuning (FT) | [Markdown](docs/current_protocols/BASIC5_FINETUNE_v1.md) · [JSON](docs/current_protocols/BASIC5_FINETUNE_v1.json) | End-to-end training. The [execution audit](docs/BASIC5_V1_AUDIT.md#what-was-compared) documents differences between the protocol and the runs, including ImageNet label smoothing. |
| LoRA | [Markdown](docs/current_protocols/BASIC5_LORA_v2.md) · [JSON](docs/current_protocols/BASIC5_LORA_v2.json) | [Task-specific schedules](docs/CVPR_ADAPTATION.md#revised-image-and-semantic-task-cli) and [DINOv3 shorter runs](docs/CVPR_ADAPTATION.md#author-supplied-november-v2-run-descriptions). |
| DPT dense probing | [Markdown](docs/current_protocols/BASIC5_DPT_v2.md) · [JSON](docs/current_protocols/BASIC5_DPT_v2.json) | [Decoder using features from four layers](docs/CVPR_ADAPTATION.md#training-facing-checks-and-four-tap-dense-probe) for ADE20K and NYUv2. On NYUv2 the paper measures depth error without aligning predictions to reference depths. |

For the earlier 40-setting evaluation, see the [datasets and metrics used in Figure 5](docs/CVPR_EXTENDED_COVERAGE.md). The list gives the segmentation metrics used for SpaceNet 2 and SUN RGB-D.

</details>

<a name="files-cited-in-appendix-e"></a>

<details>
<summary>Appendix protocol files</summary>

This earlier release index includes full fine-tuning files for historical reference. See the [v68 guide](docs/ARXIV_68.md) for the revised scope and protocol differences.

| Appendix section | Companion files |
| --- | --- |
| E.2 · Initial comparisons | [INITIAL_STEP1_v1.md](docs/initial_protocols/INITIAL_STEP1_v1.md) · [INITIAL_STEP2_v1.md](docs/initial_protocols/INITIAL_STEP2_v1.md) |
| E.3 · Initial comparisons by family | [INITIAL_STEP3_3DFM_v1.md](docs/initial_protocols/INITIAL_STEP3_3DFM_v1.md) · [INITIAL_STEP3_4DFM_v1.md](docs/initial_protocols/INITIAL_STEP3_4DFM_v1.md) · [INITIAL_STEP3_VISION_GENERATIVE_v1.md](docs/initial_protocols/INITIAL_STEP3_VISION_GENERATIVE_v1.md) · [INITIAL_STEP3_VIDEO_SSL_v1.md](docs/initial_protocols/INITIAL_STEP3_VIDEO_SSL_v1.md) · [INITIAL_STEP3_VIDEO_WORLD_MODELS_v1.md](docs/initial_protocols/INITIAL_STEP3_VIDEO_WORLD_MODELS_v1.md) · [INITIAL_STEP3_VLM_v1.md](docs/initial_protocols/INITIAL_STEP3_VLM_v1.md) |
| E.4 · Basic Five baseline filenames | [BASIC5_LINEAR.md](docs/submission_protocols/BASIC5_LINEAR.md) · [BASIC5_ATTENTIVE.md](docs/submission_protocols/BASIC5_ATTENTIVE.md) · [BASIC5_FINETUNE.md](docs/submission_protocols/BASIC5_FINETUNE.md) |
| E.4 · LoRA and DPT | [BASIC5_LORA_v2.md](docs/current_protocols/BASIC5_LORA_v2.md) · [BASIC5_LORA_v2.json](docs/current_protocols/BASIC5_LORA_v2.json) · [BASIC5_DPT_v2.md](docs/current_protocols/BASIC5_DPT_v2.md) · [BASIC5_DPT_v2.json](docs/current_protocols/BASIC5_DPT_v2.json) |
| E.5 · Extended LP | [EXTEND_LINEAR.md](docs/submission_protocols/EXTEND_LINEAR.md) · [EXTEND_LINEAR_v1.json](docs/submission_protocols/EXTEND_LINEAR_v1.json) |
| E.5 · Extended AP | [EXTEND_ATTENTIVE.md](docs/submission_protocols/EXTEND_ATTENTIVE.md) · [EXTEND_ATTENTIVE_v1.json](docs/submission_protocols/EXTEND_ATTENTIVE_v1.json) |
| E.5 · Extended FT | [EXTEND_FINETUNE.md](docs/submission_protocols/EXTEND_FINETUNE.md) · [EXTEND_FINETUNE_v1.json](docs/submission_protocols/EXTEND_FINETUNE_v1.json) |
| E.6 · Frontier-system prompts | [BASIC5_FRONTIER_SYSTEM_PROMPTS.md](docs/submission_protocols/BASIC5_FRONTIER_SYSTEM_PROMPTS.md) |

</details>

## License

- **Repository contributions.** The authors provide their contributions under the [MIT License](LICENSE).
- **Upstream implementations and checkpoints.** Each upstream implementation and checkpoint carries its own license and redistribution terms. See the [third-party license inventory](docs/THIRD_PARTY_LICENSES.md) for the specific artifacts and notices.
- **Datasets.** Obtain datasets from their original distributors and follow the terms for each dataset.

## Citation

Hirokatsu Kataoka, Kohsuke Ide, Yoshihiro Fukuhara, Shumpei Takezaki, Nakamasa Inoue, Yuki M Asano and Christian Rupprecht. *Revisiting Vision Model Baselines in the Deep Learning Era*. Manuscript, 2026. [BibTeX](https://gatheluck.github.io/VisionModelBaselines/#citation)

```bibtex
@unpublished{kataoka2026revisiting,
  title  = {Revisiting Vision Model Baselines in the Deep Learning Era},
  author = {Hirokatsu Kataoka and Kohsuke Ide and Yoshihiro Fukuhara and
            Shumpei Takezaki and Nakamasa Inoue and Yuki M Asano and
            Christian Rupprecht},
  year   = {2026},
  note   = {Manuscript}
}
```
