# Figure 6 and Table 31 in v68

Table numbers refer to v68 unless otherwise stated. For the earlier submission, see the [package scope](SUBMISSION_SCOPE.md).

Run from the repository root with Python 3. No network, checkpoints or
model API are required. The default command recomputes all 20 percentages
from archived integer counts. Compare with [the printed table](arxiv68/frontier.csv).

```sh
python3 -m downstream.v68_frontier
python3 -m unittest tests.test_v68_frontier
```

Every method uses the same 500 examples per task. GPT-6.3 Astra and
GPT-5.6 Sol answered one sample at a time. DINOv3-7B uses the trained
seed-0 LP and AP heads. These comparisons are separate from native
object detection, semantic segmentation and depth evaluation. The
[earlier batch protocol](FRONTIER_EVALUATION.md) uses different prompts
and response formats. Do not combine the two releases.

## Score saved predictions

```sh
python3 -m downstream.v68_frontier score ade20k answers.jsonl targets.json
python3 -m downstream.v68_frontier score coco detector.json samples.json
```

Supply your own ordered JSON array of 500 ground-truth answers. For COCO
and ADE20K the scorer also accepts study sample records with a unique
`id` and either `categories` or `points`. Each point is an array of
normalized x, y and integer class. A prediction file is JSON Lines with
one object per sample, for example `{"index":0,"answer":[1,17]}` on COCO.
Indices cover 0 through 499 exactly once. A leading metadata line with
`"samples":500` is optional. An archived JSON object with `task`,
`samples` and ordered `answers` is also accepted. The scorer ignores
precomputed scores. Preserve sample order across files. An index check
alone cannot verify image identity.

| Task | Answer and score |
| --- | --- |
| `imagenet` | One integer from 0 to 999. Top-1 accuracy. |
| `ssv2` | One integer from 0 to 173 per 16-frame clip. Top-1 accuracy. |
| `coco` | A set of category IDs in a JSON list. Pool twice the number of true positives over the total number of predicted and reference categories across images. |
| `ade20k` | 32 classes from 1 to 150 per image. Skip target 0. Score the 14,654 labeled points out of 16,000. |
| `nyuv2` | 20 pairs per upright image. Code 0 means A is closer, 1 means B is closer, 2 means tied and 3 is an abstention scored incorrect. |

For NYUv2 the helper `depth_answer(a, b)` returns a tie when the absolute
difference is below 0.03 metres or its ratio to the greater depth is below
0.02. The scorer expects discrete answers and targets.

## Select the COCO cutoff independently for each detector

```sh
python3 -m downstream.v68_frontier calibrate instances_val2017.json samples.json best.jsonl
```

Use 5,000 validation images with all instance annotations. Supply the 500
matched IDs as a JSON list or use the COCO sample records above. Each
prediction line, for example `{"image":139,"best":[[1,0.51],[17,0.9]]}`,
contains the maximum box score per predicted category. Study logs stored
these scores to six decimal places. A score equal to the threshold counts.
Maximize category-presence Micro F1 on the other 4,500 images over
0.05 through 0.95 by 0.01. Choose the smallest threshold on ties before
rounding. Evaluate the matched subset only after selection.

| Readout | Cutoff | Other 4,500 | Matched 500 |
| --- | ---: | ---: | ---: |
| LP | 0.54 | 88.11 | 87.61 |
| AP | 0.62 | 88.91 | 88.86 |

## Verification scope

The implementation follows the December 31 study records for Figure 6,
Table 31 and Appendix E.5, including the scoring, question and cutoff
routines. Independent calculations on the saved ImageNet, COCO, ADE20K and SSv2 answers
recovered all 16 scores. Repeating the threshold search on the stored
validation scores yielded the two cutoffs above. Thresholding the stored
scores reproduced all 1,000 matched detector answers. NYUv2
was checked from summary counts. The public tests use synthetic
inputs and compare the rounded table to the saved counts. Sample data,
individual answers and model inference are outside this package.
