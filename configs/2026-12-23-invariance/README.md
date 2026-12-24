# Feature transformations, depth and scaling in revision 54

See [revision 54](../../docs/ARXIV_54.md) and [package scope](../../docs/SUBMISSION_SCOPE.md).

## Evidence

- H.14 uses the saved transformation study. Checked all 106 rows against the model list and original image agreement before retaining the 105 non-reference rows. A second implementation reproduced 80 correlations within 3.4e−16. The four maximum changes are within the stated bounds when predictions with identical mathematical values receive the same rank. Retain the floating-point estimate for the local two-coordinate comparison. Synthetic feature transforms, neighborhood overlaps and votes were compared with the original program. The 10,000-image extraction was not repeated.
- H.3 and H.13 use the saved checkpoint panels. Checked both precisions and an independent distance implementation. See [endpoint and pair counts](../../docs/CHECKPOINT_CONTROLS.md). The source of the manuscript rounding remains uncertain.
- The revised NYUv2 scorer sums squared residuals after converting both operands to double precision. Compared the public evaluator to the study accumulator on two dtypes and three batch sizes. All six outputs matched. Confirmed test pixel counts in all 39 depth probe records. The CLI smoke uses a synthetic labeled file and split.
- The DINOv3 scaling recipe identifies ViT-B/16, ViT-L/16 and ViT-H+/16 by architecture. The smaller model tests exercise actual local configuration parsing and substitute a small transformer for large weights. Tests compare pooled features, frame averages and patch maps. The COCO execution setting reflects the later clipped runs. Full release inference, distributed training and identity of user-supplied weights remain outside the checks.

## Repeat the focused tests

Use the downstream environment at the repository root.

```sh
python3 -m unittest tests.test_feature_invariance tests.test_revision_depth tests.test_revision_scaling tests.test_checkpoint_controls tests.test_weight_features tests.test_basic5_depth_temporal
python3 -m downstream.feature_invariance
```

Before implementation the checks found no transformed-plane analysis, no pooled depth summary, no provider for the smaller checkpoints and no pair counts or endpoint alternatives. The first local fit also failed the exact tie comparison. After the changes the related suite ran 108 tests with one CUDA skip. Separate integration tests ran 43 cases without skips. The final mutation check detected 30 changes, including a vote tie breaker and subtraction at reduced precision.

The full commit check initially detected a stale NYUv2 continuation mutation target. Updating both sides of the target to the new evaluation signature preserved the fault. The correct resume test passed and moving the save before evaluation failed it.
