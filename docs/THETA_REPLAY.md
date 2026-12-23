# Theta checkpoint features and Table 2

See the [package scope](SUBMISSION_SCOPE.md) for the earlier release.
The feature extractor needs CUDA, PyTorch, timm and the study's Theta
package exposing `WeightSpacePipeline`. Supply a local pretrained directory
and the bare state dictionary of a headless CTRL ViT-B/16. No weights are
downloaded. Use a fresh output filename for every vector.

```bash
python3 -m downstream.theta_replay extract theta-200M backbone.pt original.npy
python3 -m downstream.theta_replay extract theta-200M backbone.pt full.npy --arm full
python3 -m downstream.theta_replay report panel.npz
```

The extractor uses FP32, batch size one, no LAPE and no mixed precision.
It checks 164 windows covering 85,798,656 parameters and averages the
posterior means of 335,151 valid tokens on CPU. A partially filled token
counts once. Each output has 128 components.

For each Theta size (200M, 1B, 3B), stack the vectors into a NumPy archive
with seven named arrays of shape (24, 3, 128). Keep the same run order
and epochs 100, 200, 300 in every array. Use the following arm names.

| Array | Input to the encoder |
| --- | --- |
| original | Unmodified checkpoint |
| full | [49-matrix rescaling](WEIGHT_SPACE.md) with factor 0.646 |
| full_inv | Reciprocal factor |
| full_half | Factor 0.5 |
| full_2x | Factor 2 |
| shrink | Residual writes only, factor 0.646 |
| control | Every parameter multiplied by 0.646 |

The JSON arrays follow source epoch order. Read index 0 for forward
queries and index 2 for inverse queries. The projection is the median
displacement along each run's original 100-to-300 direction. The probe
predicts epochs using the other 23 original runs. Cosine search uses all
72 originals. The own-run target reverses epoch order. Counts for other
runs are grouped by their matched epoch.

For Appendix H.4, `full.distances` compares the epoch-100 rescaled copy
to the epoch-300 original and to the copy with all parameters scaled.
Each ratio uses the same run's original endpoint distance before taking
the median. For 200M, 1B and 3B, the target cosine ratios are 0.121,
0.011 and 0.013. The Euclidean ratios are 0.140, 0.077 and 0.109. The
control cosine ratios are 0.0008, 0.0000 and 0.0002 at printed precision.

The report reproduced Table 2 at printed precision from stored embeddings
for all three sizes. Independently, GPU workers re-encoded 72 headless
checkpoints per size in original, energy-equalized and canonical form.
All 648 vectors (82,944 FP32 values) matched the stored features exactly.
This starts with the archived headless checkpoints. It does not repeat
the initial conversion from training files or re-encode the Table 2
rescaling series. The worker and the extraction CLI are separate implementations.
The CLI tests use small fixtures and a simulated pretrained loader.
See the [checkpoint report](CHECKPOINT_REPORT.md) for Tables 46–49.
