# Replaying generator probes and weight-space experiments

Starting point: 7c9d318. The revision package supplied the adopted
generator evaluation, optimizer grids, checkpoint transformations and
saved feature panels. See [the revised experiments](../../docs/ARXIV_54.md)
and the [earlier package scope](../../docs/SUBMISSION_SCOPE.md).

## Checks that exposed the gaps

- Run `python3 -m unittest tests.test_intervention_tables` with the new
  tests on the starting tree. Two raw-reference correlations disagree
  with Table 44. Matching the raw and standardized references to each
  intervention's LayerNorm epsilon fixes both without rounding input
  scores. An independent rank calculation and the manuscript comparison
  agree for all 624 printed entries across Tables 43–45.
- The generator initially lacked task routing and fixed-grid detection.
  The first key translation also mapped the depth convolution as if it
  were the segmentation head. The depth test now loads the native names.
  See [task outputs and comparison limits](../../docs/RAEV2_GENERATOR.md).
- The extraction and report commands were missing. The distance tests
  additionally require the ratios in Appendix H.4. The three saved panels
  reproduce Table 2 and the three sets of distance ratios. See
  [inputs and extraction checks](../../docs/THETA_REPLAY.md).

## Local regression

```bash
python3 -m unittest tests.test_raev2_generator tests.test_raev2_probes \
  tests.test_raev2_detection tests.test_intervention_tables \
  tests.test_intervention_cli tests.test_weight_space \
  tests.test_theta_replay tests.test_checkpoint_report tests.test_arxiv54
```

Use the downstream environment. Include NumPy, PyTorch, torchvision,
timm and h5py to exercise the optional paths. Targeted changes to
geometry, weight names, loading checks, scaling, masking, regression,
distances and references were detected in 24 generator/Theta and six
intervention mutation trials. No study checkpoints or data are bundled.
We did not repeat full training, the full validation sets or the gradient
and optimizer trajectories.
