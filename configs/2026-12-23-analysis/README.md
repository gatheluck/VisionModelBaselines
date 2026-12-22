# Verify the revised probes, representation geometry and checkpoint analysis

See the [revision guide](../../docs/ARXIV_54.md) for inputs and commands.
The outputs distinguish recalculation of recorded trials from training.

## Evidence

- Figure 3 and Table 30 use 300 distinct trial summaries. Recomputing
  with earlier records exposed differences on SSv2 and ImageNet. Using
  the revised runs reproduced all 85 and 36 means and standard deviations.
  NYUv2 probes use summed squared error and valid pixel count per seed.
- The [RAEv2 comparison](../../docs/RAEV2_GENERATOR.md) used the same
  official weights for both extractors. All 12 comparisons matched.
  Actual video clips and trained heads were outside this check.
- [Figure 7](../../docs/AGREEMENT_PLANE.md) includes 28 reference choices
  and 424 predictions checked against the study records. The raw
  features were not extracted again.
- [Tables 46–49](../../docs/CHECKPOINT_REPORT.md) matched 146 observed
  entries. A separate simulation uses a new seed. We did not rerun
  the checkpoint encoder. [Table 50](../../docs/WEIGHT_SPACE.md)
  matched 30 means from 60 archived runs. The new fine-tuning path
  has only been exercised with small CPU fixtures.

## Checks

With the downstream dependencies installed, run

```sh
python3 -m unittest tests.test_probe_trials tests.test_arxiv54 tests.test_agreement_plane tests.test_checkpoint_report tests.test_weight_finetune tests.test_weight_diagnostics tests.test_weight_features tests.test_weight_space tests.test_weight_uncertainty tests.test_raev2_generator
```

The initial checks failed on absent trial summaries, missing agreement
observations, incomplete checkpoint reports and missing fine-tuning.
A duplicate seed could initially be rejected for the wrong reason.
The regression now checks that the duplicate itself is detected.
