# Reproduce the v68 transfer comparisons

See the [v68 guide](../../docs/ARXIV_68.md) and [earlier guide](../../docs/ARXIV_54.md).
The v68 tables and December 31 experiment records supersede the earlier
population for the current README. No third-party training source, model
parameters, individual examples or model responses are included here.

## Checks

- Before the change, the README and data tests failed on the population,
  rankings, results and highlights. The quick start produced 45 configurations
  instead of 36. Both revisions remain available.
- A synthetic rectangular detector input differed at all six positions.
  Preserve the class position and use the recorded bicubic filter in the
  explicit controlled path. Check both the gradient and the output.
- Recompute 624 intervention values from 2,484 observations, including 99
  changed correlations. Confirm 192 ranks, all four exclusion searches,
  96 rate selections, 16 video means and the fixed and nested Figure 7 fits.
- Verify 20 matched-subset totals and 54 Table 53 values. The full study
  embeddings and labeled data are external. NYUv2 reference answers were
  checked at aggregate precision only. No full retraining was performed.

Run with downstream dependencies from the repository root:

```sh
python3 -m unittest tests.test_arxiv68 tests.test_arxiv54 tests.test_probe_trials tests.test_intervention_tables tests.test_public_readme tests.test_readme_results tests.test_figure3_lora_configs tests.test_v68_controls tests.test_v68_heads tests.test_v68_frontier tests.test_v68_plane tests.test_v68_sensitivity tests.test_v68_theta tests.test_downstream_coco
```

All 87 tests passed without skips. The final mutation runs caught 20
changes to the overview and controls, 23 to probe selection and video training,
14 to reference scoring, 14 to the plane, 12 to rank sensitivity and 15
to the checkpoint analysis. Additional tests cover invalid numeric values,
incorrect success counts, missing references and tied ranks.
