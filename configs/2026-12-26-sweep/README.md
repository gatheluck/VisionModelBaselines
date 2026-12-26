# Replay held-out learning-rate selections for v54

See the [revision guide](../../docs/ARXIV_54.md) and
[earlier scope](../../docs/SUBMISSION_SCOPE.md).

- Transcribed the 47 held-out selections from the study trace. Checked
  all displayed values against the recorded raw values. The release
  removal list accounts for six missing runs. No rates were inferred
  for their missing grids.
- Matched 41 original digests through the anonymization map to the
  actual release files. Checked all grids and reran selection over
  301 trials, including 10 divergent trials. All 41 selected rates,
  validation scores and display values agree. This is a replay of
  recorded histories, without retraining.
- In Appendix H, rounding before inversion reproduces all three
  reported factors on the earlier data. Check the unstandardized and
  standardized ridge results separately. The MAE learning-rate
  discrepancy persists when comparing the best epoch.
- Run `python3 -m unittest tests.test_sweep_replay tests.test_heldout_selection tests.test_checkpoint_controls`.
  The previous module produced no command output, had no cross-task
  replay and lacked the rounding diagnostic. An incomplete grid initially
  passed. Tests now require full recorded grids and distinguish exact
  from printed matches. All 20 deliberate mutations were detected.
