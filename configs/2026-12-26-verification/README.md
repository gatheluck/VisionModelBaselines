# Verify repeated trials, ImageNet summaries and converted weights

See the [v54 guide](../../docs/ARXIV_54.md) and
[earlier scope](../../docs/SUBMISSION_SCOPE.md).

- The held-out record checker accepted contradictory metadata, including
  repeated evaluation IDs, inconsistent metrics and fractional divergence
  epochs. New tests exposed 11 missed cases before the fix. All 41 available
  selections still agree. The 11 first-pass comparisons cover 88 shared
  rates and 176 differences. A changed split is now rejected.
- Checked 15 ImageNet summaries against 500 epoch files and the study
  digest over the original files. Two models required multiple checkpoint
  digests. The first implementation rejected these valid summaries.
  All five models now pass. Selection uses the final epoch.
- The offline comparison tests load a small legacy ViT through Transformers.
  The separate archival check matched the original manifest digests and
  checked 270 permutation and 117 scale errors against their tolerances.
  No full-model extraction or training was performed.
- Run `python3 -m unittest tests.test_sweep_replay tests.test_probe_history tests.test_public_inference`
  with the downstream dependencies. All 26 deliberate mutations were detected
  after adding checks for the difference sign, converted tensor values and
  output error.
