# Recheck classification and public model controls

See the [revision guide](../../docs/ARXIV_54.md) and
[earlier scope](../../docs/SUBMISSION_SCOPE.md).

- The held-out selection follows the recorded classification sweeps and
  the final study validator. Trace each original digest through the
  anonymization map to the distributed bytes. The final selection check
  matched 15 of 15 available records (151 rates), including the upper
  endpoint exception. Four v54 records were removed in a later release.
- The three public comparison panels agree on 36 entries including
  weights, configs and key order. Verify order digests against archived
  module lists. On a two-block CPU fixture, compare all 38 tensors against
  the recorded implementation at each permutation strength and after
  replacing singular vectors (13 matrices). All were identical. Compare
  hidden outputs with the corrected reference epsilon for rescaling.
  Full checkpoint inference, retraining and new GPU runs are outside these checks.
- Directly rounding 844/1104 and 791/1104 yields 0.764 and 0.716.
  Rounding through four digits with half-up rounding at the second
  step gives 0.765 and 0.717. Keep the published values separate.
- Run `python3 -m unittest tests.test_public_copies tests.test_heldout_selection`
  with PyTorch. Before implementation the public controls were absent and
  malformed selection records were not rejected. The new tests pass.
  Deliberately changing the transformations and input checks triggered
  all 20 copy mutations and 24 selection mutations.
