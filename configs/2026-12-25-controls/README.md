# Retrieval controls and power-law diagnostics

See the [revised guide](../../docs/ARXIV_54.md) and
[scope of the earlier submission](../../docs/SUBMISSION_SCOPE.md).

We checked the December 22 release's control schedule and the 19 saved
retrieval records against their manifest. The CSV extracts only the six
main comparisons and their controls. All 366 transformations on a
two-block fixture matched the original implementation at absolute and
relative tolerance 1e-12. The source checkpoints were not re-encoded.

For H.13, an independent rank and QR calculation on the 24-method panel
recovered the first 1,651 exceedances in 10,000 permutations. Continuing
the same generator to one million permutations gave 170,725 exceedances.
Eight of the 100 consecutive groups of 10,000 produced a corrected p-value
rounding to 0.16. This does not identify the original seed or estimator.

For H.14, the archived singular values were checked against their recorded
hashes. Three explicit estimators reproduce the independently calculated
sensitivity results for 104 models. None recovers all three study values.
No original estimates were overwritten.

Run from the repository root with downstream dependencies installed:

```sh
python3 -m downstream.retrieval_panel
python3 -m unittest tests.test_retrieval_controls tests.test_parameter_plane tests.test_directed tests.test_weight_features tests.test_agreement_plane tests.test_no_hard_coded_methods
```

All 37 tests passed. Two initial mutations went undetected because the
entire input was invalid. Tests now include a single negative or nonfinite
singular value in an otherwise valid spectrum. All 26 mutations were caught.
