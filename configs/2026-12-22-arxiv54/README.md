# Revised experiments, December 22

See the [revision guide](../../docs/ARXIV_54.md) for the data, commands and
limits. We compared the revised study and its change report with the
corresponding experimental records. The earlier release remains available.

The ranking test starts from per-task scores. Prediction tests start from
aggregate agreements, and readout and weight-space tests use small fixtures.
The additional checks on recorded results were separate from these unit tests.
They included all 85 unified observations, the 400 extended scores, ten
held-out correlations, the five non-null own-run counts in Table 48 and
the 30 two-seed means in Table 50. The revised NYUv2 generator scores use
pooled errors. No checkpoint, feature dump or training dataset is included.

Run the following tests with NumPy and PyTorch installed.

```sh
python3 -m unittest tests.test_arxiv54 tests.test_raev2_generator tests.test_standardized_readout tests.test_weight_space tests.test_weight_diagnostics tests.test_public_readme tests.test_readme_results
```

The new comparisons previously lacked inputs and implementations. Before
the metric check, reversing the AP direction left LP and AP incomparable
without an error. The regression test exercises this with a temporary CSV.
These checks cover calculations and adapters, not independent training.
