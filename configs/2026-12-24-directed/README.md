# ImageNet probes and directed retrieval

This check uses the December 22 research release and v54.
See the [scope](../../docs/SUBMISSION_SCOPE.md) and [updated guide](../../docs/ARXIV_54.md).

- Table 35. The five epoch-100 summaries agree with the 15 printed top-1
  scores at two decimals. The new image loader and probe loop follow the
  training engines and shared probe script. AP comes from separate runs.
- H.9 and H.10. Checked both transformation families against the original
  implementations on a two-block, width-four fixture. State tensors,
  gradients of a sum of sines and Adam parameters matched for four updates
  at absolute and relative tolerance 1e-12. The split-attention canonical
  states matched as well. The embedding test uses a substitute encoder.
- H.13. Applying the earlier one-sided permutation procedure to partial
  correlations gives p = 0.16518 with 10,000 draws. We have no evidence
  that this was the procedure behind the manuscript's 0.16.

Run the following with the downstream dependencies installed.

```sh
python3 -m unittest tests.test_directed tests.test_composition tests.test_probe_images tests.test_standardized_readout tests.test_weight_features tests.test_no_hard_coded_methods
```

Before implementation the identity transformation failed the forward
and ranking checks. The crop and validation tests required fresh image
batches and the permutation test required method-level label shuffling.
The first mutation pass missed a zero row elsewhere in the bank. An
independent invalid-candidate test now covers it. All 41 related tests
passed locally. Full ImageNet training and original Theta inference were
not repeated.
