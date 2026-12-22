# Frozen readouts and checkpoint comparisons

The [revision guide](../../docs/ARXIV_54.md) links the training commands,
score exports, normalization and weight diagnostics. This change adds
separate entry points. The previous training defaults remain unchanged.

## Checks

Run with PyTorch, NumPy and the downstream dependencies.

```sh
python3 -m unittest tests.test_readout_cli tests.test_intervention_cli tests.test_intervention_tables tests.test_norm_controls tests.test_readout_diagnostics tests.test_weight_features tests.test_weight_uncertainty
```

- Before the new commands, the fixture could not produce head weights or
  validation scores. Small feature banks exercise all four tasks, repeated
  training, seed changes, partial batches, invalid inputs and output protection.
  Holding the shuffle order fixed isolates the seed used for initialization.
- We checked the diagnostic implementations against small reference computations
  and compared recorded summaries with Tables 37 and 38. For Tables 43–45,
  468 selected scores and 154 of 156 correlations matched at printed precision.
  The two exceptions in Table 44 are documented in the revision guide.
- We recomputed the four-method sensitivity from the underlying score exports.
  The full SSv2 training set and the intervention subset are separate comparisons.
- Checkpoint operations use synthetic states. Repeated fits on all 72
  checkpoints, Theta inference, and GPU equivalence remain unverified.
  A full retraining run is outside these checks.
