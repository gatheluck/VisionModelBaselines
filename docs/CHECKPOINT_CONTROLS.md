# Checkpoint controls in Appendix H

Read the [revision guide](ARXIV_54.md) and [package scope](SUBMISSION_SCOPE.md).
The repository includes the analysis code. Supply the observations described below
to repeat the checkpoint comparisons. The reported checks used saved features.
They do not constitute new inference for every transformed checkpoint.

## Assemble the controlled panel

Run `python3 -m downstream.checkpoint_controls panel.npz` with NumPy.
Use numeric arrays and Unicode family names, no pickled objects. Preserve one
method order throughout. Each of the 24 methods has epochs 100, 200 and 300.

| Array | Shape | Meaning |
|---|---|---|
| `scores` | 24 × 4 | ImageNet, ADE20K, NYUv2 RMSE and SSv2 at the final epoch |
| `families` | 24 | Training family per method |
| `matrix_spectra` | 24 × 3 × 49 × 8 | Per-matrix statistics in registration order |
| `published_SIZE`, `equalized_SIZE`, `permutation_SIZE` | 24 × 3 × 128 each | Original, energy-matched and function-preserving embeddings |
| `spectral_SIZE` | 24 × 128 | Final-epoch embeddings with randomized singular vectors |

Replace SIZE with each of `200M`, `1B` and `3B`. See
[checkpoint copies](../downstream/checkpoint_copies.py) for PyTorch preparation.
Use a headless CTRL ViT. Call `matrix_spectra(state)` on the original state.
The patch projection precedes fused QKV, output projection and both MLP matrices
in each block. Columns are spectral norm, top 1, 5 and 10 energy fractions,
stable rank, entropy rank of squared singular values, tail slope and fit flag.
Energy is the sum of squared Frobenius norms of these 49 matrices.

For the permutation control call `permute(model, state, index)` with a zero-based
method-major index from 0 through 71. For `spectral(state, index)` use the
final checkpoint in original parameter order and method indices 0 through 23.
Strictly load each result into a separate copy before encoding it with
[Theta](../downstream/theta_replay.py). Compare the original and permuted
forward outputs on identical inputs. A spectral copy need not preserve outputs.

## Read the checks

The 24 runs all decrease in energy. Nearest neighbors match the epoch for
55 of 72 total energies and 60 of 72 block profiles. Shape identifies the
same run in 65 of 72 cases. Permuted copies retrieve their originals in all
72 cases at each size. Spectral copies retrieve 4, 6 and 8 of 24 respectively.

The final-epoch ridge comparison holds out two methods at a time. Use unscaled
embeddings and scalar descriptors. Standardize the 294 shape features using
the 22 training methods for prediction and all 24 for distances.
Mean log rank yields 0.794 concordance and 0.816 profile correlation.
The partial shape correlation is −0.0204 controlling for mean log rank alone.
Adding the energy gap and family mismatch gives −0.0489. Only the latter
matches −0.049. The report retains both specifications.

The ratios of median endpoint distances before and after energy matching
are 13.13, 232.48 and 258.51. For 1B, the two medians are 0.12529128 and
0.0005389381. Changing to single precision yields 232.46. The median of
paired ratios is 246.07. Using the lower middle value of each sorted list
instead of averaging both central values gives 240.50, close to the draft's
240. The upper middle values give 224.98. The earlier verification code
takes the reciprocal of the median of the paired after/before distances.
This gives 12.88319, 245.79151 and 255.57822, available as
`inverse_median_change` (null if a starting distance is zero). At two
significant digits the middle value gives 250, so it does not recover
the printed 240. A later panel with a different aggregation gives
243.56250, which rounds to 240. Keep the two versions separate.
A separate diagnostic, `rounded_before_inversion`, rounds the median
relative distance to two significant digits before taking its reciprocal
and again rounds to two significant digits. With the original observations
this gives 13, 240 and 260. For 1B the intermediate value is 0.0041.
The original rounding sequence is unconfirmed.
See `1B_sensitivity` in the report. The default still averages the central pair.

For ridge regression without standardization, 200M has 221, 202, 214 and
207 correct orderings out of 276 per task, with no ties. The three totals
are 844, 783 and 696 out of 1,104. Direct rounding gives 0.764, 0.709 and
0.630. Rounding to four decimals first and then rounding half up gives the
draft's 0.765, 0.709 and 0.630. The separate standardized 1B comparison
(791/1,104) would change from 0.716 to 0.717 under that rule. There is
no evidence for applying one rounding policy to both series.

## Additional comparisons

Use `random_targets` and `random_probe` in the [panel analysis](../downstream/checkpoint_controls.py)
to obtain target energies and score supplied random embeddings.
The [copy comparisons](../downstream/copy_comparisons.py) accept aligned
observations via `public` and `reverse`. Keep all 36 public models in the
retrieval bank, including six excluded from permutation. Pass the 13 scaling
indices and their scaled embeddings separately for each factor (0.5, 2, 4).
Only 3 of 117 queries retrieve their own model. For the reverse comparison,
use archived similarities for the same 72 checkpoints at each size. The random
reference is closer in 52, 66 and 66 cases respectively.

## Public weight statistics

For each of 36 public checkpoints, use the complete state dictionary
in the same order as the family labels and the three original Theta
embedding matrices. The matrices use one row per model.

```python
from downstream.copy_comparisons import norm_descriptor, norm_report

rows = [norm_descriptor(state) for state in states]
result = norm_report(rows, families, embeddings)
```

Use keys `200M`, `1B`, `3B` for the embedding matrices. The first
42 coordinates are percentiles from zero to 100 in steps of five for
the log RMS of floating-point tensors, first matrices and higher-order
tensors, then vectors. Floor mean squares at 1e-24. The extended version
adds the log count of all floating elements and the log summed squared
weight of the matrix group. Standardize columns across models and use
cosine distance. Exclude the query from nearest-family retrieval and
compare all 630 unordered pairs using Spearman correlation.

| Recorded input | Family matches | 200M | 1B | 3B |
| --- | ---: | ---: | ---: | ---: |
| Quantiles | 24/36 | 0.415626 | 0.416843 | 0.251035 |
| With count and energy | 25/36 | 0.442337 | 0.424058 | 0.256644 |

These are archived results. The tests use small tensors and generated
embeddings. They do not download the original 36 checkpoints.

### Transfer across encoder sizes

Run `python3 -c 'from downstream.copy_comparisons import transfer; print(transfer())'`
to read the [transfer results](arxiv54/transfer.csv). The primary query is
SimCLR v1 and the secondary one is Jigsaw Puzzles++, both at epoch 300.
Targets are Franca at epoch 300, the same method at epoch 100, or a random
initialization added to the 72-checkpoint bank. Each fitted transformation
is evaluated with all three encoder sizes. Only the 200M optimizer includes
the secondary query and random targets.

Use `retrieval(query, bank, source, target)` with zero-based indices for
new observations. Ranks start at one and ties share rank. The two norm
statistics divide the query norm and Euclidean distance by the target
norm. Raw token and invariant spectral ranks use their own cosine banks.
For the primary query targeting Franca, all six changes of encoder size
return the original source as nearest. For the earlier checkpoint only
the two transfers between 1B and 3B retain cosine rank one. Their
Euclidean ranks are 6 and 9.


### Offline public checkpoint controls

Use the [36-model inventory](arxiv54/public_models.csv) with
[public_copies](../downstream/public_copies.py). The name separates
the Hub owner and model with `__`. Supply local weights, the original
config, and a list of keys in model registration order. With Transformers
4.53.1 this is the model state dictionary order including persistent
buffers. Older checkpoints can require restoring position or attention
indices. An alphabetically sorted file can have the right names and
still produce a different randomization.

```python
from downstream import public_copies as controls

row = controls.inventory()[i]  # zero-based study index
state = controls.load(weights_path, config_path, keys, row)
randomized = controls.spectral(state, i)
if row["copies"] == "yes":
    changed = controls.permute(state, model.config.to_dict(), i, level=50)
if row["family"] in ("vit", "deit"):
    scaled, reference_eps = controls.rescale(state, 2, model.config.layer_norm_eps)
```

Pass paths as `pathlib.Path`. Loading checks SHA-256 of each file,
family, key order and floating element count. Use CPU tensors. Run each
operation independently on the original state. Unchanged entries may
share storage. Keep inputs and outputs read-only.

* For the 30 eligible models, move 10, 50 or 100 percent of hidden units
  and attention heads (at least two), preserving groups and paired axes.
  Compare the hidden output against the original with the same input.
* For all 36, randomize the two singular bases of each eligible floating
  weight after flattening dimensions after the first. This control
  preserves singular values before the final cast, not predictions.
* For the 13 split-attention ViT and DeiT models use factors 0.5, 2 and 4.
  Compare the modified model at its original epsilon with the original
  weights at `reference_eps`. The reference epsilon is divided by the
  squared factor.

Run `python3 -m unittest tests.test_public_copies` for small CPU examples.
The recorded orders match all 36 digests. Full checkpoint files and
order lists are external inputs. Model-wide inference and extraction
from these files have not been repeated here.

### Compare hidden states after conversion

With Transformers and Safetensors installed, continue the offline example
for a supported permutation or rescaling. Supply a full configuration
dictionary (including the model type). Use only trusted local checkpoints.
Each load writes a temporary local Safetensors copy and configuration.
The model loader runs offline with remote code disabled.

```python
config = model.config.to_dict()
if row["copies"] == "yes":
    print(controls.verify_hidden(state, changed, config))
if row["family"] in ("vit", "deit"):
    print(controls.verify_hidden(state, scaled, config, reference_eps=reference_eps))
```

Both passes use two synthetic images drawn on CPU with seed 20261211.
The permutation check accounts for renamed tensors in the vision tower
and requires maximum absolute FP64 error at most 1e-8. The scale check
uses 1e-9 times one plus the reference maximum absolute value. Specify
`device="cuda"` for a local GPU. The spectral control changes predictions
and is outside this comparison.

The archived checks cover 90 permutations and 39 rescalings per encoder
size. The largest errors were about 7.51e-12 and zero, respectively.
The same 30 and 13 models recur across the three sizes. The new offline
loader was exercised on a small ViT using `python3 -m unittest
tests.test_public_inference`. The full panel still needs fresh inference.
