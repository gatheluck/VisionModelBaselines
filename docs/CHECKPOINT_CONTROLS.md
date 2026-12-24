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
240. The upper middle values give 224.98. The original choice is unknown.
See `1B_sensitivity` in the report. The default still averages the central pair.

The 200M concordance has 221, 202, 214 and 207 correct orderings out of
276 per task, with no ties. The exact fraction 844/1,104 rounds directly
to 0.764 as in the saved text. Rounding first to 0.7645 and then rounding
half up gives the draft's 0.765. This is a possible explanation. The
report exposes correct, comparable and tied prediction counts per task.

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
