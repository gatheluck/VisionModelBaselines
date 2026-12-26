# Weight-space experiments

[Weight-space functions](../downstream/weight_space.py) cover Figure 8's
rescaling, the Table 46 summaries and Table 50's paired aggregation. They
take user-provided tensors, embeddings or validation records. They do not
train models or run Theta. For Tables 47–49, see the separate
[checkpoint comparisons](WEIGHT_DIAGNOSTICS.md).

## Change the parameterization

Use a headless, pre-LayerNorm CTRL ViT-B/16 state with fused QKV, no
LayerScale, no query/key normalization and no rotary embeddings. Use
CPU float64 tensors. The full arm multiplies the patch projection and
four matrices per block by the same factor. Its matrix energy therefore
changes by the square of that factor. The residual arm scales only the
52 residual writes. The LayerNorm arm uses the paired channel multipliers
from the two-seed CIFAR-100 experiment.

```python
from downstream.weight_space import matrix_energy, equalize, rescale
from statistics import median

# states contains all 72 original states, in method-major epoch order.
target = median(matrix_energy(s) for s in states)
balanced = equalize(states[0], target)
shrunk = rescale(states[0], 0.646)
residual = rescale(states[0], 0.25, arm="residual")
layer_norm = rescale(states[0], arm="lngain")
```

Before encoding, compare the final tokens of the transformed model at
the original epsilon with the original model evaluated using epsilon
divided by the squared residual scale in **all** LayerNorms, including
the final one. At unchanged epsilon the two outputs can differ. For the
LayerNorm-only arm the residual scale is one.

## Summarize the measurements

```python
from downstream.weight_space import epoch_summary, paired_accuracy

# Two panels per Theta size, each shaped (24, 3, 128).
for panel in (original_embeddings, equalized_embeddings):
    print(epoch_summary(panel))

# One record per method, arm and seed.
print(paired_accuracy(records))
```

For each method supply the raw embeddings at epochs 100, 200 and 300.
Cosine neighbours exclude the query. The ridge probe holds out a complete
run, centers training features and uses the mean training Gram diagonal
as its penalty. Fit a separate probe on each panel.

For the five-epoch run, each record supplies a method name, an arm
(`orig`, `resid0.25`, `resid4`, `resid16`, `lngain`), seed 0 or 1,
`final_top1` in percent, and `history` ending with
`{"epoch": 5, "val_top1": ...}`. Keep full precision until displaying
the mean with two decimals. Do not mix additional seeds, alternate
learning rates, or longer runs into the paired comparison.

For the files included in the earlier portable release, see the [package scope](SUBMISSION_SCOPE.md).

## Fine-tune a paired copy for Table 50

Use PyTorch with CUDA and BF16 support, torchvision, timm and NumPy.
Start from a trusted, headless 300-epoch CTRL state dictionary in a
PyTorch file. The loader uses weights-only mode. Supply CIFAR-100 as
ImageFolder directories named `train` and `val` with matching classes
and 50,000 and 10,000 images, respectively.

```sh
python3 -m downstream.weight_finetune backbone.pt cifar100 stored-0.json --method DINO --arm orig --seed 0
```

Choose a new output file for every arm and seed. Use the five arms above
and both seeds for each method. The command checks the adjusted-epsilon
identity on two generated inputs in double precision before training.
It initializes a zero classifier and updates all parameters with AdamW
(learning rate 0.0001, weight decay 0.05). The first epoch warms up the
learning rate linearly and four more decay it by cosine, per update.
Training uses random 224-pixel crops (scale 0.5–1), horizontal flips and
batches of 128 with the last partial batch dropped. Validation uses
224-pixel resizing and batches of 256. Both use ImageNet normalization.

Load each output with `json.load` and pass the list to `paired_accuracy`.
The saved 60 run summaries reproduce all 30 displayed means. Separately,
tests compare ten optimizer updates and run the command with a small
substitute backbone and CPU data. They do not verify a fresh GPU run
of the full training command.

## Appendix H.15 controls

Keep these runs separate from the two-seed Table 50 comparison. Pass
`--seed 0`, `1` or `2` for the five-epoch MAE and DINO comparisons
of `orig`, `resid4`, `canon` (canonicalized weights) and `lngain`.
For MAE, `resid4eps` also scales LayerNorm epsilon by 16 during training.
`lrwrites4` starts from the original weights and quarters the learning
rate only for the 52 residual-write tensors, retaining AdamW's epsilon and
weight decay. Use the first two seeds for the 15-epoch comparison
(`orig`, `resid4`) and the five-epoch global learning-rate controls
(`orig` at 0.00005 or 0.000025). Warmup stays at one epoch.

```sh
python3 -m downstream.weight_finetune mae.pt cifar100 half.json --method MAE --arm orig --seed 0 --lr 0.00005
python3 -m downstream.weight_finetune mae.pt cifar100 long.json --method MAE --arm resid4 --seed 0 --epochs 15
python3 -m downstream.finetune_trials
```

The last command reads saved counts, independently of the training commands.
It checks all 104 trial records, including 12 repeated conditions, and
recomputes the two-sided sign-flip tests on ten paired differences per
rescaling (five methods excluding SwAV, two seeds). The MAE baseline is
73.675%. At half the base rate, 5,017 and 5,114 correct out of 10,000
give 50.655%. At one quarter, 2,858 and 2,961 give 29.095%. The v54
paragraph attributing 50.66% to a fourfold reduction conflicts with the
recorded rates. In all six five-epoch runs (base, half and quarter
rates for two seeds), the final epoch also gave the highest validation
accuracy. Selecting the best epoch cannot explain the difference.

## Directed retrieval (H.9 and H.10)

Use a fixed bank of weight embeddings, one row per candidate in the
original order. The query changes, the candidate bank stays fixed. A
rank of one means no candidate has higher cosine similarity than the
target. Include the source in the ranking. Ties share rank.

For H.9 use a headless CTRL state with fused attention. For H.10 pass
`public=True` for a ViT with separate query, key and value projections
under `encoder.layer`. Keep the final normalization and classifier fixed.
Both settings optimize positive gains on the normalization and reciprocal
query/key scales, each bounded between 1/4 and 4. H.10 also balances the
value and output projections and scales the residual stream. Compare
predictions at the original epsilon and with the change in effective
epsilon accounted for (original epsilon divided by the residual scale
squared). Run `canonical_public` on both H.10 states to fold affine
normalizations and balance paired weights at unit patch norm.

Given the original frozen Theta pipeline in evaluation mode, a CPU state
dictionary, its positional encoding argument and a CPU embedding bank:

```python
from downstream.directed import optimize, theta_encoder

encode = theta_encoder(pipe, state, lape=lape)
changed, trace = optimize(state, encode, bank, source, target, steps, public=True)
print(trace[0], trace[-1])
```

Use the matching tokenizer and autoencoder with a differentiable
`batch_encode` implementation under the inference decorator. The adapter
uses FP32 tokens, fixed windows and the mean of valid latent rows.
The first embedding must match the source direction. Optimize with Adam
at 0.05 using FP32 cosine loss for H.9 and FP64 for H.10. The trace
includes the starting point and one entry after each update. Supply the
actual update count for each pair. The original jobs stopped according
to available time. The six H.9 runs used 245–250, 71–72 and 27–28
updates for the three increasing encoder sizes. The 21 H.10 runs used
275–284 updates.

The six recorded H.9 target ranks changed from 3, 3, 7 and 37, 54, 53
to one. In H.10, 19 of 21 targets reached first place and the other
two reached ninth. Scaling alone gave four first places and 13 in the
top three. These counts come from saved outputs. The routines here
do not load the original checkpoints, reconstruct the bank, automatically
run the control sweeps or reproduce the original timing limits.

Run `python3 -m unittest tests.test_directed` for CPU examples with
small transformers and a substitute tokenizer and encoder.

## Retrieval controls

Run `python3 -m downstream.retrieval_panel` to summarize the
[366 recorded controls](arxiv54/retrieval.csv) for H.9. Each of the
three encoder sizes uses the same 300-epoch query, with either another
method (Franca, `different`) or the query's 100-epoch checkpoint
(`earlier`) as the target. The table stores target cosine similarities.
Each pair has 20 sign draws, 20 permutations with random signs, 20
signed scalar draws and one deterministic mean. The mean is excluded
from the random control count. Position counts scores at least as high
as the optimized score, plus one. The median fraction is the median
change from the starting similarity divided by the optimized change.

All 180 random draws toward Franca finished below the starting similarity.
For the earlier checkpoint the sign draws retained median fractions of
10.48%, 77.44% and 73.16% at 200M, 1B and 3B respectively.

To regenerate a control, retain the trained transformation from
`fit_orbit` with the same arguments as `optimize` in H.9. Use the
original FP64 CPU state and the actual head count (12 for the study).
For example, after fitting the 200M encoder toward Franca:

```python
from downstream.directed import control, control_plan, fold

folded = fold(state)
baseline = control(move, 12, "sign", 20261218)
for kind, seed in control_plan("200M", past=False):
    trial = control(move, 12, kind, seed)
    changed, _ = trial(state)
    embedding = encode(changed)
```

The earlier single sign baseline and affine folding are separate from
the 366 trials. The scalar control preserves root mean square log scale
per normalization vector and per attention head. The mean uses the signed
mean log scale for each such group. The permutation operates on all
coordinates within each parameter tensor before assigning random signs.

For H.10, `scale_ranks(state, encode, bank, source, target)` returns ranks
for residual scales 0.25, 0.5, 1, 2 and 4 in the split-attention layout.
Take the minimum rank per pair. A separate factor-eight sensitivity check
does not enter this comparison. The function validates the original
embedding at scale one and keeps the source in the candidate bank.
