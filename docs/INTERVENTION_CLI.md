# Optimizer and feature interventions

These table numbers refer to v54 and differ from the earlier submission.
Use a fixed feature bank per method and LayerNorm setting at 300 pretraining
epochs. These
commands train heads for the shift comparison in Table 36, the gradient
measurement in Table 38 and a subset of Tables 43–45. No backbone is trained.

```sh
python3 -m downstream.intervention_cli ssv2 adam --cache bank --out adam
python3 -m downstream.intervention_cli ssv2 adamw --cache bank --out adamw
python3 -m downstream.intervention_cli ssv2 sgd --cache bank --out sgd
```

Choose ssv2, ade20k or nyuv2 and a fresh output directory. Add
`--device cuda` for GPU execution. The default is CPU. For a one-epoch
interface check on a small bank, use `--smoke`. Its scores are unsuitable
for comparison with the paper.

## Inputs

Provide NumPy arrays train_x.npy, train_y.npy, val_x.npy and val_y.npy.
Features are FP32 with channels last. Video features are spatially and
temporally pooled four-frame vectors. Dense features have a 14 by 14 grid.
Classification labels are integer class indices. Segmentation labels are
integer 224 by 224 maps with 255 ignored. Depth targets are FP32 arrays
of shape N by 1 by 224 by 224 in meters with zero denoting invalid pixels.

| Task | Training bank | Validation or test | Held from training for SGD |
| --- | ---: | ---: | ---: |
| SSv2 | 33,784 | 24,777 | 1,698 |
| ADE20K | 20,210 | 2,000 | 101 |
| NYUv2 | 795 | 654 | 80 |

SSv2 uses the class-stratified fifth from the intervention experiment.
For SGD, supply held.npy, a Boolean vector in training order with True
for each original held example. The program checks sizes. The caller
must verify the row identities, task preprocessing, precision and order.
Training statistics include the entire original bank, even rows held
from SGD updates. Validation examples never select the learning rate.

## Training and output

Each head uses seed zero and 30 epochs. Batch size is 8 for SSv2 and
16 for dense tasks. All three optimizers compare raw features against a
dense shift and a one-channel shift at k = 10. Adam measures the gradient
ratio on the first projection immediately after backward, before each
update. See [the diagnostic definitions](READOUT_DIAGNOSTICS.md).
AdamW adds centering, channel scaling, global RMS scaling, standardization,
rotation, Householder alignment, dense shifts at k = 3 and 30 and two
raw learning rates (0.0001 and 0.01). Other Adam and AdamW runs use
0.001. Only AdamW uses weight decay (0.01).

SGD adds standardization and Householder alignment. For each condition,
it uses momentum 0.9, cosine decay and ten initial rates in powers of ten
from 0.00001 to 10000. The best final held score wins, with lower rates
preferred on a tie. NYUv2 minimizes RMSE. The others maximize the score.
Only the winner is evaluated on the final split. The command stops on a
nonfinite loss or score. It does not reproduce failed-trial exclusion.

metrics.json holds scores, selected rates, final held scores for SGD and
gradient summaries for Adam. Its recipes field maps original experiment
keys to scores for [table aggregation](../downstream/intervention_tables.py).
Combine the Adam and SGD maps with AdamW raw and standardized scores
from the same feature bank for each method. Use the AdamW map for
diagnostic recipe and value columns. heads.pt stores selected states and
statistics.pt stores the mean and population variance.

For VAE, Colorization and Rotation, use backbone LayerNorm epsilon 1e-6
for interventions and their paired AdamW controls. Train the two standalone
readouts at 1e-5 for these three methods as specified in Appendix G.
The feature bank determines epsilon before head training. See the
[aggregation inputs](STANDARDIZED_READOUT.md#rebuilding-the-intervention-tables)
for where each score goes.

This command omits final LayerNorm substitutions,
the multi-seed initialization study and per-epoch gradient dumps. The
tests use small fixtures. Full training and exact GPU agreement have
not been verified.

[Package scope for the earlier submission](SUBMISSION_SCOPE.md)
