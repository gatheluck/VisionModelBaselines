# Appendix reanalysis

See the [scope](../../docs/SUBMISSION_SCOPE.md) and
[commands](../../docs/ARXIV_54.md#appendix-figures-and-checks).

The 192 Table 42 ranks agree with ordering the unrounded diagnostics.
The 104 final counts come from the paired experiment, Table 50 and the
additional controls. The 12 overlaps agree. All 30 displayed Table 50
means agree. The MAE global rate discrepancy remains in the manuscript.

The saved Table 48 inputs give 24/24 gain matches, Spearman 0.969565,
51–68 own-run matches out of 72 in random subsets, fold-scaled concordances
0.788949 and 0.793478 and partial correlations 0.047363, 0.498417 and
0.542503 (query–key balance). The source archive is outside this repository.

The tests first detected missing reports, plots and optimizer controls,
then a missing required seed and missing links to the two input files.
Run `python3 -m unittest tests.test_revision_reanalysis tests.test_weight_finetune tests.test_arxiv54`
with NumPy, Torch, torchvision and timm. All 17 targeted mutations were
detected. The training checks use CPU fixtures. No full retraining or
pixel-level comparison of SVGs with manuscript artwork was performed.
