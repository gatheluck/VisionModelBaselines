# Appendix F and Table 45 (v68)

Table numbers refer to v68 unless otherwise stated. For the earlier submission, see the [package scope](SUBMISSION_SCOPE.md).

Run the following from the repository root with NumPy installed.

```sh
python3 -m downstream.v68_sensitivity
```

The JSON compares the raw and standardized rankings at 300 epochs. For
each task it reports Spearman correlation for all 32 methods, then after
removing SwAV, SimCLR v1, SimCLR v2 and Barlow Twins. It recomputes ranks
on each remaining set of 28 methods and checks all 35,959 other exclusions.

| Task | All methods | Without the four | Best other exclusion | Others matching or exceeding |
| --- | ---: | ---: | ---: | ---: |
| ADE20K | 0.735 | 0.958 | 0.950 | 0 |
| NYUv2 | 0.812 | 0.989 | 0.991 | 1 |
| SSv2, full training | 0.662 | 0.895 | 0.872 | 0 |
| SSv2, training subset | 0.671 | 0.878 | 0.866 | 0 |

The one better NYUv2 exclusion drops MoCo v1 in place of SimCLR v1.
The table above rounds to three decimals. The command retains the
calculated correlations.

## How the results were checked

- [Table 45 observations](arxiv68/readout_ranks.csv) pair the ratios of
  feature mean norm to the norm of channel standard deviations with the
  original ratios before display rounding. The inputs come from the
  study's December 31 feature mean and rank summaries. The command checks
  ordering and formatting. It does not extract features.
- [Standalone readouts](arxiv68/readouts.csv) determine all 192 ranks of
  Table 45. Use LayerNorm epsilon 1e-5 for VAE, Rotation and Colorization.
  Lower NYUv2 error ranks first. For the standardized SSv2 training subset,
  DINOv2 and I-JEPA tie at rank 9.5. Forcing integer ranks changes the result.
- For all SSv2 training clips, use [Table 44](arxiv68/raw.csv) and
  [Table 23](arxiv68/controlled.csv). Both 300-epoch score columns retain
  distinct values at printed precision. The comparison rejects rounding
  ties here because those scores could no longer establish the order.
- Tests compare all four results against the archived removal analysis
  after the CMC rerun. The earlier [v54 analysis](ARXIV_54.md) has
  different rankings and should be run separately.
