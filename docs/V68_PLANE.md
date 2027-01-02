# Figure 7 and Appendix D (v68)

Table numbers refer to v68 unless otherwise stated. For the earlier submission, see the [package scope](SUBMISSION_SCOPE.md).

From the repository root with NumPy installed, run

```sh
python3 -m downstream.v68_plane
```

This prints JSON for three comparisons. All use seven held-out families.
The [v54 comparison](AGREEMENT_PLANE.md) has different populations and
detector exclusions. Neither training nor image feature extraction runs
in this command.

## Fixed references

[Task observations](arxiv68/plane.csv) contain the unrounded scores behind
Table 33. Protocol A uses 78 ASIS rows. Protocol F uses the shared frozen
backbone protocol for 19 rows including the patch reference. The SSv2
entry for HunyuanVideo-1.5 is blank in the fit inputs. Table 33 reports
its final 1.24% as non-converged. Only that task excludes this model.
All 96 non-reference models, including CaiT, enter COCO.

The image coordinate uses agreement with DINOv3-7B and the patch coordinate
uses agreement with π³ (`pi3`). For each task, rank the coordinates and
scores over the selected models, reversing NYUv2 errors. Regress task rank
on both coordinates and an intercept. Rotate the fitted angles and all
family refits by the same amount to draw ImageNet-1K horizontally.
The JSON field `fixed.tasks` reports these angles and correlations between
pooled predictions and observations. The last column ranks observations
relative to each training split instead of the full population.

| Task | Models | Angle | Image | Both | Both, training ranks |
| --- | ---: | ---: | ---: | ---: | ---: |
| ImageNet-1K | 96 | 0° | 0.90 | 0.90 | 0.86 |
| SSv2 | 95 | 15° | 0.64 | 0.69 | 0.64 |
| COCO | 96 | 33° | 0.34 | 0.35 | 0.44 |
| ADE20K | 96 | 53° | 0.12 | 0.68 | 0.71 |
| NYUv2 | 96 | 70° | −0.39 | 0.66 | 0.72 |

## Selecting patch references and computing reference-free coordinates

[Patch observations](arxiv68/plane_candidates.csv) are the 133 reference
rows restricted to the 97 task models, in task file order. The extra rows
are DINOv3-7B, 32 CTRL checkpoints, two CLIP encoders and RGB blocks.
The `blocked` field lists excluded families separated by a vertical bar.
Both CLIP encoders are excluded for both VSSL and the multimodal family.

For Tables 34–35, include π³ as an observation. Each outer training set
chooses its own reference using inner held-family predictions, omitting
the candidate itself and ranking within training folds at both levels.
Candidate order breaks ties. The JSON field `nested` lists selected
references and predictions in task file order. Pooled Spearman correlations
are 0.54 on ADE20K and 0.60 on NYUv2.

[Additional observations](arxiv68/plane_centered.csv) supply centered
patch agreements and two uncentered columns measuring agreement with π³
on dense-task images. The `reference_free` analysis uses 97 models and
selects a matrix, a distance transform and two to four principal coordinates
inside each training fold. The resulting correlations are 0.62 and 0.52.
The `dense_rho` comparison excludes π³ and correlates patch agreement on
ImageNet with that on ADE20K (0.96) and NYUv2 (0.95).

## Provenance and limits

The study's December 31 release supplied the hand-assembled model scores
and patch agreements for the Figure 7 fit. The additional matrices come
from the selected geometry analysis, revision 35. Converting stored
distances to agreement by subtracting from one gave a maximum absolute
difference below 1e-15 across all 133 × 97 overlapping original entries.
The three image sets share the same row identifiers. The analysis checks
matrix symmetry, family exclusions and the SSv2 omission. These checks
cannot establish feature identity without the underlying model runs.
