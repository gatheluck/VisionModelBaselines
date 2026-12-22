# Paired uncertainty for Table 49

Use the same 24 CTRL methods in the same order in both sets of embeddings
and in the four columns of [300-epoch scores](WEIGHT_FEATURES.md).
Only the final checkpoints enter this comparison. Use all 72 checkpoints
separately for the [nearest-neighbour rates](WEIGHT_DIAGNOSTICS.md).

```python
from downstream.weight_uncertainty import compare_embeddings

report = compare_embeddings(canonical, published, scores)
print(report["difference"]["estimate"], report["difference"]["se"])
```

For each variant, pass a method-by-feature matrix for a single Theta size.
For the across-size comparison in Appendix H.12, stack the three matrices
in matching order into a size-by-method-by-feature array. Each output lists
pair concordance first and profile correlation second. Differences are
first minus second. Repeat with energy-equalized embeddings as the second
argument for the other contrast.

The jackknife omits one method from all variants and sizes together. Each
deletion recomputes descriptor standardization, the held-pair ridge fits,
score standardization and the Spearman correlation using cosine distances
between embeddings. Within each deletion, average over sizes before taking
the difference. The standard error is the population standard deviation
of the deletion estimates times the square root of the method count minus
one. The sizes share checkpoints and are not independent replicates.

The [checkpoint report](CHECKPOINT_REPORT.md) reproduced all 18 printed
standard errors in Table 49 from stored descriptors and task scores.
Averaged across the three sizes, the canonical profile correlation fell
by 0.23 (SE 0.10) relative to the published checkpoints and by 0.26
(SE 0.12) relative to the equalized copies. The individual deletion
estimates were not independently compared with the original ones.

See the [earlier package scope](SUBMISSION_SCOPE.md).
