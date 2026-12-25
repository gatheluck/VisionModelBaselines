# Cross-size retrieval and verification of the v54 statistics

See the [revised guide](../../docs/ARXIV_54.md) and
[earlier scope](../../docs/SUBMISSION_SCOPE.md).

- H.9. Read the three saved transfer records after checking the release
  hashes. Extract all 30 evaluations, including the two random targets
  per evaluation size. Test cosine and Euclidean ranking independently.
- Public models. The archived summary and its code digest agree with
  the release manifest. Test both descriptors with generated weights.
  The 36 full models were not re-encoded.
- H.11. The additional verification scripts order methods by study ID
  before permuting labels. Recomputing on the original panel matched
  all three exceedance counts. Unsorted input gave 3,332 and 1 instead
  of 3,410 and 2 for the first two comparisons.
- H.13. Using 2,000 draws for cubic adjustment and 10,000 for normalized
  alignment recovers both reported p-values on the original panel.
- Endpoint compression. The reciprocal of the median change in the old
  panel gives 245.79 for 1B. The later panel cannot establish which
  computation produced the earlier manuscript's 240.

With downstream dependencies installed, run:

```sh
python3 -m unittest tests.test_public_comparisons tests.test_composition tests.test_revision_reanalysis tests.test_copy_comparisons tests.test_checkpoint_controls tests.test_arxiv54 tests.test_no_hard_coded_methods tests.test_current_doc_terms
```

The new cases initially failed on missing comparison functions, the
missing reciprocal statistic and unavailable study-specific permutations.
All 47 related tests passed after implementation. Mutation tests caught
all 25 changes. These checks do not establish fresh full training runs.
