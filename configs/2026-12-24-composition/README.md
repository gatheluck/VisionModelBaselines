# Revised video reader and weight comparisons

See the [reproduction guide](../../docs/ARXIV_54.md) and
[package scope](../../docs/SUBMISSION_SCOPE.md).

The existing SSv2 provider validation rejected a single query block for
two encoders. The revised opt-in keeps prior configurations intact. All
15 recorded AP trials agree with Table 24 after aggregation. Four direct
routes completed small training updates. The generator remains separate.

The original feature extraction scripts matched the recorded code digests.
The 59 composition ratios and 45 alignment scores are distinct. On the
saved features, all 24 trained models beat their matched copies on each of
four pair types. The median log gain was 0.482709. The normalized median
was 0.525889 and its profile correlation was 0.063461. No model was
retrained at full scale. The archived methods do not establish the exact
permutation test or the original floating-point environment.

The initial tests failed on the missing ratio and report functions, missing
QR diagnostic and refusal of the new profile. The focused suite passed
49 tests. The first mutation run exposed a missing check on zero ratios.
The stronger test requires rejection before taking logs. All 18 final
mutations were detected.

The shared machinery scan flagged direct provider names. Each provider
now declares support. The expanded focused suite passed 58 tests and
all 18 mutations were detected after the change.
