# Reproduce v68 adaptation reports, detection inputs and Appendix H controls

Use the [v68 guide](../../docs/ARXIV_68.md) for commands and required inputs.
The reported checks concern the selected observations and the public task
interfaces. They do not establish checkpoint identity or a fresh experiment.

## Changes and evidence

- The Figure 3 comparison CLI returned 35 cells even for a v68 plan and
  accepted a model removed from that panel. Both the configuration generator
  and the reporting CLI now select the same models. The test compares all
  28 v68 target means and standard deviations with the revised data.
- The detector rejected the new profile before loading the encoder. The
  revised controlled COCO adapter and its run list specify the separate
  class position and bicubic patch positions. The three verified providers
  use the same exports and input transforms as before. Test rectangular
  images with the frozen encoders and run the detector through its task CLI
  on a tiny dataset. Full training and other providers remain unverified.
- The epoch summary lacked individual neighbour identities. The Table 49
  replay checks the nearest checkpoint before splitting queries at the
  median. Saved study panels matched the six rows, two groups per row and
  the single equalized exception. The initial CLI missed the distance
  comparisons. All 12 values now match using endpoint distance medians,
  all within-run pairs for spread and separate minima for each query.
  The original text generator uses two significant figures before
  integer formatting. No new descriptors were extracted.
- The old parameter analysis used an earlier population. The revised
  geometry study (revision 35) updates three parameter and matrix
  measurements and seven transformed coordinates. Reproduce the size and
  rank controls and the transformations with these inputs. The exact
  power-law fitter remains unresolved.
- The fine-tuning CLI previously ignored the revision option. Compare all
  30 Table 54 entries and the seed contrasts from the archived CIFAR-100
  counts. The MAE controls appear only in the text. The original equalization and fine-tuning analyses (experiments
  8 and 22) inform the interpretation of the recorded trials.

## Checks

Run from the repository root in the downstream environment.

```sh
python3 -m unittest tests.test_v68_adaptation tests.test_v68_appendix tests.test_v68_epochs tests.test_v68_controls tests.test_v68_plane tests.test_v68_theta tests.test_parameter_plane tests.test_feature_invariance tests.test_weight_space tests.test_revision_reanalysis tests.test_figure3_lora_configs tests.test_figure3_comparison tests.test_revised_reporting tests.test_three_scaling_evaluation tests.test_downstream_coco tests.test_port_completeness.TestEverySpecAnchorStillExists tests.test_submission_scope tests.test_current_doc_terms tests.test_no_hard_coded_methods
python3 bin/mutate.py --spec mutations/v68-followup.json
```

The related suite passed 111 tests without skips. All 48 mutations were
detected after adding checks for direction, conflicting paired seeds and
nonfinite rank inputs. The scripts reuse local task inputs. The separate
Table 49 replay requires the external log files.
