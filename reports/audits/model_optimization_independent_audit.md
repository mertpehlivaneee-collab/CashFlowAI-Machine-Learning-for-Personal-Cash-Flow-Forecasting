# Model Optimization Independent Audit

**Status: PASS**

This is automated independent verification, not a human academic review.

## Checks

| Check | Result |
| --- | --- |
| `v2_fingerprints_match` | PASS |
| `feature_row_counts` | PASS |
| `customer_split_counts` | PASS |
| `customer_split_isolation` | PASS |
| `predictor_allowlist` | PASS |
| `five_grouped_folds` | PASS |
| `grouped_fold_nonempty` | PASS |
| `optuna_trial_budget` | PASS |
| `optuna_persistent_history` | PASS |
| `selection_frozen_before_test` | PASS |
| `post_test_metadata_repair_documented` | PASS |
| `selected_configuration_has_parameters` | PASS |
| `validation_metrics_recomputed` | PASS |
| `test_prediction_row_alignment` | PASS |
| `test_prediction_target_alignment` | PASS |
| `selected_prediction_model_reproduced` | PASS |
| `test_metrics_recomputed` | PASS |
| `test_prediction_rows_complete` | PASS |
| `alert_threshold_reproduced` | PASS |
| `fixed_preprocessing_files_present` | PASS |
| `test_suite` | PASS |

## Evidence

- V2 fingerprints: `{"customer_week_panel.parquet": "f91c25fc7a3a34ffba0fe22e51f0f50a386dd8591d2eb49b4f772d5f89b4a9bc", "forecasting_features.parquet": "bffa3941fcf54fe3688d5d9016c612f56d0da36fe46fbc9c38832031d63bddc7", "preprocessing_completion_manifest.json": "396fa0b8d9392696021ee4d563b9744a4a7a2f4777173b46e1a7de21deac6dce", "split_manifest.parquet": "428c94f3e560723fccc8f8d4a36f86ee9a0ce5ef0120bfcf7e97851b5b64f7d4"}`
- Split customer counts: `{"test": 750, "train": 3500, "validation": 750}`
- Split row counts: `{"test": 70877, "train": 328369, "validation": 70609}`
- Optuna trials: 64
- Completed trials: 24
- Selected candidate: `lgb_calibrated_raw`
- Post-test metadata repair: `7dd673e5c6812a453a7f731a93ba8b6de3921dcb3f1e369a53061eb25bd8b651` -> `b4dd4b2749f1d613ec22c8d51abe2422e11b8a72b63e3cc050b9c26a2e1e5827`; test result changed: `False`
- Selected validation MAE: 738.480077 EUR
- Selected test MAE: 730.996528 EUR
- Strongest validation baseline test MAE: 889.070322 EUR
- Maximum validation-metric recomputation difference: 0.000e+00
- Maximum test-metric recomputation difference: 0.000e+00
- Test-suite result: `126 passed in 29.20s`

## Limitations

- Customer-grouped cross-validation is not temporal holdout validation.
- The test data were opened only after the model-selection checkpoint; this audit cannot independently prove earlier human process discipline beyond the recorded artifacts.
- Provenance disclosure: After the test-unlock checkpoint, model_selection_decision.json was edited to complete metadata about the already frozen candidate, including hyperparameters, best iteration, and the canonical model path. The selected candidate, target model, prediction files, threshold, interval configuration, and reported test results did not change. Filesystem timestamps support the disclosed order but cannot independently prove that no undocumented test access occurred before this repair.
- Residual intervals are development-calibrated and do not provide independent-observation coverage guarantees.
- Synthetic data cannot establish real-world financial reliability.

## Decision

**GO**
