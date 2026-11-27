# Feature Ablation Results

| candidate | feature_count | validation_mae | validation_rmse |
| --- | --- | --- | --- |
| lgb_calibrated_additive_median | 18 | 738.4800305457733 | 1653.2921544336068 |
| lgb_calibrated_raw | 18 | 738.4800768284589 | 1653.2870925583693 |
| lgb_full18_tuned | 18 | 738.4800768284589 | 1653.2870925583693 |
| lgb_objective_regression_l1 | 18 | 738.4800768284589 | 1653.2870925583693 |
| lgb_no_credit_debit_tuned | 14 | 743.0770217160904 | 1658.9732106437925 |
| lgb_objective_fair | 18 | 750.8653606353778 | 1670.2468978928096 |
| lgb_no_calendar_tuned | 14 | 804.8240049553442 | 1742.6962414057712 |
| lgb_lags_and_rolling_tuned | 8 | 820.9436996350653 | 1761.9268172370805 |
| lgb_untuned_reference | 18 | 820.9902814239451 | 1609.0271276596447 |
| lgb_calibrated_linear | 18 | 821.0900361785335 | 1630.5299044586468 |
| lgb_calibrated_additive_mean | 18 | 827.348940757981 | 1631.010251574337 |
| lgb_lags_only_tuned | 4 | 833.8804888318057 | 1785.2585498399133 |
| lgb_objective_regression | 18 | 836.973196073526 | 1618.9213136249068 |
| lgb_objective_huber | 18 | 1047.9205854180434 | 1808.4231581115578 |
