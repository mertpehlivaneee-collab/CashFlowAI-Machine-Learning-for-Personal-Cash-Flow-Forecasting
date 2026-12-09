# Additional Model Experiments

## Status

These XGBoost and CatBoost runs are **exploratory**. They use the existing
customer-disjoint train, validation and test partitions and the same EUR
target, but the test split had already been opened for the frozen primary model
selection protocol. Their test results therefore cannot be used to select a
replacement deployment model without a new prospective evaluation protocol.

Both experiments use 20 input columns. The primary LightGBM contract uses 18
approved predictors. The additional `origin_week_index` and
`history_week_count` fields describe past history but are not part of the
frozen primary feature allow-list.

| Method | Validation MAE | Validation RMSE | Test MAE | Test RMSE |
| --- | ---: | ---: | ---: | ---: |
| Frozen LightGBM reference | 738.480 | 1653.287 | 730.997 | 1630.175 |
| CatBoost | 736.622 | 1652.445 | 729.389 | 1628.720 |
| XGBoost | 818.122 | 1604.967 | 814.196 | 1581.137 |

All errors are EUR. CatBoost completed 1,500 iterations and took approximately
65.85 seconds in the handover environment. XGBoost stopped at iteration 646 and
took approximately 11.66 seconds.

## Interpretation

- CatBoost produced a descriptive test MAE 1.61 EUR lower than the frozen
  LightGBM reference. This small difference is not treated as a confirmed
  improvement because the test period was reused.
- XGBoost produced lower test RMSE, which indicates fewer very large squared
  errors in this run, but its higher MAE means larger typical absolute errors.
- The primary LightGBM model remains the selected deployment candidate.
- Additional experiments should be reported as sensitivity evidence, not as a
  reason to reopen model selection.

## Reproducibility

Training scripts:

- `experiments/catboost/src/train.py`
- `experiments/xgboost/src/train.py`

Small aggregate metrics and feature-importance files are tracked. Local model
binaries and row-level prediction exports are intentionally Git-ignored because
they can be regenerated from the frozen feature table.
