# CashFlowAI Model Optimization Summary

## Result

- Selected validation candidate: **lgb_calibrated_raw**
- Validation MAE: **738.480077 EUR**
- Validation RMSE: **1653.287093 EUR**
- Test MAE: **730.996528 EUR**
- Test RMSE: **1630.174774 EUR**
- Optimized negative-cash-flow alert threshold: **318.832213 EUR**
- 90% residual interval coverage on validation: **0.9036**

## Experiment scope

- Optuna trials: 64
- Completed trials: 24
- Objectives: regression, regression_l1, huber, fair
- Grouped CV folds: 5 for final objective candidates
- Test set used only after selection freeze: Yes

## Important limitations

- The data are synthetic.
- Evaluation is customer-disjoint, not future-year.
- Sampling and eligibility are retrospective.
- Residual intervals target 90% coverage but do not carry an independent-observation guarantee.
- Negative net cash flow is not an account-balance or overdraft measure.
