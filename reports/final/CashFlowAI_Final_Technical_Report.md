# CashFlowAI: Machine Learning for Personal Cash-Flow Forecasting

## Executive summary

This project tests whether a global machine-learning model can forecast the
next week's net bank-transaction cash flow for individual synthetic banking
customers. The selected full 18-feature LightGBM model achieved a test MAE of
**731.00 EUR** and RMSE of **1630.17 EUR**
across **70,877** rows and **750**
customers. The strongest validation-selected simple baseline (zero forecast)
achieved test MAE **889.07 EUR**. The measured MAE
improvement against that baseline is
**17.78%**.

## 1. Problem and motivation

Income and bills arrive at different times. A short-term weekly cash-flow
forecast may help a person anticipate a low-flow week. This project measures
bank-transaction cash flow only; it does not infer account balance or credit
risk.

## 2. Research question

How accurately can machine-learning models forecast the next week's net
bank-transaction cash flow for individual banking customers compared with
simple forecasting methods?

## 3. Scope

In scope:

- Next-week net transaction cash flow in EUR
- Synthetic Private-customer transactions
- Customer-disjoint training, validation and test evaluation
- Global LightGBM and simple deterministic baselines

Out of scope:

- Accounting cash-flow statements
- Account-balance prediction
- Credit scoring or lending decisions
- Live banking or financial advice
- Causal interpretation of feature effects

## 4. Data and preprocessing

The LabX export contains 200,000 Private customers and 120,926,662 source
transactions. The V2 methodology filtered 104 complete weeks from 2024-01-01
through 2025-12-28, produced 189,608 eligible customers, selected a
monetary-volume-by-frequency stratified sample of 5,000, and froze a
3,500/750/750 customer-disjoint split.

Final preprocessing counts:

| Item | Count |
| --- | ---: |
| Sample transactions | 3,122,607 |
| Weekly panel rows | 509,855 |
| Zero-activity weeks | 13,330 |
| Forecast rows | 469,855 |
| Approved predictors | 18 |

The transaction artifact preserves all 20 source columns and was independently
compared row by row against the source filter.

## 5. Target and features

```text
target_net_eur = credits[t+1] - debits[t+1]
```

The 18 predictors describe lagged net flow, rolling means and variability,
credit/debit sums, activity and known calendar fields. Customer IDs, split
labels, sampling strata, full-history sampling measures and target financial
values are excluded from predictors.

## 6. Baselines

The project implements zero, persistence and four-week rolling-mean baselines,
plus two- and eight-week rolling variants. Baseline predictions are calculated
from approved historical features only.

## 7. Optimization

A persistent Optuna study evaluated 64 trials across squared-error,
absolute-error, Huber and Fair objectives. Broad search used two
customer-grouped folds; the best candidate for each objective was evaluated on
the full five-fold customer-grouped protocol. Test data remained unopened until
the model-selection file and test-unlock checkpoint were written.

## 8. Validation selection

| Candidate | MAE | RMSE | Features |
| --- | ---: | ---: | ---: |
| `ensemble_lgb_baseline` | 738.480 | 1653.292 | 18 |
| `lgb_calibrated_additive_median` | 738.480 | 1653.292 | 18 |
| `lgb_calibrated_raw` | 738.480 | 1653.287 | 18 |
| `lgb_full18_tuned` | 738.480 | 1653.287 | 18 |
| `lgb_objective_regression_l1` | 738.480 | 1653.287 | 18 |
| `lgb_no_credit_debit_tuned` | 743.077 | 1658.973 | 14 |
| `lgb_objective_fair` | 750.865 | 1670.247 | 18 |
| `lgb_no_calendar_tuned` | 804.824 | 1742.696 | 14 |
| `lgb_lags_and_rolling_tuned` | 820.944 | 1761.927 | 8 |
| `lgb_untuned_reference` | 820.990 | 1609.027 | 18 |
| `lgb_calibrated_linear` | 821.090 | 1630.530 | 18 |
| `lgb_calibrated_additive_mean` | 827.349 | 1631.010 | 18 |

The selected validation candidate is **`lgb_calibrated_raw`**. It is the uncalibrated
full 18-feature tuned LightGBM reference; the raw calibration label represents
no numerical transformation.

## 9. Test results

| Candidate | MAE (EUR) | RMSE (EUR) | Mean signed error |
| --- | ---: | ---: | ---: |
| `ensemble_lgb_baseline` | 730.996 | 1630.180 | 279.568 |
| `lgb_calibrated_raw` | 730.997 | 1630.175 | 279.537 |
| `lgb_untuned_reference` | 816.443 | 1583.480 | 0.766 |
| `baseline_zero` | 889.070 | 1865.357 | 441.189 |
| `ridge_linear` | 954.908 | 1701.072 | 1.602 |
| `baseline_rolling_8` | 1130.410 | 1881.151 | -0.641 |
| `baseline_rolling_4` | 1166.334 | 1949.593 | -3.176 |
| `baseline_rolling_2` | 1378.658 | 2278.266 | -0.995 |
| `baseline_persistence` | 1494.896 | 2629.026 | -1.078 |

The ensemble candidate is lower by only **0.000148 EUR**
on test MAE than the selected standalone model. It was not selected because
validation evidence did not justify the extra complexity.

## 10. Error analysis

Customer-cluster bootstrap selected-MAE 95% interval:
**[702.7888775778194, 755.4749111064916]**.
The paired MAE difference versus rolling-8 interval:
**[-425.4632508756492, -371.8896964019812]**.

| Dimension | Value | Rows | MAE | RMSE |
| --- | --- | ---: | ---: | ---: |
| `activity_band` | `full` | 28224 | 801.137 | 1705.161 |
| `activity_band` | `near_full` | 30672 | 714.268 | 1604.273 |
| `activity_band` | `partial` | 11981 | 608.590 | 1510.885 |
| `frequency_tier` | `high` | 23765 | 817.237 | 1695.008 |
| `frequency_tier` | `low` | 23344 | 642.525 | 1585.648 |
| `frequency_tier` | `medium` | 23768 | 731.661 | 1607.031 |
| `monetary_tier` | `high` | 23871 | 1026.107 | 2131.093 |
| `monetary_tier` | `low` | 23173 | 474.397 | 1111.379 |
| `monetary_tier` | `medium` | 23833 | 684.909 | 1467.412 |
| `stratum` | `high|high` | 13898 | 989.422 | 1969.188 |
| `stratum` | `high|low` | 3068 | 1226.615 | 2752.140 |
| `stratum` | `high|medium` | 6905 | 1010.858 | 2128.436 |
| `stratum` | `low|high` | 2443 | 386.176 | 868.843 |
| `stratum` | `low|low` | 13994 | 481.002 | 1171.607 |
| `stratum` | `low|medium` | 6736 | 492.670 | 1060.044 |
| `stratum` | `medium|high` | 7424 | 636.748 | 1299.745 |
| `stratum` | `medium|low` | 6282 | 717.080 | 1608.163 |
| `stratum` | `medium|medium` | 10127 | 700.259 | 1491.608 |
| `target_sign` | `negative` | 42972 | 352.606 | 621.429 |
| `target_sign` | `positive` | 26102 | 1392.407 | 2562.943 |
| `target_sign` | `zero` | 1803 | 174.197 | 410.087 |
| `target_year` | `2024` | 32639 | 746.864 | 1668.164 |
| `target_year` | `2025` | 38238 | 717.453 | 1597.033 |

Subgroup results are descriptive. They do not establish causal effects.

## 11. Explainability

LightGBM gain and split importance are saved. SHAP TreeExplainer was run on a
deterministic 500-row sample. Maximum SHAP additivity error was
`4.093e-11`,
within the documented `1e-6` tolerance.

SHAP associations are not causal effects and are specific to this synthetic
model.

## 12. Dashboard

The Streamlit dashboard contains Overview, Customer Forecast, Model
Performance, Model Explainability, and About/Methodology pages. It reads the
verified deployment manifest, saved predictions and reference panel. It does
not retrain a model or require the raw 3.35 GB transaction source.

## 13. Testing and reproducibility

The pipeline has automated tests for preprocessing, model contracts, metrics,
baseline correctness, grouped folds, LightGBM prediction, dashboard data and
Streamlit startup. Exact versions and runtimes are stored in
`artifacts/modeling/manifests/environment.json`.

The test-unlock checkpoint and post-test metadata repair are documented
separately. `model_selection_decision.json` was edited after the unlock to
complete hyperparameter, best-iteration and model-path metadata. The selected
candidate, model fingerprint, predictions and test results did not change. The
original and current selection-file hashes are recorded in
`artifacts/modeling/manifests/test_unlock_metadata_repair.json`; because the
edit occurred after test evaluation, the audit discloses the timing limitation
instead of treating the current file alone as proof of ordering.

## 14. Ethical, social, legal and economic considerations

The data are synthetic. The project should be useful for demonstrating
forecasting methods, not for real financial decisions. It minimizes data use,
does not display account numbers, and makes no legal or licensing claim about
the source data. Local CPU execution avoids API and cloud costs. Any future
real-world deployment would require consent, governance, security review,
accuracy monitoring and human oversight.

## 15. Limitations

- Customer-disjoint, not future-year, evaluation
- Retrospective eligibility and sample design
- Synthetic data
- Fixed 5,000-customer sample
- Transaction cash flow does not include account balance
- Extreme and sparse cash-flow weeks remain difficult
- Uncertainty intervals are residual-based, not guarantees

## 16. Conclusion

The global LightGBM approach materially improves measured MAE over simple
historical baselines on the untouched test customers. The result supports the
technical viability of the pipeline in this synthetic setting. It does not
establish real-world reliability or causal knowledge.

## References

- Ke, G. et al. (2017), LightGBM: A Highly Efficient Gradient Boosting
  Decision Tree, NeurIPS.
- Hyndman, R.J. and Athanasopoulos, G., Forecasting: Principles and Practice,
  https://otexts.com/fpp3/
- Lundberg, S.M. and Lee, S.-I. (2017), A Unified Approach to Interpreting
  Model Predictions, arXiv:1705.07874.
- LabX synthetic banking data source, https://synthetic.labx.ee/

## Human review items

Team number, contribution percentages, academic approval of the scope change,
official deadline confirmation, reflections, final rehearsal and Moodle upload
require team/module confirmation and are not asserted as completed.
