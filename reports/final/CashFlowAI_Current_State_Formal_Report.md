
# 1. Executive summary

CashFlowAI forecasts the next week's net personal bank-transaction cash flow in
EUR. Net cash flow is defined as weekly credits minus weekly debits. The target
is not account balance, credit risk, a full accounting statement or financial
advice.

The primary deployment model remains the frozen full 18-feature LightGBM
reference. On the untouched test customers it achieved:

- Test MAE: **730.997 EUR**
- Test RMSE: **1,630.175 EUR**
- Test rows: **70,877**
- Test customers: **750**

The strongest validation-selected simple baseline was the zero forecast, with
test MAE **889.070 EUR** and RMSE
**1,865.357 EUR**. The selected model reduces descriptive test
MAE against that baseline by approximately **17.78%**.

At the time of this report the complete automated suite passes **139 passed**,
the optimized model audit is **PASS**, and the Git working tree is clean.

IMAGE::reports/figures/dashboard/overview_current.png::Figure 1. Current Streamlit overview generated from the final saved metrics and predictions.

# 2. Research scope and responsible interpretation

The research question asks how accurately machine-learning models can forecast
the next week's net bank-transaction cash flow for individual banking customers
compared with simple forecasting methods.

The evaluation is customer-disjoint. Training, validation and test customers do
not overlap. This measures transfer to previously unseen customers within the
2024-2025 observation period. It does not establish future-year generalization.
The dataset is synthetic, and the sample and eligibility rules are retrospective.

A negative forecast means predicted debits exceed predicted credits. It does not
prove insufficient account balance, overdraft, financial distress or
creditworthiness.

# 3. Data and preprocessing

| Item | Verified value |
| --- | ---: |
| Source customer rows | 200,000 |
| Source transaction rows | 120,926,662 |
| Eligible Private customers | 189,608 |
| Fixed sampled customers | 5,000 |
| Extracted sampled transactions | 3,122,607 |
| Complete modelling weeks | 104 |
| Weekly panel rows | 509,855 |
| Explicit zero-activity weeks | 13,330 |
| Forecasting rows | 469,855 |
| Approved primary predictors | 18 |

The V2 sample uses monetary volume tertiles crossed with observed-week
transaction-frequency tertiles, producing nine sampling strata. Customers are
selected deterministically with seed `202401`.

The frozen customer split is:

| Split | Customers | Forecast rows |
| --- | ---: | ---: |
| Train | 3,500 | 328,369 |
| Validation | 750 | 70,609 |
| Test | 750 | 70,877 |

The upstream V2 fingerprints remain:

- Transactions: `af57ff6293ebeccd8a176d939e5ecab7a637f069fa6da199d73fe4b181d7a40a`
- Weekly panel: `f91c25fc7a3a34ffba0fe22e51f0f50a386dd8591d2eb49b4f772d5f89b4a9bc`
- Forecasting features: `bffa3941fcf54fe3688d5d9016c612f56d0da36fe46fbc9c38832031d63bddc7`

# 4. Target, features and leakage controls

For forecast origin week `t`:

```text
weekly_net_eur = weekly_credit_eur - weekly_debit_eur
target_net_eur = weekly_net_eur[t + 1]
```

The primary allow-list contains lagged net cash flow, rolling means and
volatility, credit and debit sums, activity counts and known calendar fields.
Customer identifiers, split labels, sampling strata, full-history sampling
attributes and target values are excluded from predictors.

Leakage controls include:

- Past-only lag and rolling calculations.
- Strict one-week-ahead target alignment.
- Customer-disjoint train, validation and test partitions.
- No calibration or threshold fitting on test targets.
- A frozen model-selection decision and test-unlock checkpoint.
- Independent recomputation of assertions and metrics.

A post-test metadata-only repair to `model_selection_decision.json` is
disclosed. The repair completed parameter, iteration and model-path metadata.
The selected candidate, model file, predictions and test metrics did not change.
Because the edit occurred after test evaluation, the ordering limitation is
reported rather than hidden.

# 5. Complete model comparison

| Candidate | Validation MAE | Test MAE | Test RMSE | Test signed error |
| --- | ---: | ---: | ---: | ---: |
| `ensemble_lgb_baseline` | 738.480 | 730.996 | 1,630.180 | 279.568 |
| `lgb_calibrated_raw` | 738.480 | 730.997 | 1,630.175 | 279.537 |
| `lgb_untuned_reference` | 820.990 | 816.443 | 1,583.480 | 0.766 |
| `baseline_zero` | 883.966 | 889.070 | 1,865.357 | 441.189 |
| `ridge_linear` | 954.995 | 954.908 | 1,701.072 | 1.602 |
| `baseline_rolling_8` | 1,119.736 | 1,130.410 | 1,881.151 | -0.641 |
| `baseline_rolling_4` | 1,156.661 | 1,166.334 | 1,949.593 | -3.176 |
| `baseline_rolling_2` | 1,360.862 | 1,378.658 | 2,278.266 | -0.995 |
| `baseline_persistence` | 1,484.417 | 1,494.896 | 2,629.026 | -1.078 |

All errors are EUR. Lower MAE and RMSE are better. Signed error is prediction
minus actual; the positive selected-model value means average overprediction,
not that high error is harmless.

IMAGE::reports/figures/modeling/validation_model_comparison.png::Figure 2. Validation MAE comparison used for model selection.

IMAGE::reports/figures/modeling/test_model_comparison.png::Figure 3. Final test MAE comparison on identical test rows.

# 6. Optimization and model selection

The optimization study contains 64 Optuna trials across squared-error,
absolute-error, Huber and Fair objectives; 24 completed and 40 were pruned.
Grouped cross-validation means were:

| Objective | Grouped-CV mean MAE |
| --- | ---: |
| Absolute error (`regression_l1`) | 751.249 EUR |
| Fair | 765.742 EUR |
| Squared error (`regression`) | 851.126 EUR |
| Huber | 1,065.231 EUR |

The selected candidate is `lgb_calibrated_raw`. Its frozen LightGBM configuration uses:

- Best iteration: 999
- Learning rate: 0.056339
- Leaves: 26
- Maximum depth: 7
- Minimum child samples: 43
- Feature fraction: 0.75
- Bagging fraction: 0.90
- Objective: `regression_l1`

The candidate selection criterion was validation MAE with a 0.1% practical tie
tolerance, followed by validation RMSE, simplicity, runtime and deterministic
name ordering.

# 7. Error analysis and uncertainty

IMAGE::reports/figures/modeling/actual_vs_predicted.png::Figure 4. Actual versus predicted next-week net cash flow.

IMAGE::reports/figures/modeling/residual_distribution.png::Figure 5. Prediction residual distribution.

IMAGE::reports/figures/modeling/customer_mae_distribution.png::Figure 6. Distribution of per-customer MAE.

IMAGE::reports/figures/modeling/representative_customer_forecasts.png::Figure 7. Deterministically selected representative customer forecasts, including difficult cases.

Customer-cluster bootstrap estimates with fixed seed `202401` and 300
repetitions:

- Selected-model MAE 95% interval: **702.789 to 755.475 EUR**
- Paired MAE difference versus rolling-8: **-425.463 to -371.890 EUR**

The frozen 90% residual interval achieved **90.54% descriptive test coverage**.
The optional negative-cash-flow alert threshold was **318.832 EUR**. Its
validation F1 was **0.794**. Test alert F1 was **0.798**, with precision
**0.697** and recall **0.932**. The alert threshold is separate from regression
optimization and is not a distress classifier.

# 8. Explainability

IMAGE::reports/figures/modeling/feature_importance_gain.png::Figure 8. LightGBM feature importance measured by gain.

IMAGE::reports/figures/modeling/shap_summary.png::Figure 9. SHAP summary on a bounded deterministic sample.

SHAP additivity passed with a maximum error of `4.09e-11` against tolerance
`1e-6`. SHAP values describe model associations in this synthetic dataset; they
do not establish causal effects.

# 9. Dashboard and reproducibility

The application provides Overview, Customer Forecast, Model Performance, Model
Explainability, About and Methodology and Upload Transactions pages. The first
five pages use the frozen LightGBM artefacts. Upload Transactions is an
experimental extension documented separately.

The dashboard does not retrain at launch and does not require the original
3.35 GB archive. It reads saved predictions, model configuration and manifests.

Reproduction commands:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -B scripts\run_model_audit.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

# 10. Verification and quality status

- Full test suite: **139 passed**
- Dependency check: **PASS**
- Infrastructure checks: **PASS**
- Independent metric recomputation: maximum difference **0.0 EUR**
- Prediction rows per candidate: **70,877**
- Customer-disjoint split: **PASS**
- V2 fingerprints: **PASS**
- Git branch: `main`
- Verified synchronized commit: `cabbb75`
- Raw dataset or virtual environment in Git: **no**

# 11. Limitations

- The data are synthetic.
- Customer-disjoint testing is not future-year testing.
- Retrospective eligibility and sampling constrain representativeness.
- Extreme cash-flow values and sparse histories remain difficult.
- Prediction intervals are residual-based and not guarantee intervals.
- The model estimates transaction cash flow, not account balance.
- The project must not be used for credit, lending or financial-advice decisions.

Academic approval of the scope amendment, contribution percentages, team
number, personal reflections, final rehearsal, Moodle submission and viva
attendance remain human responsibilities.

# 12. Conclusion

The technical pipeline is complete, reproducible and tested. The selected
LightGBM model improves measured test MAE over the strongest validation-selected
simple baseline while retaining documented limitations and honest uncertainty.
The result supports technical viability in the synthetic academic setting, not
real-world financial reliability.
