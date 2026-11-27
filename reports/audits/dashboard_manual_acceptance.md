# Dashboard Manual Acceptance Checklist

These scenarios were generated from the verified saved test predictions. The
manual review has not been completed by the team; no human result is asserted.

### Negative observed target

- Pseudonym: `Customer 0669`
- Forecast origin: 2024-02-19 to 2024-02-25
- Target week: 2024-02-26 to 2024-03-03
- Actual net cash flow: -118.68 EUR
- Selected prediction: -58.41 EUR
- Absolute error: 60.27 EUR
- Expected alert status: ALERT
- Expected interval: -1180.33 to 2770.19 EUR
- Tester: ____________________  Date: ____________  Result: PASS / FAIL

### Zero observed target

- Pseudonym: `Customer 0672`
- Forecast origin: 2024-02-19 to 2024-02-25
- Target week: 2024-02-26 to 2024-03-03
- Actual net cash flow: 0.00 EUR
- Selected prediction: -20.95 EUR
- Absolute error: 20.95 EUR
- Expected alert status: ALERT
- Expected interval: -1142.88 to 2807.64 EUR
- Tester: ____________________  Date: ____________  Result: PASS / FAIL

### Positive observed target

- Pseudonym: `Customer 0001`
- Forecast origin: 2024-02-19 to 2024-02-25
- Target week: 2024-02-26 to 2024-03-03
- Actual net cash flow: 530.85 EUR
- Selected prediction: 996.65 EUR
- Absolute error: 465.80 EUR
- Expected alert status: NO ALERT
- Expected interval: -125.27 to 3825.25 EUR
- Tester: ____________________  Date: ____________  Result: PASS / FAIL

### High-error forecast

- Pseudonym: `Customer 0312`
- Forecast origin: 2024-12-02 to 2024-12-08
- Target week: 2024-12-09 to 2024-12-15
- Actual net cash flow: 44831.92 EUR
- Selected prediction: -74.18 EUR
- Absolute error: 44906.10 EUR
- Expected alert status: ALERT
- Expected interval: -1196.11 to 2754.41 EUR
- Tester: ____________________  Date: ____________  Result: PASS / FAIL


## General checks

- [ ] Overview metrics equal `reports/modeling/test_metrics.csv`.
- [ ] Customer page separates origin, target and historical observations.
- [ ] Performance filters recompute only descriptive subset metrics.
- [ ] Explainability images and SHAP values load.
- [ ] Missing artifact errors are actionable.
- [ ] Synthetic-data disclaimer is visible.
