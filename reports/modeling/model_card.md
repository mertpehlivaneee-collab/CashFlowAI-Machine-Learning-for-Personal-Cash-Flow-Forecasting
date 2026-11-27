# CashFlowAI LightGBM Model Card

## Intended use

Research demonstration of one-week-ahead personal transaction cash-flow
forecasting on synthetic banking data.

## Model

- Selected deployment candidate: `lgb_calibrated_raw`
- Primary ML reference: 18-feature tuned global LightGBM
- Training split: 3,500 customers / 328,369 rows
- Validation split: 750 customers / 70,609 rows
- Test split: 750 customers / 70,877 rows
- Target: next-week net bank-transaction cash flow in EUR

## Metrics

- Validation MAE: 738.480077 EUR
- Validation RMSE: 1653.287093 EUR
- Test MAE: 730.996528 EUR
- Test RMSE: 1630.174774 EUR

## Limitations

Synthetic data; customer-disjoint rather than future-year evaluation;
retrospective sampling; no account balances; no credit, lending or advisory use.
