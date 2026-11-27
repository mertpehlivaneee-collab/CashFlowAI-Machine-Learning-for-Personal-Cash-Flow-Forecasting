# Speaker Notes and 15-Minute Plan

## Slide 1: CashFlowAI

Machine Learning for Personal Cash-Flow Forecasting
Mekha Molly Raju | Mert Pehlivan | Rahul Ravi

## Slide 2: Problem and motivation

Weekly income and spending can be uneven.
Forecast next-week net bank-transaction cash flow to demonstrate a responsible forecasting workflow.

## Slide 3: Research question and scope

How accurately can ML forecast next-week personal net cash flow?
Transaction flow only; no balance, credit or advice claims.

## Slide 4: Dataset

Synthetic LabX export
200,000 Private customers
120,926,662 source transactions
104 complete weeks

## Slide 5: V2 sample and split

189,608 eligible customers
5,000 sampled by money volume x frequency
3,500 train / 750 validation / 750 test
No customer overlap

## Slide 6: Weekly target

Credit sum minus debit sum
One-week-ahead target
Eight-week history
18 approved predictors

## Slide 7: Architecture

Raw Parquet -> verified V2 preprocessing -> global feature table -> baselines and LightGBM -> saved evaluation -> Streamlit dashboard

## Slide 8: Forecasting methods

Zero, persistence, rolling-2/4/8 baselines
Global LightGBM
64 Optuna trials
Grouped customer CV

## Slide 9: Actual test comparison

Selected LightGBM MAE: 731.00 EUR
RMSE: 1630.17 EUR
Strongest validation baseline (zero): 889.07 EUR
Improvement: 17.78%

## Slide 10: Error and uncertainty

MAE remains uneven across customers.
Customer-grouped uncertainty intervals show overlap with strong benchmarks.
Results are synthetic and retrospective.

## Slide 11: Explainability

Lag and rolling flow features dominate the selected model.
SHAP is descriptive, not causal.
Alert threshold is separate from regression.

## Slide 12: Dashboard

Overview
Customer retrospective forecast
Performance filters
Explainability
Methodology and limitations

## Slide 13: Team process and responsibilities

Preprocessing and data quality
Forecasting and evaluation
Dashboard and portfolio
Final contribution percentages require team confirmation.

## Slide 14: Conclusions and limitations

The pipeline is reproducible and tested.
LightGBM improves MAE on held-out synthetic customers.
Future-year and real-world claims are not supported.

## Timed plan

- Mekha: 5 minutes
- Mert: 5 minutes
- Rahul: 5 minutes
