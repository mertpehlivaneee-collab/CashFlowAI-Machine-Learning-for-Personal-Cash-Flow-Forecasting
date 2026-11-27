# Viva Question and Answer Guide

## Why change from SME to personal cash flow?

The export has no authoritative SME labels; it contains Private customers. The
team changed scope from observed evidence rather than inventing labels.

## Why LabX?

It provides a large synthetic transaction table with customer references,
dates, EUR amounts and credit/debit direction.

## Why 5,000 customers?

It provides a bounded, reproducible sample from 189,608 eligible customers
while preserving the nine stratified groups.

## Why volume x frequency?

It captures both monetary intensity and activity regularity without using the
prediction target.

## Why LightGBM?

It is an efficient tabular gradient-boosting model with nonlinear interactions
and local CPU support.

## How was leakage prevented?

Past-only features, a one-week target, customer-disjoint partitions, a
validation-only model-selection protocol and a frozen test unlock were used.

## Did it beat baselines?

Yes on measured synthetic test MAE: selected LightGBM 730.997 EUR versus
the strongest validation-selected baseline (zero forecast) 889.070 EUR.
Selected-model RMSE is 1630.175 EUR versus 1865.357 EUR for the zero baseline.
Other baseline comparisons and subgroup limitations must also be discussed.

## What does SHAP mean?

It explains model associations for this dataset, not causal financial effects.

## Does this prove real-world usefulness?

No. The data are synthetic and customer-disjoint evaluation is not a
future-year or production validation.
