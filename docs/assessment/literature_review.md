# Literature and Context Review

## Scope of review

This review supports a student forecasting prototype. It does not claim a new
financial product or causal discovery.

## Time-series forecasting

Hyndman and Athanasopoulos provide a practical framework for forecasting,
baseline methods, rolling statistics and evaluation. Their *Forecasting:
Principles and Practice* resource is available at
https://otexts.com/fpp3/ (verified accessible 2026-11-27).

The project follows three principles from this literature:

- Establish simple baselines before using a complex model.
- Evaluate forecasting errors on held-out observations.
- Explain the difference between a statistical forecast and a causal claim.

## Global forecasting across customers

A global model pools observations from many customer histories while treating
each customer as a separate time series. This is useful for a large, sparse
customer panel because one shared model can learn patterns that would be
difficult to estimate for an individual customer with short history.

Customer-disjoint evaluation measures whether the learned relationship carries
to previously unseen customers. It does not establish future-period
generalization because training, validation and test customers overlap in time.

## Gradient boosting and LightGBM

Ke et al. (2017), “LightGBM: A Highly Efficient Gradient Boosting Decision
Tree,” NeurIPS, introduces histogram-based gradient boosting with leaf-wise tree
growth. It is suitable for tabular data and local CPU execution.

The project uses LightGBM as one global regression model and compares it with
deterministic historical baselines. It does not interpret feature importance as
a causal effect.

## Evaluation metrics

MAE is the primary metric because it is expressed in EUR and is less sensitive
to extreme errors than squared-error metrics. RMSE is reported as a secondary
metric because large errors receive substantially more weight.

## Explainability

Lundberg and Lee (2017), “A Unified Approach to Interpreting Model
Predictions,” arXiv:1705.07874, describes SHAP values. SHAP is used here only
for model-level and bounded local explanation on a deterministic sample.
Associations in synthetic data do not imply real-world causal effects.

## Synthetic-data limitation

The LabX synthetic banking source is documented at
https://synthetic.labx.ee/ (verified accessible 2026-11-27). Synthetic data
allow reproducible experimentation without using real personal financial
records, but their patterns may not match real customers.

## Relevant products and research gap

Consumer budgeting applications commonly show historical spending and
category summaries. Academic forecasting research often evaluates aggregate
series rather than a global personal cash-flow panel. This project focuses on a
narrow question: predicting one customer's next-week net transaction cash flow
from past weekly history and comparing that prediction with simple baselines.

The project does not claim that this combination is globally novel. Its value
is the reproducible academic evaluation, privacy-aware data handling and an
explainable demonstration dashboard.

## References requiring final student checking

The student team should check the final reference style against the school’s
required referencing convention before Moodle submission. No citation is
invented in this document.
