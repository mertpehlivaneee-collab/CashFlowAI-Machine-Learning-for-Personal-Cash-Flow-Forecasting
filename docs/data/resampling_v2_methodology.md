# Resampling V2 Methodology

## Status

This is the official preprocessing methodology for CashFlowAI as of Stage 04G.
It supersedes the earlier sample constructed from transaction-count tertiles and
activity bands. The earlier methodology is retained as historical evidence.

Model training and model evaluation were not part of preprocessing.

## Research question

How accurately can machine-learning models forecast the next week's net
bank-transaction cash flow for individual banking customers compared with
simple forecasting methods?

## Prediction target

For customer `i` and complete week `t`:

```text
weekly_credit_eur[i,t] =
    sum(amount_eur where dc_indicator = "C")

weekly_debit_eur[i,t] =
    sum(amount_eur where dc_indicator = "D")

weekly_net_eur[i,t] =
    weekly_credit_eur[i,t] - weekly_debit_eur[i,t]

target_net_eur[i,t] =
    weekly_net_eur[i,t+1]
```

The target is one week ahead. It is not an account balance and is not a full
accounting cash-flow statement.

## Source data

The LabX synthetic banking export contains:

- 200,000 Private customers
- 120,926,662 transaction rows before filtering
- 120,218,615 transactions in the 104 complete weeks
- 708,047 transactions in the excluded 2025-12-29 to 2025-12-31 tail

Required model source tables are `customers.parquet` and
`transactions.parquet`. Other product and balance tables remain outside the
initial model because their historical availability cannot be established
without additional assumptions.

## Calendar

- Study start: 2024-01-01
- Complete-week end: 2025-12-28
- End-exclusive filter: 2025-12-29
- Number of complete weeks: 104
- Week boundary: Monday through Sunday
- Week indices: 0 through 103

Dates before the study window and the final partial tail are excluded.

## Eligibility

A customer is eligible only when:

- Customer segment is exactly `Private`.
- At least 50 complete-window transactions are present.
- At least 26 complete weeks contain activity.
- Observed first-to-last transaction history is at least 180 calendar days.
- The customer is active in both 2024 and 2025.

The eligible count is **189,608**.

## Resampling measures

### Monetary-volume measure

```text
total_monetary_volume_eur =
    total_credit_eur + total_debit_eur
```

Both components are sums of unrounded positive `amount_eur` values. Net cash
flow is not used for stratification.

### Observed-week frequency measure

```text
observed_week_count =
    104 - first_observed_week_index

transactions_per_observed_week =
    transaction_count / observed_week_count
```

`first_observed_week_index` is zero-based. Zero-transaction weeks after first
observation remain in the denominator. Active-week count is a separate
diagnostic and is not used as the denominator.

### Numerical stability

The full-population scan is streaming. It writes no per-transaction cache.
Weekly partial sums are combined using compensated summation. The audit
tolerance is `1e-8` EUR or `1e-12` times aggregate magnitude, whichever is
larger.

## Tertile construction

Thresholds are derived from all 189,608 eligible customers.

The first threshold is the smallest observed value whose cumulative frequency
reaches or exceeds one third of the population. The second threshold is the
corresponding value for two thirds. Equal values are never split across tiers.

Boundary rule:

- Low: `value <= first_threshold`
- Medium: `first_threshold < value <= second_threshold`
- High: `value > second_threshold`

Monetary thresholds:

- First threshold: **92,306.13 EUR**
- Second threshold: **130,731.76000000001 EUR**
- Counts: low **63,203**, medium **63,203**, high **63,202**

Frequency thresholds:

- First threshold: **4.663461538461538**
- Second threshold: **7.221153846153846**
- Counts: low **63,233**, medium **63,221**, high **63,154**

## Nine population groups

| Monetary tier | Frequency tier | Population |
| --- | --- | ---: |
| Low | Low | 38,397 |
| Low | Medium | 18,093 |
| Low | High | 6,713 |
| Medium | Low | 16,698 |
| Medium | Medium | 26,876 |
| Medium | High | 19,629 |
| High | Low | 8,138 |
| High | Medium | 18,252 |
| High | High | 36,812 |

Every group contains more than 6,700 eligible customers.

## Customer sample

The sample contains exactly 5,000 customers. Cell quotas use proportional
Hamilton largest-remainder allocation with the full population as the base.

| Group | Sample |
| --- | ---: |
| Low / Low | 1,012 |
| Low / Medium | 477 |
| Low / High | 177 |
| Medium / Low | 440 |
| Medium / Medium | 709 |
| Medium / High | 518 |
| High / Low | 215 |
| High / Medium | 481 |
| High / High | 971 |

Within each group, customers are ordered by:

```text
SHA-256("202401|sample|" + client_id)
```

UTF-8 customer ID is the deterministic tie-breaker. The first quota-ranked
customers are selected.

## Customer-disjoint split

The split contains:

- Train: 3,500
- Validation: 750
- Test: 750

The constrained allocation preserves exact cell sums and global split totals
while minimizing squared deviation from each cell's 70/15/15 target.

Customers within each cell are ordered by:

```text
SHA-256("202401|partition|" + client_id)
```

and assigned in train, validation, test order. Every customer occurs in
exactly one partition.

Customer-disjoint evaluation tests generalization to unseen customers. It
does not test future-year generalization.

## Extraction

The corrected V2 extraction:

- Uses all 3,122,607 in-window transactions for the 5,000 sampled customers.
- Preserves all 20 original source columns.
- Preserves column order, Arrow types, nullability, physical Parquet types and
  converted/logical metadata.
- Preserves source row order and values.
- Retains repeated transaction IDs.
- Performs no ID-only or full-row deduplication.

There are 19 repeated IDs, 49 associated rows and 30 extra occurrences. None
of the repeated groups is an exact duplicate full row.

## Customer-week panel

The panel contains one row for each complete week from a customer's first
observed week through week 103.

- Panel rows: 509,855
- Active weeks: 496,525
- Zero-activity weeks after first observation: 13,330

Weeks before a customer's first transaction are absent. After first
observation, missing transaction weeks are explicit zero-flow observations.

Panel fields include weekly credits, debits, net flow, transaction counts,
active days and repeated-ID diagnostics.

## Eight-week history and feature origins

Eight complete weeks are required before the first feature origin.

For first observed customer week `F`:

```text
first_origin = F + 7
last_origin = 102
target_week = origin_week + 1
```

The feature dataset contains 469,855 rows:

- Train: 328,369
- Validation: 70,609
- Test: 70,877

## Approved predictors

The exact 18 approved predictors are:

1. `lag_1_net_eur`
2. `lag_2_net_eur`
3. `lag_4_net_eur`
4. `lag_8_net_eur`
5. `rolling_2_mean_eur`
6. `rolling_4_mean_eur`
7. `rolling_8_mean_eur`
8. `rolling_8_std_eur`
9. `credit_sum_2_eur`
10. `credit_sum_4_eur`
11. `debit_sum_2_eur`
12. `debit_sum_4_eur`
13. `active_day_count_2w`
14. `active_week_count_8w`
15. `origin_week_of_year`
16. `origin_month`
17. `target_week_of_year`
18. `target_month`

The rolling standard deviation is population standard deviation (`ddof=0`).
All financial windows end at the origin week.

Forbidden predictors:

- Customer ID
- Split label
- Stratum or sampling tier
- Full-history monetary volume
- Full-history transaction frequency
- Target-week credits, debits or net flow
- Any transaction value after origin week `t`

Target calendar fields are permitted because future calendar dates are known in
advance.

## Leakage controls

- Features use only weeks up to and including origin week `t`.
- The target uses week `t + 1`.
- Scaling, imputation and model selection must use training customers only.
- Customer-level splits are disjoint.
- The independent audit recomputed every feature row with a separate
  implementation.
- Counterfactual future-value tests pass at origins 7, 20, 50, 80 and 100.

## Independent review history

1. Stage 04F audited the original V2 artifacts and found that the transaction
   extract retained only 8 of the 20 source columns.
2. Stage 04F-H rebuilt the artifact with all 20 columns and exact Parquet
   schema metadata.
3. A second strict check found missing legacy `INT_64` metadata on three
   integer fields.
4. The final writer now preserves raw Parquet physical and converted/logical
   schema metadata.
5. The full test suite and independent source-to-output row comparison pass.

The historical audit and correction reports remain available.

## Official model inputs

- `data/interim/resampling_v2/forecasting_features.parquet`
- `data/interim/resampling_v2/split_manifest.parquet`

The feature file contains targets and identifiers as documented metadata. Model
code must select only the approved predictor list.

## Current output fingerprints

| Output | SHA-256 |
| --- | --- |
| `sampled_transactions.parquet` | `af57ff6293ebeccd8a176d939e5ecab7a637f069fa6da199d73fe4b181d7a40a` |
| `sampled_customers.parquet` | `915dac605617ed7fdb8415419ef24bc39d68df2bf95df543fe2ca0765345a774` |
| `customer_week_panel.parquet` | `f91c25fc7a3a34ffba0fe22e51f0f50a386dd8591d2eb49b4f772d5f89b4a9bc` |
| `forecasting_features.parquet` | `bffa3941fcf54fe3688d5d9016c612f56d0da36fe46fbc9c38832031d63bddc7` |

## Limitations

- The dataset is synthetic.
- The study uses a fixed 5,000-customer sample.
- Sampling measures are retrospective and cannot be future predictors.
- Customer-disjoint evaluation is not a future-year holdout.
- The target excludes account balances and other accounting information.
- The final partial 2025 week is excluded.
