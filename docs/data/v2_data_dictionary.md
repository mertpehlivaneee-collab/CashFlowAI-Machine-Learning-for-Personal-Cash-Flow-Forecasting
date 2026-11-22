# V2 Data Dictionary

This dictionary describes the official resampling V2 preprocessing outputs.
Customer-level files remain local and Git-ignored.

## `eligible_customer_profile.parquet`

Grain: one row per eligible customer.

| Field | Type | Nullable | Meaning |
| --- | --- | --- | --- |
| `client_id` | string | No | Internal customer key |
| `segment` | string | No | Customer segment; all rows are Private |
| `source_profile_transaction_count` | int64 | No | Count from the earlier validated profile |
| `transaction_count` | int64 | No | Recomputed complete-window count |
| `active_week_count` | int16 | No | Weeks containing at least one transaction |
| `first_observed_week_index` | int16 | No | First observed week, 0-103 |
| `first_transaction_date` | date32 | No | Exact first transaction date |
| `observed_week_count` | int16 | No | `104 - first_observed_week_index` |
| `transactions_per_observed_week` | double | No | Sampling frequency measure |
| `total_credit_eur` | double | No | Positive credit sum |
| `total_debit_eur` | double | No | Positive debit sum |
| `total_monetary_volume_eur` | double | No | Credits plus debits |
| `monetary_tier` | string | No | `low`, `medium` or `high` |
| `frequency_tier` | string | No | `low`, `medium` or `high` |
| `stratum` | string | No | `monetary_tier|frequency_tier` |
| `eligible` | bool | No | Eligibility status; all V2 rows are true |

## `sample_manifest.parquet`

Grain: one row per selected customer.

| Field | Type | Nullable | Meaning |
| --- | --- | --- | --- |
| `client_id` | string | No | Internal selected-customer key |
| `monetary_tier` | string | No | Population monetary tier |
| `frequency_tier` | string | No | Population frequency tier |
| `stratum` | string | No | Nine-cell group |
| `sampling_rank` | int32 | No | Deterministic rank within group |

## `split_manifest.parquet`

Grain: one row per sampled customer.

| Field | Type | Nullable | Meaning |
| --- | --- | --- | --- |
| `client_id` | string | No | Sampled customer key |
| `stratum` | string | No | Sampling group |
| `split` | string | No | `train`, `validation` or `test` |

## `sampled_customers.parquet`

Grain: one row per sampled customer.

| Field | Type | Nullable | Meaning |
| --- | --- | --- | --- |
| `client_id` | string | No | Customer key |
| `segment` | string | No | Customer segment |

## `sampled_transactions.parquet`

Grain: one row per complete-window transaction for a sampled customer.

This file preserves the full 20-column source schema:

| Field | Type | Nullable | Meaning |
| --- | --- | --- | --- |
| `acct_iban` | string | Yes | Account IBAN |
| `amount_eur` | double | Yes | Amount converted to EUR |
| `amount_orig` | double | Yes | Original-currency amount |
| `book_date` | timestamp[ns] | Yes | Transaction booking timestamp |
| `book_time` | string | Yes | Booking-time field |
| `channel` | string | Yes | Transaction channel |
| `client_id_fk` | string | Yes | Customer reference |
| `counterparty_iban` | string | Yes | Counterparty IBAN |
| `day_in_month` | int64 | Yes | Day number |
| `dc_indicator` | string | Yes | `C` credit or `D` debit |
| `mcc` | string | Yes | Merchant category code |
| `merchant_country` | string | Yes | Merchant country |
| `period_yy_mm` | string | Yes | Source period |
| `trx_ccy` | string | Yes | Original transaction currency |
| `txn_id` | string | Yes | Source transaction identifier |
| `txn_type` | string | Yes | Transaction type |
| `purpose_code` | string | Yes | Purpose code |
| `weekday_name` | string | Yes | Source weekday label |
| `month` | int64 | Yes | Source month |
| `year` | int64 | Yes | Source year |

## `customer_week_panel.parquet`

Grain: one customer/complete-week row.

| Field | Type | Nullable | Meaning |
| --- | --- | --- | --- |
| `client_id` | string | No | Customer key |
| `split` | string | No | Frozen customer split |
| `week_index` | int16 | No | Complete-week index, 0-103 |
| `week_start` | date32 | No | Monday |
| `week_end` | date32 | No | Sunday |
| `weekly_credit_eur` | double | No | Weekly credit sum |
| `weekly_debit_eur` | double | No | Weekly debit sum |
| `weekly_net_eur` | double | No | Credit minus debit |
| `transaction_count` | int32 | No | All transactions in the week |
| `credit_transaction_count` | int32 | No | Credit transactions |
| `debit_transaction_count` | int32 | No | Debit transactions |
| `active_day_count` | uint8 | No | Distinct transaction days |
| `activity_status` | string | No | `active` or `observed_zero` |
| `duplicate_txn_id_row_count` | int32 | No | Rows in repeated-ID groups |
| `duplicate_txn_id_group_count` | int32 | No | Distinct repeated IDs |
| `has_duplicate_txn_id` | bool | No | Any repeated-ID row in week |

## `forecasting_features.parquet`

Grain: one customer/forecast-origin row.

### Identification and target fields

| Field | Type | Nullable | Meaning |
| --- | --- | --- | --- |
| `client_id` | string | No | Customer key; not a predictor |
| `split` | string | No | Frozen split; not a predictor |
| `origin_week_index` | int16 | No | Feature week |
| `origin_week_start` | date32 | No | Origin Monday |
| `origin_week_end` | date32 | No | Origin Sunday |
| `target_week_index` | int16 | No | Origin plus one |
| `target_week_start` | date32 | No | Target Monday |
| `target_week_end` | date32 | No | Target Sunday |
| `history_week_count` | int16 | No | Observed history through origin |
| `target_credit_eur` | double | No | Target-week diagnostic only |
| `target_debit_eur` | double | No | Target-week diagnostic only |
| `target_net_eur` | double | No | Prediction target |

### Approved predictors

| Field | Type | Definition |
| --- | --- | --- |
| `lag_1_net_eur` | double | Net flow at week `t` |
| `lag_2_net_eur` | double | Net flow at week `t-1` |
| `lag_4_net_eur` | double | Net flow at week `t-3` |
| `lag_8_net_eur` | double | Net flow at week `t-7` |
| `rolling_2_mean_eur` | double | Mean of weeks `t-1` through `t` |
| `rolling_4_mean_eur` | double | Mean of weeks `t-3` through `t` |
| `rolling_8_mean_eur` | double | Mean of weeks `t-7` through `t` |
| `rolling_8_std_eur` | double | Population standard deviation, 8 weeks |
| `credit_sum_2_eur` | double | Credit sum, weeks `t-1` through `t` |
| `credit_sum_4_eur` | double | Credit sum, weeks `t-3` through `t` |
| `debit_sum_2_eur` | double | Debit sum, weeks `t-1` through `t` |
| `debit_sum_4_eur` | double | Debit sum, weeks `t-3` through `t` |
| `active_day_count_2w` | int16 | Active days across two weeks |
| `active_week_count_8w` | int16 | Active weeks across eight weeks |
| `origin_week_of_year` | int16 | ISO week of origin |
| `origin_month` | int16 | Origin month |
| `target_week_of_year` | int16 | ISO week of target |
| `target_month` | int16 | Target month |

The last four calendar fields are known in advance and are therefore safe.

## Model-code requirements

Model training must:

- Read the V2 feature file by explicit path or configuration.
- Select only the 18 predictors above.
- Use the frozen V2 split manifest.
- Never infer the split from target values.
- Fit scaling and imputation on training customers only.
