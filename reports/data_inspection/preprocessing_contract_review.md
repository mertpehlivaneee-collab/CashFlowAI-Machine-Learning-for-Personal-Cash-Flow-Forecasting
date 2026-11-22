# Preprocessing Contract Review

## Status

This review finalizes the technical decisions needed before implementing weekly
cash-flow preprocessing. It is based on the frozen 5,000-customer sample,
3,126,953 extracted transactions, customer profiles, split manifest and
existing specifications.

No original transaction table scan, preprocessing implementation, model
training, frozen-document modification, commit or push was performed.

## Confirmed decisions

### Weekly calendar

- The observation window for modelling is **2024-01-01 through 2025-12-28**.
- The source-filter condition is:

  `book_date >= 2024-01-01 AND book_date < 2025-12-29`

- Weeks run Monday 00:00 through Sunday 23:59:59.
- There are exactly **104 complete weeks**, indexed `0` through `103`.
- The 2025-12-29 through 2025-12-31 tail is excluded completely.
- Week dates are normalized as calendar dates without timezone conversion.

Calendar examples:

| Week index | Week start | Week end | Role |
| ---: | --- | --- | --- |
| 0 | 2024-01-01 | 2024-01-07 | First complete week |
| 1 | 2024-01-08 | 2024-01-14 | Second complete week |
| 7 | 2024-02-19 | 2024-02-25 | First possible eight-week origin |
| 8 | 2024-02-26 | 2024-03-03 | Earliest possible target week |
| 102 | 2025-12-15 | 2025-12-21 | Last origin with a complete next-week target |
| 103 | 2025-12-22 | 2025-12-28 | Final complete target week |

### Target alignment

The forecast origin occurs after feature week `t` has ended. Features therefore
know complete observations from week `t` and earlier. The target is week
`t + 1`.

```text
target_net_eur[i, t] = weekly_net_eur[i, t + 1]
```

This is a one-week-ahead forecast made using information available only after
week `t`. It does not use any transaction from the target week.

The target remains:

```text
weekly_credit_eur = sum(amount_eur where dc_indicator = C)
weekly_debit_eur  = sum(amount_eur where dc_indicator = D)
weekly_net_eur    = weekly_credit_eur - weekly_debit_eur
```

Negative net cash flow means weekly debits exceeded weekly credits. It does
not mean that the account balance was insufficient.

### Eight-week history sufficiency

Eight complete calendar weeks are sufficient for the proposed maximum lag and
rolling windows:

- `lag_8_net`
- `rolling_8_mean`
- `rolling_8_std`
- Other lags and rolling windows of equal or shorter length

The first complete feature origin for a customer whose first observed
transaction is in week `F` is:

```text
first_origin_week = F + 7
```

For a customer observed from week 0:

- Feature origin: week 7, 2024-02-19 through 2024-02-25
- History used: weeks 0 through 7, eight complete weeks
- Target: week 8, 2024-02-26 through 2024-03-03

All 5,000 sampled customers have at least one usable forecast origin after the
eight-week warm-up:

- Minimum origins per customer: **44**
- Maximum origins per customer: **96**
- Mean origins per customer: **93.9364**
- Customers with zero usable origins: **0**
- Total potential feature/target rows: **469,682**

Expected feature/target rows by partition:

| Split | Feature/target rows |
| --- | ---: |
| Train | 328,351 |
| Validation | 70,598 |
| Test | 70,733 |

The implementation should use only origins with a complete eight-week history
and a complete week-`t+1` target. Using incomplete early windows would make
feature definitions inconsistent across rows.

## Confirmed hourly-to-weekly rules

### Zero-transaction weeks

- After a customer's first observed transaction week, a complete week with no
  transactions is **observed zero activity**:
  - `weekly_credit_eur = 0`
  - `weekly_debit_eur = 0`
  - `weekly_net_eur = 0`
  - transaction and active-day counts are zero.
- Such weeks count as calendar observations and enter lag/rolling windows as
  numeric zero values.
- They must not be removed or forward-filled.
- Weeks before a customer's first observed transaction week are **unknown
  history** and must not be represented as observed zero weeks.
- The first customer-week panel row for a customer begins at the week
  containing its first observed transaction.
- After the first observed week, complete weeks through week 103 are treated as
  observed, including zero-activity weeks.

### Empty customer-week panel count

Using one row for every complete week from a customer's first observed week
through week 103 produces:

- **509,682 customer-week rows**
- Train: **356,351**
- Validation: **76,598**
- Test: **76,733**

## EUR aggregation and precision

The source field is IEEE-754 `double`. Review of the sampled transaction file
found:

- No null, zero, negative or non-finite EUR amounts.
- **4,795** sampled transaction values are not exactly equal to their
  two-decimal-rounded representation.
- Maximum absolute difference from two-decimal rounding: **0.00499944**.

Decision:

- Do not round individual transactions to cents.
- Do not round weekly aggregates to cents before modelling.
- Aggregate credits and debits separately as `float64`.
- Use a deterministic canonical transaction order and `math.fsum` for each
  customer-week credit and debit aggregate to reduce order-dependent floating
  summation error.
- Store weekly aggregates as `float64`.
- Round only for human-readable reports, never for stored model inputs.
- Validate weekly net using a small numeric tolerance appropriate to
  `float64`, not exact equality after decimal rounding.

## Duplicate transaction-ID investigation

Investigation was limited to `data/interim/sampled_transactions.parquet`.

Observed:

- Distinct repeated transaction IDs: **19**
- Rows belonging to repeated-ID groups: **49**
- Extra occurrences beyond one per ID: **30**
- Group sizes:
  - 17 groups with 2 rows
  - 1 group with 6 rows
  - 1 group with 9 rows
- Affected customers: **19**
- Affected customer-weeks: **19**

All 19 repeated-ID groups:

- belong to the same customer;
- occur on the same booking date;
- share the same transaction type and channel;
- contain different `amount_eur` values;
- contain different credit/debit directions in 17 groups;
- contain different `purpose_code` values in 12 groups;
- contain no identical full rows;
- contain different economic transaction tuples in all 19 groups.

Conclusion: **no repeated-ID group can be safely collapsed in the current
sample. Every one of the 49 rows must be retained for weekly aggregation.**
The repeated IDs are a source identifier-quality anomaly, not evidence that
the extracted rows are duplicates.

### Recommended duplicate-handling policy

1. Never deduplicate using `txn_id` alone.
2. Preserve every source transaction row in the canonical sampled table.
3. Compare rows within each repeated ID across all retained fields.
4. If customer, booking date, amount or direction differ, treat the rows as
   materially different events and include all of them in cash-flow
   aggregation.
5. If optional descriptive fields differ but the economic fields are equal,
   retain all rows and flag the group for review.
6. If a future group contains exactly identical full rows, retain them in the
   extraction output, flag the group, and use a documented deterministic
   first-source-row rule only as an aggregation-time deduplication step. That
   rule must report the excluded occurrence count and must never alter raw
   extraction files.
7. Add duplicate-ID count and flag fields to the weekly panel so affected
   customer-weeks remain auditable.
8. Do not halt the current preprocessing build merely because repeated IDs
   exist; halt only where the documented duplicate policy cannot classify the
   group.

For the current sample, no aggregation-time deduplication is permitted by this
policy.

## Leakage-prevention rules

- Split assignment comes from the frozen manifest and cannot change based on
  model results.
- All features at origin week `t` use only complete weeks through `t`.
- The target is generated solely from week `t + 1`.
- `target_net_eur`, target-week credits and target-week debits are never
  predictors.
- Calendar features may describe either the origin or target because calendar
  dates are known in advance. Their naming must state which week they describe.
- No feature may be computed using statistics from the full sample or test
  partitions.
- Scaling, imputation and winsorization parameters must be learned only from
  the training partition.
- No product or balance table is included initially.
- Future values are not backward-filled, interpolated or copied from later
  customer observations.
- Customer identifiers are used for grouping and joining, never as model
  features.
- Weekly aggregation occurs before train/validation/test model fitting.

## Split-stratification limitations

The fixed customer-disjoint split is valid and reproducible:

- Train: 3,500 customers
- Validation: 750 customers
- Test: 750 customers
- No overlap
- No duplicate assignments
- Stratum proportions preserved through constrained allocation

Limitations:

- Evaluation measures generalization to unseen customers, not an unseen future
  calendar year.
- Train, validation and test customers share overlapping calendar periods, so
  common temporal shocks remain.
- The split balances profile-derived strata, not future target quality.
- Repeated weekly observations within each customer are dependent; evaluation
  should report customer-level errors and avoid treating every row as an
  independent sample.
- The study population is 5,000 sampled customers, not all 189,608 eligible
  customers.

## Unresolved decisions, inconsistencies and proposed specification changes

These changes are proposals only. The frozen documents must not be edited
without approval.

1. **Population scope**
   - Current methodology text says the aim is the full eligible population.
   - The implemented pipeline uses a fixed 5,000-customer stratified sample.
   - Proposal: explicitly define the official evaluation population as the
     fixed 5,000-customer sample and report the sampling limitation.

2. **Partition ratios**
   - Current forecasting specification says exact ratios will be finalized
     during implementation.
   - Stage 03C has now frozen 3,500/750/750.
   - Proposal: replace the provisional-ratio wording with the fixed values.

3. **Input files**
   - Preprocessing currently says initial tables are the original
     `customers.parquet` and `transactions.parquet`.
   - The preprocessing input is now the frozen sampled transaction and customer
     tables.
   - Proposal: specify the sampled files and their SHA-256 fingerprints as
     authoritative inputs.

4. **Date filtering**
   - One section describes retaining dates through 2025-12-31 and another
     excludes 2025-12-29 through 2025-12-31.
   - Proposal: use only `book_date < 2025-12-29` for all model inputs.

5. **Duplicate handling**
   - The frozen specification says duplicates should halt the build.
   - Current evidence shows 19 repeated IDs representing materially different
     rows.
   - Proposal: adopt the evidence-based policy above; do not use ID-only
     deduplication and do not halt solely because IDs repeat.

6. **Eight-week warm-up**
   - The current specification leaves incomplete early lookbacks valid with
     null values.
   - Proposal: retain early rows for audit, but include only complete
     eight-week feature origins in the modelling dataset.

7. **Calendar feature naming**
   - `week_of_year` and `month` do not state whether they describe the origin
     or target.
   - Proposal: use explicit `origin_*` and `target_*` calendar field names.

## Proposed customer-week panel schema

Local intermediate: `data/interim/customer_week_panel.parquet`

| Field | Arrow type | Nullable | Rule |
| --- | --- | --- | --- |
| `client_id` | string | No | Internal key; not published |
| `split` | string | No | `train`, `validation` or `test` |
| `week_index` | int16 | No | 0–103 |
| `week_start` | date32 | No | Monday |
| `week_end` | date32 | No | Sunday |
| `weekly_credit_eur` | float64 | No | Sum of credits |
| `weekly_debit_eur` | float64 | No | Sum of debits |
| `weekly_net_eur` | float64 | No | Credit minus debit |
| `transaction_count` | int32 | No | Includes retained repeated-ID rows |
| `credit_transaction_count` | int32 | No | Count of credits |
| `debit_transaction_count` | int32 | No | Count of debits |
| `active_day_count` | uint8 | No | Distinct active days, 0–7 |
| `activity_status` | string | No | `active` or `observed_zero` |
| `duplicate_txn_id_row_count` | int32 | No | Rows whose ID occurs more than once |
| `duplicate_txn_id_group_count` | int32 | No | Distinct repeated IDs represented |
| `has_duplicate_txn_id` | bool | No | Any repeated-ID row in the week |

Expected row basis:

- One row per sampled customer for every complete week from that customer's
  first observed week through week 103.
- Expected rows: **509,682**.
- Sum of `transaction_count` across the panel: **3,126,953**.

## Proposed forecasting feature/target schema

Local intermediate: `data/interim/forecasting_features.parquet`

| Field | Arrow type | Nullable | Rule |
| --- | --- | --- | --- |
| `client_id` | string | No | Internal key; not published |
| `split` | string | No | Frozen partition |
| `origin_week_index` | int16 | No | 7–102 |
| `origin_week_start` | date32 | No | Monday |
| `origin_week_end` | date32 | No | Sunday |
| `target_week_index` | int16 | No | Origin + 1, maximum 103 |
| `target_week_start` | date32 | No | Monday |
| `target_week_end` | date32 | No | Sunday |
| `history_week_count` | int16 | No | Complete history available |
| `lag_1_net_eur` | float64 | No | Week t |
| `lag_2_net_eur` | float64 | No | Week t−1 |
| `lag_4_net_eur` | float64 | No | Week t−3 |
| `lag_8_net_eur` | float64 | No | Week t−7 |
| `rolling_2_mean_eur` | float64 | No | Weeks t−1..t |
| `rolling_4_mean_eur` | float64 | No | Weeks t−3..t |
| `rolling_8_mean_eur` | float64 | No | Weeks t−7..t |
| `rolling_8_std_eur` | float64 | No | Population or sample std must be documented |
| `credit_sum_2_eur` | float64 | No | Two-week credit history |
| `credit_sum_4_eur` | float64 | No | Four-week credit history |
| `debit_sum_2_eur` | float64 | No | Two-week debit history |
| `debit_sum_4_eur` | float64 | No | Four-week debit history |
| `active_day_count_2w` | int16 | No | Active days in last two weeks |
| `active_week_count_8w` | int16 | No | Active weeks in last eight weeks |
| `origin_week_of_year` | int16 | No | Known calendar value |
| `origin_month` | int16 | No | Known calendar value |
| `target_week_of_year` | int16 | No | Known calendar value |
| `target_month` | int16 | No | Known calendar value |
| `target_credit_eur` | float64 | No | Target diagnostics only |
| `target_debit_eur` | float64 | No | Target diagnostics only |
| `target_net_eur` | float64 | No | Prediction target |

Expected feature/target rows:

- **469,682**
- Train: **328,351**
- Validation: **70,598**
- Test: **70,733**

The feature table must contain no early rows with partially missing lags or
rolling features.

## Acceptance criteria for preprocessing implementation

1. Input fingerprints match:
   - Sampled transactions:
     `2f6afc4b23e6a3a0595eec1e2dbc1053a829d8daff04351b39fbc69559e2764f`
   - Sampled customers:
     `4bf2faab8d4aeb2ec1601ad0e7edbfba933ecf4dcd80a42fdf37fc8bcdef6e2b`
   - Sample manifest:
     `ca91344c32ff6a010f66f0b08c5cef49350cd15a7cdb111ddd150e4deec50d96`
   - Split manifest:
     `84f0fcf8f16c33db5033755d3d00f1f23447d7aa81832d33161375488ed1ea35`
   - Customer profile:
     `3a02ed2ea5decfe3e32e844140ec1c5850e05271dda6fbfb2d274d19421ef894`

2. All 5,000 sampled customers occur exactly once in the split lookup.
3. Train/validation/test customer counts are exactly 3,500/750/750.
4. No customer appears in more than one partition.
5. Exactly 104 complete weeks are generated per customer calendar, ending on
   2025-12-28.
6. No transaction dated on or after 2025-12-29 enters the panel.
7. Customer-week panel:
   - expected rows: **509,682**
   - one row per customer/week after first observed week
   - transaction-count sum: **3,126,953**
   - train/validation/test rows: **356,351 / 76,598 / 76,733**
8. Feature/target dataset:
   - expected rows: **469,682**
   - train/validation/test rows: **328,351 / 70,598 / 70,733**
   - no incomplete eight-week history
   - target week is exactly origin week + 1
9. All 19 repeated transaction IDs and all 49 rows remain represented in the
   weekly panel. No ID-only deletion occurs.
10. Weekly credit and debit totals reconcile to the 3,126,953 sampled rows and
    preserve all 30 extra repeated-ID occurrences.
11. `weekly_net_eur` equals `weekly_credit_eur - weekly_debit_eur` within
    documented float tolerance.
12. All values preceding a customer's first observed week are absent rather
    than represented as zero.
13. Zero-activity weeks after first observation are explicit zero-flow rows.
14. Every feature at origin week `t` is derived only from weeks no later than
    `t`.
15. No target-week field appears as a model predictor.
16. Split membership remains unchanged after reordering transactions or
    rerunning preprocessing.
17. Outputs are deterministic and have explicit Arrow schemas.
18. Customer-level outputs remain Git-ignored and are not published in reports.

## Final recommendation

**CONDITIONAL GO** for preprocessing implementation.

The weekly calendar, target alignment, eight-week history, zero-week treatment,
EUR precision handling, duplicate policy, leakage controls and output schemas
are technically ready.

Preprocessing should begin only after the team approves:

1. the fixed 5,000-customer sample as the official study population;
2. the duplicate handling policy;
3. the fixed 3,500/750/750 split as final;
4. the sampled files as the authoritative preprocessing inputs;
5. the proposed feature/target schemas and expected row counts.

The frozen methodology documents should then be updated in a separate approved
documentation task. They were not modified during this review.
