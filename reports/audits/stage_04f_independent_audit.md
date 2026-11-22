# Stage 04F Independent Preprocessing Audit

## Audit decision

**CONDITIONAL GO.**

The V2 economic data, weekly panel and forecasting feature dataset are
numerically correct and reproducible. No critical data-integrity issue was
found.

One major specification discrepancy remains:

> The V2 `sampled_transactions.parquet` retains 8 of the 20 source transaction
> columns. It does not literally preserve the complete original source schema,
> as Stage 04F requested.

The retained rows, row order, column types and values match the source exactly
for all 8 retained columns. The omitted columns are not used by the frozen
downstream feature contract. Therefore, the current panel and features do not
need numerical correction, but the transaction artifact must be rebuilt with
the complete source schema if the Stage 04F wording is enforced literally.

No V2 Parquet file, production script, completion manifest, commit or Git state
was modified during this audit.

## Audit status

| Area | Status | Finding |
| --- | --- | --- |
| 1. V2 provenance | **PASS** | Downstream metadata references the approved V2 profile and manifests. |
| 2. Output fingerprints | **PASS** | All expected and completion-manifest hashes match. |
| 3. Customer and split integrity | **PASS** | 5,000 unique customers; exact 3,500/750/750 split; zero overlap. |
| 4. Transaction extraction | **FAIL** | Economic rows are exact, but 12 source columns are omitted from the output schema. |
| 5. Weekly aggregation | **PASS** | All 509,855 panel rows independently reconstructed without mismatch. |
| 6. Forecasting features | **PASS** | All 469,855 feature rows independently recomputed without mismatch. |
| 7. Leakage | **PASS** | Repeated counterfactual tests at five origins found no future leakage. |
| 8. Monetary reconciliation | **PASS** | Profile, transactions and panel reconcile to the required totals. |
| 9. Methodology | **PASS with documented limitations** | Tertiles, Hamilton quotas and deterministic splits reproduce exactly. |

Severity summary: **0 critical, 1 major, 1 minor**.

## 1. V2 provenance

Verified SHA-256 values:

- Profile: `85576c972b01648ffea1455e6260634a3cc12b2fc3beae09e0a443cb83142d5e`
- Sample manifest: `5a3ed2e58a1bf5803d552268cc99b420c1ac0e11604c1b4181f0b132d2762b3f`
- Split manifest: `428c94f3e560723fccc8f8d4a36f86ee9a0ce5ef0120bfcf7e97851b5b64f7d4`

The weekly-panel metadata records these same V2 fingerprints for the profile,
sample, split, sampled transactions and sampled customers. The forecasting
feature summary records the same five V2 downstream inputs and the audited
panel fingerprint. No old-manifest fingerprint appears in the V2 downstream
provenance records.

## 2. Output and completion-manifest fingerprints

| Output | Rows | SHA-256 | Result |
| --- | ---: | --- | --- |
| `sampled_transactions.parquet` | 3,122,607 | `f2d0fdd35662f630c90d8c3df3e058f6d8195136cd03cd52521319e6c9f2f831` | Match |
| `sampled_customers.parquet` | 5,000 | `915dac605617ed7fdb8415419ef24bc39d68df2bf95df543fe2ca0765345a774` | Match |
| `customer_week_panel.parquet` | 509,855 | `f91c25fc7a3a34ffba0fe22e51f0f50a386dd8591d2eb49b4f772d5f89b4a9bc` | Match |
| `forecasting_features.parquet` | 469,855 | `bffa3941fcf54fe3688d5d9016c612f56d0da36fe46fbc9c38832031d63bddc7` | Match |

Every file referenced by
`data/interim/resampling_v2/preprocessing_completion_manifest.json` exists.
All recorded metadata, report, size and SHA-256 values match the local files.

## 3. Customer and split integrity

Independently observed:

- Sample-manifest rows: **5,000**
- Unique sample customers: **5,000**
- Sampled-customer rows: **5,000**
- All sampled segments: **Private**
- Sample customers missing from the eligible profile: **0**
- Sample customers marked ineligible: **0**
- Split-manifest customers: **5,000 unique**

| Split | Customers |
| --- | ---: |
| Train | 3,500 |
| Validation | 750 |
| Test | 750 |

Customer overlap:

- Train-validation: **0**
- Train-test: **0**
- Validation-test: **0**

Sample, sampled-customer and split customer sets are identical.

## 4. Transaction extraction

### Verified economic-row integrity

An independent source-to-output scan filtered the original transaction table
to the V2 sample and complete-week window:

- Source rows selected by the independent filter: **3,122,607**
- V2 output rows: **3,122,607**
- Selected rows and source order match: **Yes**
- All 8 retained columns match value-for-value: **Yes**
- Sampled customers with transactions: **5,000**
- Missing sampled customers: **0**
- Transactions referencing unsampled customers: **0**
- Booking dates outside 2024-01-01 through 2025-12-28: **0**
- Invalid amounts: **0**
- Invalid directions: **0**
- Null transaction or customer identifiers: **0**

Per-customer reconciliation:

- Transaction-count mismatches against the Stage 04E profile: **0**
- Credit-total mismatches: **0**
- Debit-total mismatches: **0**
- Maximum absolute per-customer credit difference:
  **`8.731149137e-11` EUR**
- Maximum absolute per-customer debit difference:
  **`7.275957614e-11` EUR**

The audit tolerance was `1e-8` EUR or `1e-12` times the customer-level
magnitude, whichever was larger.

### Repeated transaction IDs

- Repeated IDs: **19**
- Rows in repeated-ID groups: **49**
- Extra occurrences beyond one per ID: **30**
- Exact duplicate full-row groups: **0**

The repeated rows remain present. No ID-only deduplication occurred.

### Major discrepancy: incomplete source schema

The original transaction Parquet has **20 columns**. The V2 transaction output
has **8 columns**:

- `txn_id`
- `client_id_fk`
- `book_date`
- `amount_eur`
- `dc_indicator`
- `txn_type`
- `channel`
- `purpose_code`

The following 12 source columns are absent:

- `acct_iban`
- `amount_orig`
- `book_time`
- `counterparty_iban`
- `day_in_month`
- `mcc`
- `merchant_country`
- `period_yy_mm`
- `trx_ccy`
- `weekday_name`
- `month`
- `year`

For the 8 retained columns, source and output physical/logical types match.
The discrepancy is schema reduction, not altered economic data.

Severity: **major specification non-compliance**.

Impact: the frozen weekly and forecasting contracts do not require the omitted
columns, so the current panel and feature results remain numerically valid.
However, the transaction artifact cannot be described as preserving the full
original source schema.

Minor reporting issue: the Stage 04F completion report lists the output hash and
size but does not disclose that only a subset of source columns is retained.

## 5. Weekly aggregation

The complete panel was independently reconstructed from the sampled
transaction file without using production panel-construction helpers.

| Check | Observed |
| --- | ---: |
| Independent transaction customer-weeks | 496,525 |
| Independent complete panel rows | 509,855 |
| Actual panel rows | 509,855 |
| Active customer-weeks | 496,525 |
| Explicit zero-activity weeks | 13,330 |
| Transaction count represented | 3,122,607 |
| First observed week range | Weeks 0–52 |

All row-key, split, week-date, week-index, transaction-count, credit-count,
debit-count, active-day, activity-status, first-observed-week and duplicate-ID
diagnostic comparisons matched.

Numerical differences:

- Maximum absolute weekly-credit difference: **`3.637978807e-12` EUR**
- Maximum absolute weekly-debit difference: **`1.818989404e-12` EUR**
- Maximum weekly net identity error: **`0.0` EUR**
- Calendar weekday errors: **0**

There are no duplicate customer-week keys, no gaps after first observation and
no pre-observation zero rows.

## 6. Forecasting features

Every feature row was independently recomputed from the panel using a separate
implementation based on raw Python list windows and `statistics.pstdev`.

| Check | Observed |
| --- | ---: |
| Expected customer-origin keys | 469,855 |
| Actual feature rows | 469,855 |
| Missing expected rows | 0 |
| Unexpected rows | 0 |
| Duplicate customer-origin keys | 0 |
| Minimum history | 8 weeks |
| Origin range | Weeks 7–102 |
| Maximum absolute float difference | **`1.818989404e-12`** |

| Split | Feature rows |
| --- | ---: |
| Train | 328,369 |
| Validation | 70,609 |
| Test | 70,877 |

All 18 approved predictor definitions matched:

- Lag windows 1, 2, 4 and 8.
- Rolling means over 2, 4 and 8 weeks.
- Eight-week population standard deviation with `ddof=0`.
- Two- and four-week credit/debit sums.
- Two-week active-day and eight-week active-week counts.
- Origin/target calendar fields.
- `target_net_eur = credit[t+1] - debit[t+1]`.

The full feature table passed; no stratified sample approximation was needed.

## 7. Leakage audit

Independent counterfactuals were performed at origins **7, 20, 50, 80 and 100**.
For each origin, the immediately following target-week cash flow was changed to
`999999.0`.

| Origin | Target week modified | Predictors changed | Target changed |
| ---: | ---: | ---: | --- |
| 7 | 8 | 0 | 9.0 to 999999.0 |
| 20 | 21 | 0 | 22.0 to 999999.0 |
| 50 | 51 | 0 | 52.0 to 999999.0 |
| 80 | 81 | 0 | 82.0 to 999999.0 |
| 100 | 101 | 0 | 102.0 to 999999.0 |

Additional checks:

- Customer ID is not a predictor.
- Split label is not a predictor.
- Stratum and full-history volume/frequency are not in the feature schema.
- Target cash-flow values are not predictors.
- Target calendar fields contain only known calendar information.
- Train, validation and test customer sets remain disjoint.

No leakage was found.

## 8. Monetary reconciliation

| Stage | Credit EUR | Debit EUR |
| --- | ---: | ---: |
| Stage 04E selected-customer profiles | 403,148,993.7184751 | 182,927,921.9887722 |
| V2 sampled transactions | 403,148,993.7184751 | 182,927,921.9887722 |
| V2 weekly panel | 403,148,993.7184751 | 182,927,921.9887722 |

Absolute aggregate differences:

- Profile to transactions, credit: **0.0 EUR**
- Profile to transactions, debit: **0.0 EUR**
- Transactions to panel, credit: **0.0 EUR**
- Transactions to panel, debit: **0.0 EUR**

No rounding was applied.

## 9. Methodology review

The Volume x Frequency methodology reproduces exactly:

- Monetary thresholds:
  - Low upper boundary: **92,306.13 EUR**
  - Medium upper boundary: **130,731.76000000001 EUR**
- Frequency thresholds:
  - Low upper boundary: **4.663461538461538**
  - Medium upper boundary: **7.221153846153846**
- Monetary tier counts: **63,203 / 63,203 / 63,202**
- Frequency tier counts: **63,233 / 63,221 / 63,154**
- Profile tier/stratum label mismatches: **0**
- Hamilton quota mismatches: **0**
- Deterministic sample-selection mismatches: **0**
- Deterministic partition-assignment mismatches: **0**

All nine population cells remain non-empty and substantial.

Active-week representation:

| Band | Population share | Sample share | Sample/population ratio |
| --- | ---: | ---: | ---: |
| Full, 104 weeks | 38.5833% | 38.4200% | 0.9958 |
| Near-full, 98–103 | 42.5214% | 42.9800% | 1.0108 |
| Partial, below 98 | 18.8953% | 18.6000% | 0.9844 |

This does not indicate severe exclusion of irregular-activity customers.

Methodological limitations:

- Volume and frequency are correlated full-history measures; transaction count
  and frequency have a reported Pearson correlation of approximately `0.9825`.
- The sampling design is retrospective and uses all observed customer history.
  These measures must not become model predictors.
- High-volume customers are slightly overrepresented in the tail because the
  sample is proportional within a volume-frequency cross-classification.
- Customer-disjoint evaluation addresses unseen customers, not future-year
  generalization.
- The sample remains a fixed 5,000-customer subset of 189,608 eligible
  customers and the data are synthetic.

## Test suite

The complete available suite passed:

```text
106 passed in 4.29s
```

The suite does not contain a regression test asserting that the sampled
transaction artifact retains the complete 20-column source schema. That is why
the schema discrepancy was not caught by existing PASS flags.

## Severity and recommended corrections

### Major

1. Rebuild `sampled_transactions.parquet` with the complete source schema,
   preserving original column order, names and types while applying the same
   customer and date filters.
2. After that rebuild, rerun weekly and feature construction so their recorded
   transaction fingerprint remains consistent, even if numerical content is
   unchanged.
3. Regenerate the completion manifest last and update the Stage 04F report.
4. Add a regression test comparing the sampled transaction schema with the
   complete source schema.

### Alternative

If the project team intentionally accepts the reduced 8-column transaction
schema, record that as an explicit approved exception in methodology and
completion documentation. In that case, no numerical preprocessing rebuild is
needed.

### Minor

1. Disclose the 8-of-20 transaction-column subset in the output report and
   completion manifest.

## Rebuild assessment

The weekly panel and feature values do not require numerical correction.

However, the canonical **V2 transaction extraction must be rebuilt** if the
published Stage 04F requirement to preserve the original source schema is
interpreted literally. After that transaction rebuild, downstream outputs and
the completion manifest should be regenerated to maintain a valid fingerprint
chain.

## Overall recommendation

**CONDITIONAL GO.**

Proceed with model development only after the project team either:

1. rebuilds the V2 sampled transaction artifact with the full source schema and
   regenerates downstream provenance; or
2. formally documents and approves the reduced-schema exception.

No critical reconciliation, feature, calendar, target-alignment or leakage
defect was found.
