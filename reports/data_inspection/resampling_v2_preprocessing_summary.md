# Resampling V2 Downstream Preprocessing Summary

## Status

The resampling V2 sample was extracted and rebuilt through the weekly
panel and forecasting feature stages. Original canonical outputs were
not overwritten.

## Inputs

- `profile`: `85576c972b01648ffea1455e6260634a3cc12b2fc3beae09e0a443cb83142d5e`
- `sample`: `5a3ed2e58a1bf5803d552268cc99b420c1ac0e11604c1b4181f0b132d2762b3f`
- `split`: `428c94f3e560723fccc8f8d4a36f86ee9a0ce5ef0120bfcf7e97851b5b64f7d4`
- `transactions_source`: `6b722066f8e21196f202934bff232ac5617d67ee0c7afccbfae8d3ad445c0e21`
- `customers_source`: `4303e9ddbf9b7c4be31590c5a33ea3b165e8ea40991dfed8881ad4964c2137dc`

## Counts

- Extracted transactions: 3,122,607
- Panel rows: 509,855
- Feature rows: 469,855
- Zero-activity weeks: 13,330

| Split | Customers | Transactions | Panel rows | Feature rows |
| --- | ---: | ---: | ---: | ---: |
| `train` | 3,500 | 2,176,845 | 356,369 | 328,369 |
| `validation` | 750 | 472,650 | 76,609 | 70,609 |
| `test` | 750 | 473,112 | 76,877 | 70,877 |

## Monetary reconciliation

- Profile credit: 403,148,993.718475 EUR
- Extracted credit: 403,148,993.718475 EUR
- Panel credit: 403,148,993.718475 EUR
- Profile debit: 182,927,921.988772 EUR
- Extracted debit: 182,927,921.988772 EUR
- Panel debit: 182,927,921.988772 EUR
- Credit extraction difference: 0 EUR
- Debit extraction difference: 0 EUR
- Credit panel difference: 0 EUR
- Debit panel difference: 0 EUR

## Feature and leakage validation

- Approved predictors: 18
- Deterministic independently recomputed feature rows: 27
- Recomputed sample mismatches: 0
- Feature sample audit passed: True
- Counterfactual future-week predictors changed: 0
- Counterfactual target changed as expected: 999999.0
- Full feature validation passed: True

## Repeatability

- Repeated panel fingerprint match: True
- Repeated feature fingerprint match: True
- Repeated transaction fingerprint match: True
- Repeated customer fingerprint match: True
- Repeated build passed: True

## Source-schema preservation

- Source columns: 20
- Output columns: 20
- Column names and order exact: True
- Logical types and nullability exact: True
- Physical and Parquet logical metadata exact: True
- All source columns, values and row order exact: True

## Outputs

| Output | Rows | Bytes | SHA-256 |
| --- | ---: | ---: | --- |
| `sampled_transactions.parquet` | 3,122,607 | 117,705,086 | `af57ff6293ebeccd8a176d939e5ecab7a637f069fa6da199d73fe4b181d7a40a` |
| `sampled_customers.parquet` | 5,000 | 34,479 | `915dac605617ed7fdb8415419ef24bc39d68df2bf95df543fe2ca0765345a774` |
| `customer_week_panel.parquet` | 509,855 | 8,083,696 | `f91c25fc7a3a34ffba0fe22e51f0f50a386dd8591d2eb49b4f772d5f89b4a9bc` |
| `forecasting_features.parquet` | 469,855 | 39,989,725 | `bffa3941fcf54fe3688d5d9016c612f56d0da36fe46fbc9c38832031d63bddc7` |

## Runtime and memory

- Extraction wall seconds: 99.753033
- Panel build seconds: 97.516539
- Feature build seconds: 77.661429
- Total orchestration wall seconds: 646.269150
- Process-lifetime peak working-set bytes: 3614412800

## Validation

- `input_fingerprints_match`: True
- `sample_5000_unique_customers`: True
- `split_counts_exact`: True
- `all_extracted_counts_match_profiles`: True
- `full_source_schema_and_rows_preserved`: True
- `extracted_monetary_totals_match_profiles`: True
- `panel_calendar_and_features_validated`: True
- `independent_feature_sample_passed`: True
- `counterfactual_leakage_test_passed`: True
- `repeated_build_passed`: True
- `old_canonical_outputs_unchanged`: True

## Tests

- Command: `.venv\Scripts\python.exe -m pytest -q`
- Result: **111 passed**

## Limitations

- All four output fingerprints matched in an independent repeated build, but byte-identical output may depend on the pinned runtime.
- Atomic publication is per file, not a fully transactional multi-file commit.
- Sampling and downstream evaluation use a fixed 5,000-customer subset of the eligible population.
- The dataset is synthetic and customer-disjoint evaluation does not establish future-year generalization.
- No model training, baseline evaluation, dashboard build or CSV conversion was performed.

## Recommendation

**GO for preprocessing closure.**

The four required V2 outputs are complete, the full 20-column transaction
schema is preserved, and all downstream numerical results are reconciled.
Models and baseline evaluation were not run.
