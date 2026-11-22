# Stage 04F-H Schema Correction

## Outcome

**PASS.**

The V2 sampled transaction artifact now preserves the complete 20-column source
schema. All selected source rows, values, types, nullability and row order match
the original transaction Parquet exactly.

The corrected transaction file produced the same weekly panel and forecasting
feature datasets as the previously audited V2 versions. Their hashes are
unchanged.

No sampling rule, calendar rule, target definition or approved predictor was
changed.

## Original discrepancy

The historical Stage 04F audit found:

- Original source transaction columns: **20**
- Previous V2 transaction columns: **8**
- Omitted source columns: **12**

The retained economic fields were correct, but the artifact did not satisfy the
requirement to preserve the complete source schema.

The historical audit report was preserved as evidence and was not rewritten.

## Correction performed

The extraction implementation now supports a full-schema mode that:

- Reads every original transaction column.
- Applies only the approved V2 customer and complete-week date filters.
- Preserves source column names, order, Arrow types and nullability.
- Preserves Parquet physical types and converted/logical metadata, including
  the source `INT_64` annotations.
- Preserves source row order.
- Inserts no derived columns.
- Retains repeated transaction IDs.
- Performs no transaction deduplication.

The V2 build enables this mode. Legacy extraction behavior remains available for
historical tests and existing non-V2 workflows.

## Source schema validation

| Check | Result |
| --- | --- |
| Source columns | 20 |
| Corrected output columns | 20 |
| Exact Arrow schema equality | PASS |
| Column names and order | PASS |
| Arrow logical types | PASS |
| Nullability | PASS |
| Parquet physical types | PASS |
| Parquet converted/logical metadata | PASS |
| Unexpected derived columns | 0 |

## Full source-to-output comparison

The complete source was rescanned and filtered using only the approved V2
customer membership and 2024-01-01 through 2025-12-28 date boundaries.

| Check | Result |
| --- | ---: |
| Independently filtered source rows | 3,122,607 |
| Corrected output rows | 3,122,607 |
| All 20 column values match | PASS |
| Source row order preserved | PASS |
| Null values preserved | PASS |
| Transactions referencing non-sample customers | 0 |
| Transactions outside the complete-week window | 0 |
| Invalid amounts | 0 |
| Invalid directions | 0 |

The repeated-ID policy remains unchanged:

- Repeated transaction IDs: **19**
- Rows in repeated-ID groups: **49**
- Extra repeated-ID occurrences: **30**
- ID-only deduplication performed: **No**

## New output fingerprints

| Output | SHA-256 |
| --- | --- |
| `sampled_transactions.parquet` | `af57ff6293ebeccd8a176d939e5ecab7a637f069fa6da199d73fe4b181d7a40a` |
| `sampled_customers.parquet` | `915dac605617ed7fdb8415419ef24bc39d68df2bf95df543fe2ca0765345a774` |
| `customer_week_panel.parquet` | `f91c25fc7a3a34ffba0fe22e51f0f50a386dd8591d2eb49b4f772d5f89b4a9bc` |
| `forecasting_features.parquet` | `bffa3941fcf54fe3688d5d9016c612f56d0da36fe46fbc9c38832031d63bddc7` |

The previous transaction hash was:

`f2d0fdd35662f630c90d8c3df3e058f6d8195136cd03cd52521319e6c9f2f831`

The transaction hash changed because the artifact now contains 12 additional
source columns. The sampled-customer, panel and feature hashes remain unchanged.

## Numerical invariance

| Result | Value |
| --- | ---: |
| Transactions | 3,122,607 |
| Panel rows | 509,855 |
| Explicit zero-activity weeks | 13,330 |
| Feature rows | 469,855 |
| Train feature rows | 328,369 |
| Validation feature rows | 70,609 |
| Test feature rows | 70,877 |
| Approved predictors | 18 |

Panel and feature fingerprints are identical to the previously audited V2
outputs. No ordering-related or numerical change occurred in those datasets.

## Monetary reconciliation

| Stage | Credit EUR | Debit EUR |
| --- | ---: | ---: |
| Stage 04E profile | 403,148,993.7184751 | 182,927,921.9887722 |
| Corrected transactions | 403,148,993.7184751 | 182,927,921.9887722 |
| Regenerated panel | 403,148,993.7184751 | 182,927,921.9887722 |

Absolute differences:

- Credit: **0.0 EUR**
- Debit: **0.0 EUR**

## Updated provenance

The regenerated downstream metadata records the new transaction hash:

`af57ff6293ebeccd8a176d939e5ecab7a637f069fa6da199d73fe4b181d7a40a`

The updated completion manifest references the current outputs, metadata files
and preprocessing reports. All referenced hashes were independently rechecked
after publication.

Updated completion manifest SHA-256:

`8777f5073266284662c942b13552b4749a8c258016c8ce94f5a2ca5f10b02fdf`

## Publication safety

Before staging, the previously audited V2 artifacts and reports were copied to:

`data/interim/snapshots/stage04f_pre_schema_correction/`

The corrected output set was built under:

`data/interim/resampling_v2_schema_correction_staging/`

It was fully validated before publication. Corrected files were then replaced
atomically per file. The completion manifest was replaced last.

This is not a transactional multi-file commit; intermediate partial publication
would require restoration from the snapshot.

## Regression tests

New coverage verifies:

- Full-schema extraction retains every source column.
- Source column order and types are unchanged.
- Null values are preserved.
- All retained rows match the independently filtered source table.
- The end-to-end source/output schema comparison rejects omitted or altered
  columns.

Complete test suite:

```text
108 passed in 8.97s
```

## Protected files

Verified unchanged:

- All Stage 04E V2 profile, sample and split manifests.
- Original canonical sample manifest.
- Original canonical split manifest.
- Original canonical sampled transactions.
- Original canonical sampled customers.
- Original canonical weekly panel.
- Original canonical forecasting features.

## Remaining limitations

- The V2 evaluation still uses a fixed 5,000-customer subset of 189,608
  eligible customers.
- The data are synthetic.
- Customer-disjoint evaluation does not establish future-year generalization.
- Publication is atomic per file, not transactional across the output set.
- No model training, baseline evaluation, dashboard development or CSV export
  was performed.

## Final recommendation

**GO for preprocessing closure.**

The major Stage 04F schema finding is resolved. The corrected transaction
artifact preserves the complete source schema and all source values, while the
audited panel, features, monetary totals, predictors and leakage properties
remain numerically identical. No further corrective preprocessing rebuild is
required.
