# Preprocessing Hardening Summary

## Outcome

Stage 04C targeted hardening is complete.

The three major Stage 04B findings are fixed in the reusable pipeline:

1. Split-manifest rows are checked for exact count, uniqueness and assignment
   conflicts before the rows are converted into a lookup dictionary.
2. Transactions are validated before aggregation for identifier, date, amount,
   direction, customer-reference and study-window integrity.
3. Every customer-week panel row is validated for index, Monday-to-Sunday
   boundaries, duplicate keys, contiguous history and consistent split labels
   before features are constructed.

The canonical Parquet files were not rebuilt or overwritten. The audited
numerical content and fingerprints remain unchanged.

## Changes made

### Split-manifest validation

`scripts/build_weekly_cashflow.py` now requires:

- Exactly the configured expected number of split rows: 5,000 for the canonical
  run.
- One unique customer assignment per split-manifest row.
- No identical duplicate customer rows.
- No customer assigned to more than one split.
- Exact configured train/validation/test customer counts.
- Split-manifest customer membership matching the sample manifest.

The expected row and split counts remain configurable for small test fixtures.

### Transaction validation

The weekly builder now rejects the following before duplicate diagnostics,
sorting or aggregation:

- Null or blank transaction IDs.
- Null or blank customer reference IDs.
- Null booking dates.
- Null transaction amounts.
- Zero, negative, NaN, positive-infinite or negative-infinite amounts.
- Null or unsupported credit/debit direction indicators.
- Transactions referencing customers outside the frozen sample.
- Booking dates before 2024-01-01 or after 2025-12-28.

The existing repeated transaction-ID policy was not changed. Transaction rows
are neither deduplicated nor removed, and the canonical fingerprint confirms
that all reviewed repeated-ID rows remain represented.

### Panel calendar and split validation

`scripts/build_forecasting_features.py` now validates every panel row before
grouping or feature construction:

- `week_index` is within 0 through 103.
- `week_start` equals 2024-01-01 plus seven times the week index.
- `week_end` equals `week_start` plus six days.
- Every start is a Monday and every end is a Sunday.
- Customer-week keys are unique.
- Each customer's weeks form one contiguous history through week 103.
- A customer never has conflicting split labels.

Panel row validation runs after fingerprint matching. Therefore, updating a
metadata SHA-256 to match an inconsistent panel cannot bypass the calendar and
split checks.

### Reporting corrections

- `validation.split_customer_counts` now contains actual unique customer counts
  by split.
- A separate `validation.split_row_counts` field contains feature row counts.
- `features.split_row_counts` now reads from the corrected row-count field.
- Panel metadata, feature runtime metadata, JSON reports and Markdown reports
  are each published through an atomic temporary-file replacement.
- Multi-file publication remains intentionally non-transactional. Each file is
  protected individually, but a failure after one companion file is published
  can leave an incomplete report set. This limitation is stated in generated
  reports.
- Runtime records now state the exact start and end boundaries of elapsed-time
  measurement.
- Memory statistics are labeled as process-lifetime counters, including
  `PeakWorkingSetSize`; they are not presented as stage-specific memory.

## Regression tests added

Twenty-eight focused regression tests were added across the two preprocessing
test modules. They cover:

- Identical duplicate split assignments.
- Conflicting split assignments.
- Missing split-manifest customers.
- Null and blank customer IDs.
- Null and blank transaction IDs.
- Null booking dates.
- Null, zero, negative, NaN, positive-infinite and negative-infinite amounts.
- Unsupported transaction directions.
- Unknown transaction customers.
- Booking dates before and after the study window.
- Failure before panel publication when transactions are invalid.
- Incorrect week indices.
- Incorrect week starts and week ends.
- Duplicate customer-week keys.
- Conflicting customer split labels in the panel.
- Missing customer-week rows that break contiguous history.
- A recomputed panel fingerprint that cannot bypass calendar validation.
- Failed atomic metadata and report publication while preserving the previous
  file and removing temporary files.

## Verification

### Full test suite

```text
93 passed in 3.83s
```

Command:

```text
.venv\Scripts\python.exe -m pytest -q
```

### Read-only canonical validation

The new validators were run directly against the canonical files without
rebuilding them:

| Check | Result |
| --- | --- |
| Canonical split context | PASS: 5,000 unique assignments; 3,500/750/750 |
| Canonical transaction validation | PASS: 3,126,953 rows |
| Canonical panel validation | PASS: 509,682 rows |
| Canonical output modification | None |

## Canonical fingerprints

All hashes were captured before implementation and rechecked after testing.
No canonical input or output fingerprint changed.

| File | SHA-256 before | SHA-256 after | Match |
| --- | --- | --- | --- |
| `customer_profiles.parquet` | `3a02ed2ea5decfe3e32e844140ec1c5850e05271dda6fbfb2d274d19421ef894` | `3a02ed2ea5decfe3e32e844140ec1c5850e05271dda6fbfb2d274d19421ef894` | Yes |
| `sample_manifest.parquet` | `ca91344c32ff6a010f66f0b08c5cef49350cd15a7cdb111ddd150e4deec50d96` | `ca91344c32ff6a010f66f0b08c5cef49350cd15a7cdb111ddd150e4deec50d96` | Yes |
| `sampled_customers.parquet` | `4bf2faab8d4aeb2ec1601ad0e7edbfba933ecf4dcd80a42fdf37fc8bcdef6e2b` | `4bf2faab8d4aeb2ec1601ad0e7edbfba933ecf4dcd80a42fdf37fc8bcdef6e2b` | Yes |
| `sampled_transactions.parquet` | `2f6afc4b23e6a3a0595eec1e2dbc1053a829d8daff04351b39fbc69559e2764f` | `2f6afc4b23e6a3a0595eec1e2dbc1053a829d8daff04351b39fbc69559e2764f` | Yes |
| `split_manifest.parquet` | `84f0fcf8f16c33db5033755d3d00f1f23447d7aa81832d33161375488ed1ea35` | `84f0fcf8f16c33db5033755d3d00f1f23447d7aa81832d33161375488ed1ea35` | Yes |
| `customer_week_panel.parquet` | `dc7316357bb948351c1917e0b23d92fb23deb72a06c8fbd3bea66f30a5388b99` | `dc7316357bb948351c1917e0b23d92fb23deb72a06c8fbd3bea66f30a5388b99` | Yes |
| `forecasting_features.parquet` | `8e0f56dfe5d8d8749842932620636f5ac4d30208c56483a505173a327a8360b9` | `8e0f56dfe5d8d8749842932620636f5ac4d30208c56483a505173a327a8360b9` | Yes |

## Unresolved limitations

- No canonical preprocessing rebuild was performed in Stage 04C.
- The existing `weekly_preprocessing_summary.json` and Markdown summary were
  not regenerated. Their legacy generated values remain unchanged until an
  approved rebuild or an explicitly authorized report-only regeneration.
- Companion files are individually atomic, not atomic as one report set.
- The hardening tests use small synthetic fixtures for negative cases. A later
  full rebuild must still be checked for expected counts and numerical content.
- Byte-identical Parquet output is not assumed after future dependency or
  writer changes.

## Stage 05 recommendation

**GO.**

The current canonical outputs are unchanged and validated by the hardened
read-only checks. Stage 05 may use the audited panel and feature files pinned to
their recorded SHA-256 values. Any later preprocessing rebuild must pass the
full 93-test suite, all new validators and the expected row/count
reconciliation before replacing these canonical files.

No model training, sampling, extraction, frozen-document modification, commit or
push was performed.
