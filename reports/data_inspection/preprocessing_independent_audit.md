# Independent Preprocessing Audit

## Audit decision

**CONDITIONAL GO for Stage 05.**

The canonical Stage 04A patient-level outputs are internally consistent with the
frozen split and sampled transactions. No numerical aggregation defect, feature
defect, or observed target leakage was found. The current outputs may support
Stage 05 only if their recorded SHA-256 fingerprints are preserved and the
correct row-count fields are used.

The reusable pipeline still requires hardening before any rebuild. It currently
accepts duplicate split-manifest rows, non-finite source amounts, and
inconsistent week-date fields when the corresponding input fingerprints are
updated. These are input-validation gaps rather than defects in the audited
canonical files. Reporting also mislabels feature row counts as customer counts
in one validation field.

No source data, preprocessing script, frozen methodology document, canonical
Parquet file, or Git state was modified during this audit. No commit or push was
performed.

## Audit status

| Area | Status | Finding |
| --- | --- | --- |
| A. Customer and split integrity | **PASS** | 5,000 customers; 3,500/750/750 disjoint assignments; zero panel/feature label mismatches. |
| B. Weekly aggregation | **PASS** | All 3,126,953 transactions and all 509,682 panel rows reconciled independently. |
| C. Feature correctness | **PASS** | All 469,682 feature rows independently recomputed with no mismatches. |
| D. Leakage audit | **PASS** | Predictors depend only on weeks through each origin; counterfactual future changes did not alter earlier predictors. |
| E. Robustness | **FAIL** | Several malformed-input cases are silently accepted or insufficiently validated. |
| F. Reporting accuracy | **FAIL** | One JSON field incorrectly uses row counts as customer counts; runtime labels omit measured phases. |

Severity summary: **0 critical, 3 major, 3 minor**.

## Evidence and reproducibility

- Existing test suite: `65 passed in 4.21s`.
- Canonical files were read only.
- No customer or transaction identifier appears in this report or the JSON audit
  report.
- Deterministic random audit sample: 25 feature-row ordinals selected with
  Python `random.Random(202404).sample(range(469682), 25)`.
- Deliberate edge cases: earliest eight-week origin, final possible origin,
  latest first-observed customer, repeated-ID-affected origins, zero target,
  largest absolute target, and largest rolling standard deviation.
- The independent checks recomputed the complete feature table, so the 25-row
  sample is an additional reproducibility sample rather than the only feature
  validation.

## A. Customer and split integrity

### Frozen manifest

| Check | Observed |
| --- | ---: |
| Manifest rows | 5,000 |
| Unique customer assignments | 5,000 |
| Duplicate manifest customers | 0 |
| Train customers | 3,500 |
| Validation customers | 750 |
| Test customers | 750 |

The sampled-customer table and sample manifest both contain the same 5,000
unique identifiers as the split manifest.

### Panel and feature membership

| Check | Panel | Features |
| --- | ---: | ---: |
| Rows | 509,682 | 469,682 |
| Unique customers | 5,000 | 5,000 |
| Duplicate customer-week/origin keys | 0 | 0 |
| Rows disagreeing with manifest split | 0 | 0 |
| Customers with conflicting split labels | 0 | 0 |

| Split | Manifest customers | Panel rows | Feature rows |
| --- | ---: | ---: | ---: |
| Train | 3,500 | 356,351 | 328,351 |
| Validation | 750 | 76,598 | 70,598 |
| Test | 750 | 76,733 | 70,733 |

The panel and feature tables do not rely on internally invented labels: every
row was compared with the frozen split manifest by customer identifier.

## B. Weekly aggregation

### Calendar and observation start

- The complete calendar contains 104 Monday-to-Sunday weeks.
- Panel start dates span 2024-01-01 through 2025-12-28.
- Independent date checks found zero incorrect week starts, week ends, or
  weekday boundaries.
- Every customer's first panel week exactly matches that customer's first
  observed transaction week.
- First observed weeks range from week 0 to week 52.
- There are zero fabricated weeks before first observation.
- There are 13,329 explicit `observed_zero` weeks after first observation.
- There are 496,353 active customer-weeks.

### Source validity

| Check | Observed |
| --- | ---: |
| Sampled transactions | 3,126,953 |
| Nulls across all retained source columns | 0 |
| Non-finite amounts | 0 |
| Zero or negative amounts | 0 |
| Unsupported credit/debit directions | 0 |
| Minimum booking date | 2024-01-01 |
| Maximum booking date | 2025-12-28 |
| Minimum amount | 0.06 EUR |
| Maximum amount | 45,073.84 EUR |

### Independent reconciliation

Weekly aggregates were independently reconstructed from the sampled transaction
file without using the canonical panel construction code.

| Measure | Independent source total | Panel total |
| --- | ---: | ---: |
| Credits | 402,548,394.68650615 EUR | 402,548,394.68650615 EUR |
| Debits | 183,357,426.32218337 EUR | 183,357,426.32218337 EUR |
| Net | 219,190,968.36432278 EUR | 219,190,968.36432278 EUR |
| Transaction count | 3,126,953 | 3,126,953 |

The maximum absolute per-week differences between an independent Arrow grouping
and the canonical panel were:

- Credits: `3.637978807091713e-12` EUR.
- Debits: `1.818989403545857e-12` EUR.
- Net identity (`credit - debit`): `0.0` EUR.

There were zero transaction-count, direction-count, active-day, zero-flow, or
activity-status mismatches.

### Monetary precision

The source contains 4,795 amounts that are not exactly equal to their
two-decimal-rounded representation. The maximum rounding difference is
`0.004999440001867583`. The canonical panel correctly stores unrounded
`float64` aggregates; the independent totals reproduce the panel totals exactly
at the reported precision.

### Repeated transaction IDs

| Check | Observed |
| --- | ---: |
| Repeated transaction IDs | 19 |
| Rows belonging to repeated-ID groups | 49 |
| Extra occurrences beyond one per ID | 30 |
| Two-row groups | 17 |
| Six-row groups | 1 |
| Nine-row groups | 1 |
| Exact duplicate full-row groups | 0 |

All 49 rows and all 30 extra occurrences remain represented in the panel. The
panel's repeated-ID row counts and group counts match an independent
customer-week aggregation. No ID-only deduplication occurred.

## C. Feature correctness

Every canonical feature row was independently reconstructed from the panel.
There were zero missing rows, unexpected rows, duplicate customer-origin keys,
or mismatched values.

| Check | Observed |
| --- | ---: |
| Feature rows | 469,682 |
| Feature customers | 5,000 |
| Origin range | Weeks 7 to 102 |
| Target range | Weeks 8 to 103 |
| History range | 8 to 103 weeks |
| Usable origins per customer | Minimum 44, maximum 96 |
| Mean usable origins per customer | 93.9364 |
| Customers with zero usable origins | 0 |

The following fields were recomputed with past-only window boundaries and
matched every row:

- Lags 1, 2, 4, and 8.
- Rolling means over 2, 4, and 8 weeks.
- Rolling standard deviation over 8 weeks with population `ddof=0`.
- Credit and debit sums over 2 and 4 weeks.
- Two-week active-day count and eight-week active-week count.
- Origin and target week-of-year and month fields.
- Target credit, debit, and net values for exactly week `t + 1`.
- Complete-history status and frozen split labels.

Both years remain represented in the training population: 149,986 training
target rows fall in 2024 and 178,365 fall in 2025. Overall, 214,853 feature rows
target 2024 and 254,829 target 2025.

### Deliberate feature checks

| Case | Row ordinal | Result |
| --- | ---: | --- |
| Earliest origin, week 7, eight-week history | 0 | Exact match |
| Final origin, week 102, target week 103 | 95 | Exact match |
| Latest first-observed customer, first origin week 59 | 271,774 | Exact match |
| First zero target | 204 | Exact match |
| Largest absolute target, 45,060.77 EUR | 101,585 | Exact match |
| Largest rolling standard deviation | 101,586 | Exact match |

Eighteen feature origins whose lag window includes a repeated-ID-affected
customer-week were also recomputed. No affected row was dropped or altered.

## D. Leakage audit

The predictor allow-list contains 18 features and excludes customer identity,
split assignment, history metadata, target diagnostics, target net flow, and
all future transaction fields.

For a synthetic 104-week customer history, the target-week value at week 21 was
changed from its original value to `999999.0`:

- All 18 predictors for origin week 20 remained unchanged.
- The week-20 target changed from `22.0` to `999999.0`, as expected.
- At origin week 21, lag 1 changed from `22.0` to `999999.0`, as expected
  because week 21 is then past information.

This confirms that the audited origin's predictors do not depend on its future
target week. Target-week calendar fields are included as predictors because
calendar dates are known in advance; no target cash-flow field is in the
predictor list.

## E. Robustness

### Current canonical inputs

All five input fingerprints and both output fingerprints match the values in the
weekly preprocessing summary. The existing tests cover input-fingerprint
failure, transaction-order determinism, basic weekly aggregation, lag/rolling
construction, count determinism, and predictor allow-listing.

### Major findings

1. **Duplicate split-manifest rows are not explicitly rejected.**
   The builder converts split rows to a dictionary before checking assignment
   uniqueness. A temporary test fixture with the same customer duplicated under
   the same split was accepted. The canonical manifest has zero duplicates and
   its hash matches. Severity: **major**, because duplicate or conflicting split
   rows should fail closed.

2. **Non-finite source amounts are not explicitly rejected.**
   The builder supports only `C` and `D` directions but does not validate that
   each amount is finite and positive. A temporary fixture with one `NaN` amount
   was accepted and produced a non-finite credit total. The canonical sampled
   transactions have zero invalid amounts and their SHA-256 fingerprint matches.
   Severity: **major**, because a future approved input rebuild could propagate
   corrupted monetary values.

3. **Cross-field week-date consistency is not checked by the feature builder.**
   A temporary panel with an altered week start was accepted when its metadata
   fingerprint was correspondingly updated. The canonical panel has zero
   calendar mismatches. Severity: **major**, because explicit checks that
   `week_start` is Monday, `week_end = week_start + 6`, and both dates agree
   with `week_index` are necessary for temporal integrity.

### Minor findings

1. **Metadata and report writes are not atomic as a complete output set.**
   Canonical Parquet writes use a temporary file followed by `os.replace`.
   Metadata JSON, runtime JSON, and report files are written directly. A failure
   can therefore leave a valid Parquet file with stale or incomplete companion
   metadata/reports.

2. **Runtime labels overstate the measured interval.**
   Panel timing starts after fingerprinting and context loading. Feature timing
   starts after the panel is read and validated. Report generation and companion
   metadata writes are generally outside the recorded elapsed intervals.

3. **Failure-coverage tests are incomplete.**
   There is no dedicated test for duplicate split rows, non-finite or
   non-positive amounts, incorrect week-date fields, or failure during output
   publication. A missing customer-week row is rejected by the contiguous-history
   check, but this behavior also has no focused test in the Stage 04A test files.

### Robustness checks that passed

- Fingerprint mismatch aborts before output construction.
- Missing customer-week rows are rejected by the contiguous-history check.
- Reordered transaction input produces identical panel values.
- Repeated full output construction is value-deterministic in tests.
- The canonical panel and feature SHA-256 values match their metadata.
- The complete output schemas are non-nullable and match the frozen contracts.

## F. Reporting accuracy

### Incorrect field name

`validation.split_customer_counts` in
`reports/data_inspection/weekly_preprocessing_summary.json` contains feature
**row counts**:

```text
train: 328,351
validation: 70,598
test: 70,733
```

The actual feature customer counts are 3,500, 750, and 750. The separate
`features.split_row_counts` field contains the correct row counts, and the
Markdown report uses that correct field. The validation field must be renamed
or populated with unique customer counts.

### Runtime and memory

The `peak_memory.peak_working_set_bytes` metric is a valid process-lifetime peak
working-set value. It is not incremental memory attributable only to the named
build phase. The report should label it as a process peak and document the
phases excluded from elapsed timing.

### Fingerprints and privacy

- All input, panel, and feature fingerprints in the summary match the local
  canonical files.
- No customer or transaction identifiers occur in the human-readable summary.
- The summary states the fixed-sample, synthetic-data, and customer-disjoint
  evaluation limitations.
- No unsupported claim of future-year generalization was found.

## Contract and specification observations

The implementation follows the reviewed preprocessing contract for starting
each customer's panel at the first observed week rather than fabricating earlier
zero weeks. It also follows the reviewed duplicate-ID policy by preserving all
materially different rows.

Two frozen-document inconsistencies remain for a later documentation task:

- The preprocessing specification says repeated transaction IDs should halt the
  build, while the reviewed contract and implementation preserve materially
  different repeated-ID rows.
- The specification's wording about materialising calendar weeks can be read as
  requiring rows before a customer's first observed week; the reviewed contract
  explicitly prohibits those rows.

These documents were not modified during this audit.

## Recommended corrections before rebuilding

1. Assert that the split manifest has exactly 5,000 rows and 5,000 unique
   customers, with no duplicate or conflicting assignments.
2. Reject null, blank, zero, negative, non-finite, and unsupported-direction
   transaction values before aggregation.
3. Validate every panel row's `week_index`, `week_start`, and `week_end`
   relationship before feature construction.
4. Correct `validation.split_customer_counts`; if customer counts are desired,
   calculate unique customers by split rather than labeling row counts.
5. Add focused negative tests for each accepted malformed-input case.
6. Either write metadata/reports atomically or publish a completion marker only
   after every companion artifact has been written successfully.
7. Clarify elapsed-time and process-lifetime memory definitions in the summary.

## Stage 05 readiness

**Conditionally ready.**

The audited canonical feature dataset is suitable for Stage 05 work if the
pipeline pins the recorded feature SHA-256
`8e0f56dfe5d8d8749842932620636f5ac4d30208c56483a505173a327a8360b9` and uses
`features.split_row_counts` for row counts. Before any preprocessing rebuild,
the three major validation gaps and focused tests should be corrected. No
critical data-integrity blocker was found in the current canonical outputs.
