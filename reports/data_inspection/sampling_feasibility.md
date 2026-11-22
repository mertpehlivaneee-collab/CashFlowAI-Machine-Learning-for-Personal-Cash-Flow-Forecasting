# Sampling Feasibility Analysis

## Scope

This note evaluates the feasibility of deterministic stratified sampling of
5,000 eligible Private customers. It does not implement sampling, extract
transactions, preprocess data, convert data to CSV or train a model. No
transaction-table scan was performed for this analysis.

## 1. Available reusable customer-level data

The repository does not contain a persisted customer-level profile table with:

- `client_id`
- total transaction count
- active complete-week count
- first and last transaction dates
- 2024 and 2025 activity indicators

`data/interim/` and `data/processed/` contain only `.gitkeep` placeholders.
The customer-distribution report contains aggregate distributions only.

`scripts/analyze_customer_distributions.py` computes many required metrics in
memory during its transaction pass, but it does not persist a profile table.
The in-memory values are discarded when that script exits.

The existing aggregate evidence includes:

- 200,000 customers, all Private
- Transaction counts per customer: minimum 12, median 587, mean 604.63,
  P25 373, P75 817, maximum 1,786
- Active complete weeks: minimum 8, median 103, mean 95.81, P25 98,
  P75 104, P90/P95/P99/maximum all 104
- History length: minimum 69 days, median 728, mean 689.48, maximum 731
- 189,608 customers had activity in both 2024 and 2025

These statistics are useful for validation but are insufficient for exact
customer strata or deterministic sample allocation.

## 2. Feasibility of the proposed 3 x 2 stratification

The proposed transaction-count tertiles cannot be calculated from the current
aggregate report because the exact eligible-customer values are unavailable.
The reported P25 and P75 values belong to all 200,000 customers, not
necessarily to the eligible 189,608-customer subset.

The proposed active-week median split is not robust:

- The median is 103 active weeks.
- P75 is already 104, the maximum possible complete-week count.
- P90, P95, P99 and the maximum are all 104.
- At least 25% of customers have exactly 104 active weeks, and at least 50%
  have at least 103 active weeks.

This distribution is concentrated at the ceiling. A lower/higher split around
the median would combine several tied values around 103-104 weeks and may
produce an unbalanced or weakly informative second dimension. Exact counts for
either side of the median cannot be obtained from the aggregate report.

Conclusion: the proposed transaction-count tertiles are potentially useful,
but the active-week median split is not recommended. Exact 3 x 2 feasibility
cannot be confirmed until customer-level profiles are generated.

## 3. Recommended final stratification variables

Replace the median activity split with a three-level activity profile:

1. **Full activity:** exactly 104 active complete weeks.
2. **Near-full activity:** 98-103 active complete weeks.
3. **Partial activity:** 26-97 active complete weeks, after applying the
   minimum eligibility rule.

Use exact transaction-count tertiary groups as the other dimension. A
rank-based tertiary split is recommended so ties do not produce empty or
extremely uneven groups:

1. Sort eligible customers by `(transaction_count, deterministic_hash,
   client_id)`.
2. Assign the lowest approximately one third to `low`.
3. Assign the middle approximately one third to `medium`.
4. Assign the highest approximately one third to `high`.

This produces a 3 x 3 design. The exact thresholds, group sizes and stratum
counts must be computed from the new customer profile table before the design
is accepted.

If any of the nine strata is empty or too small for proportionate allocation,
collapse deterministically to:

- `full activity` versus `not full activity`; or
- a two-level activity split approved after inspecting exact profile counts.

Do not merge strata according to model results.

## 4. Eligibility-window consistency findings

The current script uses mixed observation windows:

- Active-week counts use only the 104 complete weeks ending 2025-12-28.
- Total transaction counts include all rows through 2025-12-31.
- First/last transaction dates include the 2025-12-29 to 2025-12-31 partial
  tail.
- The 2024/2025 activity flags include the partial tail.
- Eligibility therefore combines complete-week activity with transaction and
  history measurements that include 708,047 partial-week transactions.

The previously reported eligible count of **189,608 is not verified for a
consistent window ending 2025-12-28**.

A new profile must apply `book_date <= 2025-12-28` to every eligibility
metric before the eligible population and strata are counted. Until then,
189,608 should be treated only as the result of the previous mixed-window
calculation.

## 5. Recommended deterministic sampling algorithm

### Input eligibility

Use a customer profile calculated only from 2024-01-01 through 2025-12-28:

- exact `Private` segment
- non-null, unique `client_id`
- at least 50 transactions
- at least 26 active complete weeks
- at least 180 observed history days
- activity in both 2024 and 2025

The exact eligible count and stratum sizes are prerequisites.

### Canonical ordering

- Compare customer identifiers by ascending UTF-8 byte sequence.
- Use the identifier as the final tie-break everywhere.
- Do not rely on locale-dependent string ordering.

### Transaction-count tiers

After eligible profiles are generated:

1. Sort by transaction count ascending.
2. Break transaction-count ties using:

   `SHA-256("202401|tertile|" + client_id)`

3. Assign approximately equal-sized low, medium and high groups.
4. Record the exact minimum and maximum transaction count in every tier.

This rank-based rule defines tie behavior without changing a customer because
of row or file ordering.

### Activity bands

Assign the proposed bands from the exact eligible profile:

- `full`: 104 active complete weeks
- `near_full`: 98-103
- `partial`: 26-97

If a band is empty, record it and collapse according to the pre-specified
fallback. Do not silently create an allocation for an empty stratum.

### Select exactly 5,000 customers

For every non-empty stratum `s`:

1. Let `N` be the eligible population.
2. Let `n_s` be the stratum population.
3. Calculate the ideal allocation `5000 * n_s / N`.
4. Assign the floor of each ideal allocation.
5. Assign remaining seats by descending fractional remainder.
6. Break remainder ties by canonical stratum key.
7. Verify allocations sum to exactly 5,000.

Within each stratum, rank every customer by:

`SHA-256("202401|sample|" + client_id)`

Take the first allocated number of customers in ascending hash order. This is
without replacement. A hash collision is broken by UTF-8 `client_id` ordering.

### Customer-disjoint partitions

The selected 5,000 customers must split exactly into:

- 3,500 training
- 750 validation
- 750 test

Use a deterministic stratified allocation preserving each stratum's sample
count:

1. Rank sampled customers within each stratum by
   `SHA-256("202401|partition|" + client_id)`.
2. Calculate the ideal 70/15/15 cell allocations.
3. Use a constrained largest-remainder allocation so:
   - each stratum's train/validation/test counts sum to its allocated sample
     count;
   - the global totals are exactly 3,500/750/750.
4. Assign each partition's quota from the precomputed per-stratum hash order.

### Required validation

- Source customer IDs are unique.
- Sampled customer IDs are unique.
- Sample size is exactly 5,000.
- No customer appears in more than one partition.
- Partition sizes are exactly 3,500, 750 and 750.
- Partition union equals the 5,000 sampled customers.
- Every non-empty stratum has a recorded allocation.
- Re-running with identical data, configuration and seed produces identical
  sample and partition assignments.

### Fingerprinting

Record in the sampling manifest:

- Archive SHA-256:
  `54B90B018AAC5EBDA25E212DBDD302B9C05B5BA57EB384B2BB23CF60B83E6B49`
- SHA-256 of `customers.parquet`
- SHA-256 of `transactions.parquet`
- SHA-256 of the compact customer-profile file
- Canonical configuration JSON containing seed, thresholds and sample size
- Configuration SHA-256
- Git commit SHA
- Row counts and profile schema version

Stop if a source fingerprint differs from the reviewed configuration.

## 6. Resource requirements

PyArrow is sufficient and is already pinned. DuckDB is not currently required
or installed.

The compact profile can be generated with one bounded, column-selective pass
over:

- `client_id_fk`
- `book_date`
- `amount_eur`
- `dc_indicator`

The profile table should have one row per customer, not one row per
transaction. It can remain an ignored Parquet intermediate under
`data/interim/`.

For context, the previous customer-distribution analysis processed all
120,926,662 transactions in 227.312 seconds on this machine. That is a
historical measurement, not an estimate of the new implementation's exact
runtime. A profile-only implementation may use less memory because it does not
need the full customer-week matrix.

After the profile and sampling manifest exist, extracting all transactions for
5,000 customers is feasible:

- Approximately 605 transactions per customer on average
- Approximately 3.0 million selected transaction rows
- Column projection and bounded batches can keep memory below full-table size
- Output should remain Parquet and locally ignored

The extraction can require another pass over the transaction source because
the deterministic customer sample is not known until profiles and thresholds
are calculated. The resulting extraction is small relative to the full
transaction table.

## 7. Missing prerequisites

The following are required before implementing the 5,000-customer sample:

1. A compact, persisted customer-profile table calculated with the consistent
   2025-12-28 cutoff.
2. Exact eligible population and stratum counts.
3. Exact transaction-count tier boundaries and activity-band counts.
4. Approval of the final 3 x 3 design or a documented fallback.
5. A frozen sampling configuration and manifest schema.
6. Hashes of the extracted source Parquet files.

## 8. Exact next implementation task

Implement a PyArrow-only, read-only customer-profile builder that:

1. Reads only `customers.parquet` and the four required transaction columns.
2. Restricts every metric to 2024-01-01 through 2025-12-28.
3. Writes a compact ignored Parquet profile containing customer ID, total
   transactions, active complete weeks, first/last dates, history days, 2024
   and 2025 activity, and eligibility flags.
4. Produces a sanitized aggregate JSON report of exact eligibility, tertile,
   activity-band and 3 x 3 stratum counts.
5. Verifies source fingerprints and the row-level consistency constraints.

Only after that profile is reviewed should a separate deterministic 5,000-
customer sampling implementation begin.
