# Monetary Volume x Transaction Frequency Resampling

## Status

Stage 04E produced a versioned 5,000-customer sample and fixed
customer-disjoint split without rebuilding downstream transactions,
weekly panels or forecasting features.

## Definitions

- Monetary volume: `total_credit_eur + total_debit_eur`, using positive
  `amount_eur` values in the 104 complete weeks from 2024-01-01 through
  2025-12-28. Net cash flow is not used.
- Observed-week count: `104 - first_observed_week_index`.
- Transaction frequency: `transaction_count / observed_week_count`.
- Zero-transaction weeks after first observation remain in the
  denominator; active-week count is retained separately.

Monetary aggregation uses deterministic Arrow weekly partial sums and
Neumaier compensated summation when combining partials. The monetary
arithmetic tolerance is `1e-8` EUR or `1e-12` times the aggregate
magnitude, whichever is larger.

## Source and population

- Source transaction rows: 120,926,662
- Source profile rows: 200,000
- Eligible customers: 189,608
- Eligible complete-window transactions: 118,318,413
- All-customer complete-window transactions: 120,218,615
- Excluded 2025 tail transactions: 708,047
- Total eligible monetary volume: 22,065,822,423.405312 EUR

## Tertile thresholds

| Measure | First threshold (low upper) | Second threshold (medium upper) | Tier counts |
| --- | ---: | ---: | --- |
| Monetary volume EUR | 92,306.130000 | 130,731.760000 | {'low': 63203, 'medium': 63203, 'high': 63202} |
| Transactions per observed week | 4.663462 | 7.221154 | {'low': 63233, 'medium': 63221, 'high': 63154} |

low: value <= first threshold; medium: first threshold < value <= second threshold; high: value > second threshold. Equal values always receive the same tier.

## Nine-stratum allocation

| Stratum | Population | Sample | Train | Validation | Test |
| --- | ---: | ---: | ---: | ---: | ---: |
| `low|low` | 38,397 | 1,012 | 708 | 152 | 152 |
| `low|medium` | 18,093 | 477 | 334 | 71 | 72 |
| `low|high` | 6,713 | 177 | 124 | 26 | 27 |
| `medium|low` | 16,698 | 440 | 308 | 66 | 66 |
| `medium|medium` | 26,876 | 709 | 496 | 107 | 106 |
| `medium|high` | 19,629 | 518 | 362 | 78 | 78 |
| `high|low` | 8,138 | 215 | 151 | 32 | 32 |
| `high|medium` | 18,252 | 481 | 337 | 72 | 72 |
| `high|high` | 36,812 | 971 | 680 | 146 | 145 |

## Population correlations

Pearson correlations across eligible customers:

- `total_monetary_volume_eur_vs_transaction_count`: 0.531843
- `total_monetary_volume_eur_vs_transactions_per_observed_week`: 0.511628
- `transaction_count_vs_transactions_per_observed_week`: 0.982470
- `transactions_per_observed_week_vs_active_week_count`: 0.335627
- `total_monetary_volume_eur_vs_active_week_count`: 0.340299
- `total_credit_eur_vs_total_debit_eur`: 0.307154

## Active-week diagnostics

| Activity band | Population | Population share | Sample | Sample share | Share ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| `full` | 73,157 | 38.5833% | 1,921 | 38.4200% | 0.9958 |
| `near_full` | 80,624 | 42.5214% | 2,149 | 42.9800% | 1.0108 |
| `partial` | 35,827 | 18.8953% | 930 | 18.6000% | 0.9844 |

Active-week distributions within each population stratum:

| Stratum | Minimum | P25 | Median | P75 | Maximum | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `low|low` | 33 | 89.0 | 97.0 | 101.0 | 104 | 93.0082 |
| `low|medium` | 48 | 100.0 | 103.0 | 104.0 | 104 | 98.1335 |
| `low|high` | 49 | 100.0 | 103.0 | 104.0 | 104 | 94.9553 |
| `medium|low` | 46 | 97.0 | 100.0 | 102.0 | 104 | 98.6232 |
| `medium|medium` | 50 | 102.0 | 103.0 | 104.0 | 104 | 101.8698 |
| `medium|high` | 50 | 103.0 | 104.0 | 104.0 | 104 | 101.4398 |
| `high|low` | 51 | 98.0 | 101.0 | 103.0 | 104 | 99.2653 |
| `high|medium` | 50 | 103.0 | 103.0 | 104.0 | 104 | 102.6461 |
| `high|high` | 52 | 103.0 | 104.0 | 104.0 | 104 | 103.1040 |

## Representation diagnostics

| Metric | Population median | Sample median | Population mean | Sample mean |
| --- | ---: | ---: | ---: | ---: |
| `total_monetary_volume_eur` | 110,322.379887 | 110,339.720000 | 116,376.009575 | 117,215.383141 |
| `transactions_per_observed_week` | 5.932692 | 5.872565 | 6.110548 | 6.120751 |
| `active_week_count` | 103.000000 | 103.000000 | 99.346056 | 99.305000 |
| `transaction_count` | 604.000000 | 599.000000 | 624.015933 | 624.521400 |
| `total_credit_eur` | 71,962.800000 | 71,993.270000 | 79,794.456244 | 80,629.798744 |
| `total_debit_eur` | 35,550.050000 | 35,713.935484 | 36,581.553331 | 36,585.584398 |

High-volume tail representation:

- `top_5_percent_threshold`: threshold 212,415.934229 EUR; population 9,481 (5.0003%), sample 273 (5.4600%).
- `top_1_percent_threshold`: threshold 288,499.735701 EUR; population 1,897 (1.0005%), sample 64 (1.2800%).

## Split-specific representation

| Split | Customers | Volume median | Frequency median | Active-week median |
| --- | ---: | ---: | ---: | ---: |
| `train` | 3,500 | 110,331.715000 | 5.860577 | 103.000000 |
| `validation` | 750 | 111,331.286522 | 5.810615 | 103.000000 |
| `test` | 750 | 110,109.905774 | 5.956731 | 103.000000 |

## Outputs

- `eligible_customer_profile.parquet`: 7,406,704 bytes, SHA-256 `85576c972b01648ffea1455e6260634a3cc12b2fc3beae09e0a443cb83142d5e`
- `sample_manifest.parquet`: 46,994 bytes, SHA-256 `5a3ed2e58a1bf5803d552268cc99b420c1ac0e11604c1b4181f0b132d2762b3f`
- `split_manifest.parquet`: 37,166 bytes, SHA-256 `428c94f3e560723fccc8f8d4a36f86ee9a0ce5ef0120bfcf7e97851b5b64f7d4`

## Runtime and memory

- Transaction scan seconds: 447.425631
- Total wall seconds: 457.747623
- Peak working-set bytes: 627613696
- Memory is process-lifetime peak working set, not a stage-specific
  allocation measurement.

## Validation

- `sample_size_exact`: True
- `no_duplicate_sample_ids`: True
- `all_sample_ids_eligible`: True
- `all_sample_ids_in_population`: True
- `sample_stratum_quotas_match`: True
- `split_totals_exact`: True
- `no_partition_overlap`: True
- `partition_union_equals_sample`: True
- `no_duplicate_partition_ids`: True

## Limitations

- The sample contains 5,000 of 189,608 eligible customers and is not the complete eligible population.
- Customer-disjoint evaluation supports generalization to unseen customers, not future-year generalization.
- The source dataset is synthetic.
- Monetary volumes are retrospective customer-level measures used only for sampling and diagnostics; they are not future predictors.
- The partial 2025-12-29 through 2025-12-31 tail is excluded.
- Sampled transactions, weekly panels and forecasting features have not been rebuilt for this new sample.
- No model training or baseline evaluation was performed.

## Recommendation

**GO for Stage 04F.** The versioned profiling, sample and split
manifests are ready to drive a separate sampled-transaction
extraction. Downstream weekly and feature data remain incomplete
for the new sample.
