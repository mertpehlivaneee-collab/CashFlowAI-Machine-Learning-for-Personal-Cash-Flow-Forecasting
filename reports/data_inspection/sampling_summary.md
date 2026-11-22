# Deterministic Customer Sampling Summary

## Configuration

- Seed: `202401`
- Eligible population: 189,608
- Sample size: 5,000
- Train: 3,500
- Validation: 750
- Test: 750
- Source profile SHA-256: `3a02ed2ea5decfe3e32e844140ec1c5850e05271dda6fbfb2d274d19421ef894`
- Sample manifest SHA-256: `ca91344c32ff6a010f66f0b08c5cef49350cd15a7cdb111ddd150e4deec50d96`
- Split manifest SHA-256: `84f0fcf8f16c33db5033755d3d00f1f23447d7aa81832d33161375488ed1ea35`

## Algorithms

- Sampling: Recompute proportional quotas with deterministic largest-remainder apportionment. Within each stratum, sort by SHA-256('202401|sample|' + client_id), then UTF-8 client_id, and take the quota without replacement.
- Partition allocation: Find deterministic nonnegative integer allocations with exact stratum row sums and exact 3500/750/750 column totals while minimising squared deviation from each stratum's ideal 70/15/15 allocation. Equal-cost solutions use lexicographic stratum and train/validation/test order.
- Partition assignment: Within each stratum, sort sampled customers by SHA-256('202401|partition|' + client_id), then UTF-8 client_id, and allocate in train, validation, test order.

## Nine-Strata Split

| Stratum | Population | Sample | Train | Validation | Test |
| --- | ---: | ---: | ---: | ---: | ---: |
| `low|full` | 3,836 | 101 | 71 | 15 | 15 |
| `low|near_full` | 29,688 | 783 | 548 | 117 | 118 |
| `low|partial` | 29,679 | 783 | 548 | 117 | 118 |
| `medium|full` | 24,444 | 645 | 451 | 97 | 97 |
| `medium|near_full` | 33,987 | 896 | 627 | 135 | 134 |
| `medium|partial` | 4,772 | 126 | 88 | 19 | 19 |
| `high|full` | 44,877 | 1,183 | 828 | 178 | 177 |
| `high|near_full` | 16,949 | 447 | 313 | 67 | 67 |
| `high|partial` | 1,376 | 36 | 26 | 5 | 5 |

## Tier-boundary ties

- Transaction count 472 spans ['low', 'medium']; 244 eligible customers share this count.
- Transaction count 736 spans ['medium', 'high']; 226 eligible customers share this count.

## Representativeness

| Metric | Population mean | Sample mean | Population median | Sample median |
| --- | ---: | ---: | ---: | ---: |
| Transaction count | 624.0159 | 625.3906 | 604.0000 | 601.0000 |
| Active complete weeks | 99.3461 | 99.2706 | 103.0000 | 103.0000 |
| Observed history days | 711.1651 | 710.0786 | 725.0000 | 725.0000 |

## Validation

- sample_size_exactly_5000: True
- all_sampled_customers_are_eligible: True
- no_duplicate_sample_ids: True
- all_sample_ids_exist_in_profile: True
- sample_stratum_quotas_match: True
- split_size_3500_750_750: True
- no_partition_overlap: True
- partition_union_equals_sample: True
- no_duplicate_partition_ids: True
- split_manifest_has_5000_rows: True

## Runtime and limitations

- Wall elapsed seconds: 3.084858
- Peak working-set bytes: 312750080

- The sample contains 5,000 of 189,608 eligible customers and is not the complete eligible population.
- Customer-disjoint splits support unseen-customer evaluation, not future-year generalization.
- The transaction and profile sources are synthetic.
- No transaction extraction, weekly panel, CSV conversion or model training was performed in this stage.
