# Weekly Cash-Flow Preprocessing Summary

## Inputs

- customer_profiles.parquet: `3a02ed2ea5decfe3e32e844140ec1c5850e05271dda6fbfb2d274d19421ef894`
- sample_manifest.parquet: `ca91344c32ff6a010f66f0b08c5cef49350cd15a7cdb111ddd150e4deec50d96`
- sampled_customers.parquet: `4bf2faab8d4aeb2ec1601ad0e7edbfba933ecf4dcd80a42fdf37fc8bcdef6e2b`
- sampled_transactions.parquet: `2f6afc4b23e6a3a0595eec1e2dbc1053a829d8daff04351b39fbc69559e2764f`
- split_manifest.parquet: `84f0fcf8f16c33db5033755d3d00f1f23447d7aa81832d33161375488ed1ea35`

## Customer-week panel

- Rows: 509,682
- Transactions represented: 3,126,953
- Zero-activity weeks: 13,329
- Active weeks: 496,353
- Weekly credit total: 402548394.686506 EUR
- Weekly debit total: 183357426.322183 EUR
- Weekly net total: 219190968.364323 EUR
- Train rows: 356,351
- Validation rows: 76,598
- Test rows: 76,733
- SHA-256: `dc7316357bb948351c1917e0b23d92fb23deb72a06c8fbd3bea66f30a5388b99`

## Feature/target dataset

- Rows: 469,682
- Train rows: 328,351
- Validation rows: 70,598
- Test rows: 70,733
- Target mean: 437.153181
- Target median: -53.610000
- Target range: -10571.360000 to 45060.770000
- SHA-256: `8e0f56dfe5d8d8749842932620636f5ac4d30208c56483a505173a327a8360b9`

## Leakage safeguards

- Target alignment verified: True
- Complete history only: True
- Required predictor/target values complete: True

Allowed model predictors:

- `lag_1_net_eur`
- `lag_2_net_eur`
- `lag_4_net_eur`
- `lag_8_net_eur`
- `rolling_2_mean_eur`
- `rolling_4_mean_eur`
- `rolling_8_mean_eur`
- `rolling_8_std_eur`
- `credit_sum_2_eur`
- `credit_sum_4_eur`
- `debit_sum_2_eur`
- `debit_sum_4_eur`
- `active_day_count_2w`
- `active_week_count_8w`
- `origin_week_of_year`
- `origin_month`
- `target_week_of_year`
- `target_month`

Customer identity, split and all target diagnostics are explicitly excluded from the predictor list.

## Duplicate and precision controls

- Repeated transaction IDs preserved: 19
- Repeated-ID rows preserved: 49
- Exact duplicate full-row groups: 0
- Credit reconciliation difference EUR: 0.0
- Debit reconciliation difference EUR: 0.0

## Runtime

- Panel build and metadata seconds: 94.278025
- Feature build seconds: 22.237671
- Peak working-set bytes: 2300592128

## Limitations

- The analysis covers the fixed 5,000-customer sample, not the full eligible population.
- Customer-disjoint evaluation does not establish future-year generalization.
- The source dataset is synthetic.
- No models, baselines, dashboard features or CSV exports were created.
