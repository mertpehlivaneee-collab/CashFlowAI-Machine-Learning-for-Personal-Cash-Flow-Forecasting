# Sampled Transaction Extraction Summary

## Inputs and fingerprints

- transactions_parquet: `6b722066f8e21196f202934bff232ac5617d67ee0c7afccbfae8d3ad445c0e21`
- customers_parquet: `4303e9ddbf9b7c4be31590c5a33ea3b165e8ea40991dfed8881ad4964c2137dc`
- sample_manifest_parquet: `ca91344c32ff6a010f66f0b08c5cef49350cd15a7cdb111ddd150e4deec50d96`
- split_manifest_parquet: `84f0fcf8f16c33db5033755d3d00f1f23447d7aa81832d33161375488ed1ea35`
- customer_profiles_parquet: `3a02ed2ea5decfe3e32e844140ec1c5850e05271dda6fbfb2d274d19421ef894`

## Extraction

- Selected customers: 5,000
- Extracted transactions: 3,126,953
- Train transactions: 2,186,512
- Validation transactions: 472,393
- Test transactions: 468,048
- Date range: 2024-01-01T00:00:00 to 2025-12-28T00:00:00
- Source row order preserved: True

## Validation

- rows_scanned: 120926662
- rows_selected: 3126953
- selected_customer_rows_outside_window: 17733
- null_transaction_ids: 0
- null_customer_references: 0
- null_booking_dates: 0
- null_amounts: 0
- nonpositive_amounts: 0
- unsupported_directions: 0
- duplicate_transaction_id_extra_rows: 30
- distinct_duplicate_transaction_ids: 19
- duplicate_id_check_performed: True
- first_transaction_date: 2024-01-01T00:00:00
- last_transaction_date: 2025-12-28T00:00:00
- batches: 923
- rows_read_back: 3126953
- selected_customer_count: 5000
- all_selected_customers_have_expected_count: True
- extracted_total_matches_profile_total: True
- split_counts_preserved: True

## Outputs

- `sampled_transactions.parquet`: 46,741,596 bytes, SHA-256 `2f6afc4b23e6a3a0595eec1e2dbc1053a829d8daff04351b39fbc69559e2764f`
- `sampled_customers.parquet`: 34,529 bytes, SHA-256 `4bf2faab8d4aeb2ec1601ad0e7edbfba933ecf4dcd80a42fdf37fc8bcdef6e2b`

## Runtime

- Transaction extraction time: 43.633907 seconds
- Total wall time: 58.666879 seconds
- Peak working-set bytes: 571711488

## Limitations

- The extraction excludes transactions outside 2024-01-01 through 2025-12-28 by design.
- The output is a customer sample, not the full eligible population.
- Raw transaction and customer records remain only in ignored local intermediate files.
- Weekly preprocessing, features, CSV conversion and model training were not performed.
