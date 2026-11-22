# Customer Profile Build Summary

## Scope

This report summarises a customer-level profile generated from the
complete-week observation window 2024-01-01 through 2025-12-28. No
customer sample, train/validation/test split or forecasting panel was
created.

## Source and output

- Source customers: customers.parquet
- Source transactions: transactions.parquet
- Customers.parquet SHA-256: `4303e9ddbf9b7c4be31590c5a33ea3b165e8ea40991dfed8881ad4964c2137dc`
- Transactions.parquet SHA-256: `6b722066f8e21196f202934bff232ac5617d67ee0c7afccbfae8d3ad445c0e21`
- Profile rows: 200,000
- Profile bytes: 2,221,293
- Profile SHA-256: `3a02ed2ea5decfe3e32e844140ec1c5850e05271dda6fbfb2d274d19421ef894`

## Validation

- rows_scanned: 120,926,662
- valid_in_window_rows: 120,218,615
- null_customer_reference_rows: 0
- orphan_customer_reference_rows: 0
- null_booking_date_rows: 0
- rows_before_window: 0
- rows_after_window: 708,047
- null_amount_rows: 0
- nonpositive_amount_rows: 0
- unsupported_direction_rows: 0
- customer_day_groups_processed: 88,799,176

## Eligibility

- Eligible customers: 189,608
- Previous mixed-window estimate: 189,608
- Difference from previous estimate: +0

## Activity Bands

| Band | Customers |
| --- | ---: |
| `full` | 73,157 |
| `near_full` | 80,624 |
| `partial` | 35,827 |

## Transaction Tiers

| Tier | Customers | Minimum count | Maximum count |
| --- | ---: | ---: | ---: |
| `low` | 63,203 | 60 | 472 |
| `medium` | 63,203 | 472 | 736 |
| `high` | 63,202 | 736 | 1781 |

## Nine Proposed Strata

| Stratum | Customers | Proposed sample allocation |
| --- | ---: | ---: |
| `low|full` | 3,836 | 101 |
| `low|near_full` | 29,688 | 783 |
| `low|partial` | 29,679 | 783 |
| `medium|full` | 24,444 | 645 |
| `medium|near_full` | 33,987 | 896 |
| `medium|partial` | 4,772 | 126 |
| `high|full` | 44,877 | 1,183 |
| `high|near_full` | 16,949 | 447 |
| `high|partial` | 1,376 | 36 |

## Design assessment

- Empty strata: None
- Very small strata (<100 customers): None
- All non-empty strata receive a positive sample allocation: True
- 3 x 3 design ready without revision: True

Tied transaction counts that cross a tier boundary:

- Count 472 spans ['low', 'medium']; 244 eligible customers have that count.
- Count 736 spans ['medium', 'high']; 226 eligible customers have that count.

The output profile and runtime metrics remain local under ignored
`data/interim/` storage.
