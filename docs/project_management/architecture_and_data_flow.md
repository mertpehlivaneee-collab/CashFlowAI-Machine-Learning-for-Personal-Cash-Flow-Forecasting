# Architecture and Data Flow

## Active pipeline

```text
LabX source Parquet
    |
    +-- customers.parquet
    +-- transactions.parquet (20 columns)
            |
            v
Full-population customer profiling
    |
    v
189,608 eligible Private customers
    |
    v
Monetary-volume x frequency tertiles
    |
    v
Nine population strata
    |
    v
Deterministic 5,000-customer Hamilton sample
    |
    v
Frozen 3,500 / 750 / 750 customer split
    |
    v
20-column sampled transaction extraction
    |
    v
Customer-week panel
    |
    v
469,855 forecasting rows with 18 predictors and one-week target
```

## V2 directory

All generated V2 files are under:

`data/interim/resampling_v2/`

Core artifacts:

- `eligible_customer_profile.parquet`
- `sample_manifest.parquet`
- `split_manifest.parquet`
- `sampled_transactions.parquet`
- `sampled_customers.parquet`
- `customer_week_panel.parquet`
- `forecasting_features.parquet`
- metadata and completion files

The entire intermediate directory is Git-ignored.

## Stage boundaries

### Stage 04E

- Full eligible population profiling
- Volume and frequency measures
- Tertiles and nine strata
- 5,000-customer sample
- Customer-disjoint split

### Stage 04F

- Transaction extraction
- Weekly aggregation
- Eight-week feature construction
- Initial provenance and audit

### Stage 04F-H

- Corrected transaction artifact from 8 to all 20 source columns
- Full raw Parquet schema preservation
- Downstream rebuild and numerical invariance checks

### Stage 04G

- Final integrity checks
- Active V2 documentation
- Handover package
- Git/GitHub closure subject to approval

## Data ownership

- Raw and extracted source data remain local.
- Parquet outputs remain local and Git-ignored.
- Small sanitized reports and documentation are trackable.
- Customer identifiers must not appear in public reports.
- The handover package may contain customer-level model inputs because it is a
  local, controlled deliverable outside Git.

## Future model layer

Planned model inputs:

- `forecasting_features.parquet`
- `split_manifest.parquet`

Planned model logic:

1. Load only approved predictors and required identification fields.
2. Fit at least two baselines.
3. Fit one global LightGBM regression model.
4. Compare models with MAE and RMSE on identical validation and test rows.
5. Report aggregate and per-customer errors.
6. Feed predictions and aggregate metrics into the dashboard.

No model code or metrics are claimed as complete in Stage 04G.

## Leakage boundary

```text
weeks <= origin t   -> predictors
week     = t + 1    -> target
weeks >  t + 1      -> unavailable to the current prediction
```

Sampling measures use full observed history and are retrospective design
variables only. They are not model predictors.
