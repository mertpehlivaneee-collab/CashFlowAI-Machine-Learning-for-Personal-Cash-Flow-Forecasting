# Stage 04G Final Closure Audit

## Final status

**PASS.**

Every required Stage 04G phase has passed:

- Preprocessing integrity
- V2 documentation and default paths
- Git and GitHub closure
- Downloads handover
- Plain-English report and PDF
- Final validation and test suite

No model training was started.

## Final preprocessing evidence

| Check | Result |
| --- | ---: |
| Eligible customers | 189,608 |
| Sample customers | 5,000 |
| Train customers | 3,500 |
| Validation customers | 750 |
| Test customers | 750 |
| Split customer overlap | 0 |
| Transactions | 3,122,607 |
| Panel rows | 509,855 |
| Zero-activity weeks | 13,330 |
| Feature rows | 469,855 |
| Approved predictors | 18 |

Feature rows by split:

- Train: 328,369
- Validation: 70,609
- Test: 70,877

## Output fingerprints

| Artifact | SHA-256 |
| --- | --- |
| `sampled_transactions.parquet` | `af57ff6293ebeccd8a176d939e5ecab7a637f069fa6da199d73fe4b181d7a40a` |
| `sampled_customers.parquet` | `915dac605617ed7fdb8415419ef24bc39d68df2bf95df543fe2ca0765345a774` |
| `customer_week_panel.parquet` | `f91c25fc7a3a34ffba0fe22e51f0f50a386dd8591d2eb49b4f772d5f89b4a9bc` |
| `forecasting_features.parquet` | `bffa3941fcf54fe3688d5d9016c612f56d0da36fe46fbc9c38832031d63bddc7` |

`preprocessing_completion_manifest.json` current SHA-256:

`396fa0b8d9392696021ee4d563b9744a4a7a2f4777173b46e1a7de21deac6dce`

Every output, metadata file and report referenced by that manifest exists and
matches its recorded size and hash.

## Schema and reconciliation

- The transaction file has exactly all 20 source columns.
- Column names, order, Arrow types and nullability match the source.
- Raw Parquet physical types and converted/logical metadata match the source.
- Every one of the 3,122,607 selected source rows matches the output by all 20
  values and source order.
- Credit total: 403,148,993.7184751 EUR.
- Debit total: 182,927,921.9887722 EUR.
- Profile-to-transaction monetary difference: 0 EUR.
- Transaction-to-panel monetary difference: 0 EUR.
- Repeated transaction IDs remain preserved.

## Feature and leakage evidence

- All 469,855 feature rows were independently recomputed with a separate
  implementation.
- No feature mismatch was found.
- The maximum floating-point difference was `1.818989404e-12`.
- All 18 approved predictors are present.
- Customer ID, split, stratum, full-history sampling measures and target
  financial values are excluded from predictors.
- Counterfactual future-value tests passed at origins 7, 20, 50, 80 and 100.
- Panel and feature outputs reproduced identical hashes in repeated builds.

## Documentation and active defaults

Completed active documentation:

- `README.md`
- `docs/data/resampling_v2_methodology.md`
- `docs/data/v2_data_dictionary.md`
- `docs/project_management/architecture_and_data_flow.md`
- `docs/project_management/reproduction_instructions.md`
- `docs/project_management/scope_change_decision.md`

The active extraction, weekly-panel and feature-generation modules now default
to V2 paths. Historical scripts and reports remain explicit legacy records.
No future model-training documentation identifies the old 8-column sample as
the current model input.

## Tests

```text
111 passed in 11.32s
```

The suite includes:

- Stage 04G documentation and active V2 default-path checks
- Full transaction schema and raw Parquet metadata checks
- Sampling, extraction, panel and feature regression tests
- Fingerprint, reconciliation, determinism and leakage tests

## Git and GitHub

Repository:

`https://github.com/mertpehlivaneee-collab/CashFlowAI-Machine-Learning-for-Personal-Cash-Flow-Forecasting`

- Branch: `main`
- Pre-Stage-04G remote commit: `36223a5423e221add04cf86b508bba290cf76537`
- Main Stage 04G commit: `b1367d34bc9e28bbb95e0a225d893654439f7609`
- Closure-documentation commit: `d9fd9d223b2a12777e4d1ba9f13e76c7638165d2`
- Push: normal non-force push, successful
- Repository rename: successful
- Authenticated account: `mertpehlivaneee-collab`
- Repository permission: Administrator

The remote `main` branch points to the closure-documentation commit before the
final consistency-refresh commit.

The remote tree contains no Parquet, archive, virtual-environment or extracted
source-data files. Only directory placeholders under `data/` are tracked.

This final status refresh is committed in the immediate follow-up documentation
commit.

## Downloads handover

Destination:

`C:\Users\user4\Downloads\CashFlowAI_Handover`

Final inventory:

- Files: 26
- Total size: 173,619,036 bytes
- Model inputs: forecasting features and split manifest
- Reference data: panel, transactions, customers, sample and profile
- Documentation: README, methodology, data dictionary, audits and PDF
- Checksums: `SHA256SUMS` and `handover_manifest.json`

Verification:

- All 24 manifest payload entries match their recorded size and hash.
- Every line in `SHA256SUMS` matches the copied file.
- PDF exists and begins with `%PDF`.
- PDF size: 161,818 bytes.
- Raw 3.35 GB transaction source is absent.
- Historical correction snapshot is absent.

Checksum-file fingerprints:

- `handover_manifest.json`:
  `21c7fa830af91a2a34ac01187c769f775ce1308cc81ea3ba737ca998040bb57d`
- `SHA256SUMS`:
  `ed98a853fd23556553063af71198b58941f37c818392483ae7f186bb538a2602`

Earlier handover builds were preserved as:

- `CashFlowAI_Handover_version_20261123_001`
- `CashFlowAI_Handover_version_20261123_002`
- `CashFlowAI_Handover_version_20261123_003`

## Protected artifacts

Verified unchanged:

- Original V1 canonical sample, split, transactions, customers, panel and
  features
- Stage 04E V2 profile, sample and split manifests
- Historical independent-audit and schema-correction reports
- Pre-correction snapshot under `data/interim/snapshots/`

## Remaining limitations

- The data are synthetic.
- The sample is 5,000 of 189,608 eligible customers.
- Customer-disjoint evaluation is not future-year evaluation.
- The target is transaction cash flow, not account balance or full accounting
  cash flow.
- Atomic output publication is per file rather than one transactional
  multi-file commit.
- Model baselines, LightGBM, evaluation metrics and the dashboard remain future
  work.

## Closure declaration

Stage 04G is complete. Preprocessing can be treated as frozen for model
development, subject only to future documented changes and their own audits.

**GO to Stage 05 model implementation.**
