# CashFlowAI: Machine Learning for Personal Cash-Flow Forecasting

CashFlowAI is an academic forecasting project built on a synthetic LabX banking
dataset. It asks:

> How accurately can machine-learning models forecast the next week's net
> bank-transaction cash flow for individual banking customers compared with
> simple forecasting methods?

The target is weekly EUR credits minus debits in a bank-transaction view. It is
not a full accounting cash-flow statement. Negative net cash flow means debits
exceed credits; it does not prove that the customer had an insufficient
account balance or an overdraft.

The current modelling design is a **single global panel time-series regression
model** trained across the fixed 5,000-customer V2 sample, selected from the
full available customer population that satisfies the frozen eligibility rule.
Eligible records are Private customers only. The customer-disjoint train,
validation and test partitions use a deterministic seed and retain both 2024
and 2025 observations under past-only feature construction. Evaluation measures
transfer to previously unseen customers, not future-year generalization.
Planned comparisons include at least two simple forecasting baselines and one
global machine-learning model using MAE and RMSE, with overall results,
per-customer error distributions, a reproducible forecasting pipeline and a
dashboard.

Negative weekly net cash flow means weekly debits exceed weekly credits. It
does not prove an insufficient account balance.

Model training and test evaluation are complete locally. The frozen V2
preprocessing artifacts remain unchanged; model-development details and
execution evidence are documented in the modeling reports.

GitHub repository:
`https://github.com/mertpehlivaneee-collab/CashFlowAI-Machine-Learning-for-Personal-Cash-Flow-Forecasting`

## Final delivery releases

The completed primary project package is published as:

- [CashFlowAI Primary Final Delivery](https://github.com/mertpehlivaneee-collab/CashFlowAI-Machine-Learning-for-Personal-Cash-Flow-Forecasting/releases/tag/v1.0-primary-final)

An independent spare/alternative project was also completed for next-week
cash-flow anomaly-risk classification. It is explicitly labeled as a spare
branch and does not replace the primary research question:

- [Spare repository](https://github.com/mertpehlivaneee-collab/CashFlowAI-Spare-Cash-Flow-Anomaly-Detection)
- [CashFlowAI Spare Final Delivery](https://github.com/mertpehlivaneee-collab/CashFlowAI-Spare-Cash-Flow-Anomaly-Detection/releases/tag/v1.0-spare-final)

The primary release contains the tuned LightGBM forecasting model, held-out
test evidence, Streamlit dashboard, reports and presentation. The spare release
contains a tuned non-deep-learning anomaly classifier, a separate dashboard,
technical report and evaluation evidence.

## Team and portfolio status

- Team number: **HUMAN CONFIRMATION REQUIRED**
- Team members: Mekha Molly Raju, Mert Pehlivan, Rahul Ravi
- Actual contribution percentages: **HUMAN CONFIRMATION REQUIRED**
- Module: Artificial Intelligence Group Project (`UFCE7W-18-M`)
- Academic year: 2026-2027

AI-assisted implementation is acknowledged. Individual first-person
reflections and verified contribution statements remain student-authored
human actions.

## Headline model result

| Method | Validation MAE | Test MAE | Test RMSE |
| --- | ---: | ---: | ---: |
| Selected LightGBM reference | 738.48 EUR | 730.997 EUR | 1630.175 EUR |
| Zero baseline (strongest validation baseline) | 883.97 EUR | 889.070 EUR | 1865.357 EUR |

The selected validation candidate is the uncalibrated full 18-feature global
LightGBM reference. It improves test MAE against the strongest simple
zero baseline by approximately 17.78%. The result is a synthetic-data,
customer-disjoint evaluation and is not evidence of future-year reliability.

## Annotated portfolio table of contents

| Artefact | Description | Contributor evidence |
| --- | --- | --- |
| [README](README.md) | Portfolio home, scope and headline results | Team |
| [V2 methodology](docs/data/resampling_v2_methodology.md) | Frozen sampling, calendar, split and leakage contract | Technical team evidence |
| [V2 data dictionary](docs/data/v2_data_dictionary.md) | Field definitions and model-input contract | Technical team evidence |
| [Model pipeline](scripts/run_modeling_pipeline.py) | Baselines, grouped CV, Optuna, LightGBM, evaluation | Technical team evidence |
| [Optimization summary](reports/modeling/optimization_summary.md) | Actual optimization and test results | Technical team evidence |
| [Additional model experiments](reports/modeling/additional_model_experiments.md) | XGBoost and CatBoost comparisons, retained as exploratory evidence | Technical team evidence |
| [Predictions and manifest](reports/modeling/deployment_manifest.json) | Canonical dashboard/evaluation source of truth | Technical team evidence |
| [Dashboard](app.py) | Six-page local Streamlit application with experimental CSV upload | Technical team evidence |
| [Tests](tests) | Preprocessing, modeling, data contract and dashboard tests | Technical team evidence |
| [Final technical report](reports/final/CashFlowAI_Final_Technical_Report.md) | Full project report and limitations | Human review required |
| [Current state formal report](reports/final/CashFlowAI_Current_State_Formal_Report.pdf) | Concise verified results, figures and quality status | Technical team evidence |
| [Handover integration report](reports/final/CashFlowAI_Handover_Integration_Formal_Report.pdf) | XGBoost/CatBoost, upload parity and integration findings | Technical team evidence |
| [Presentation](presentation/CashFlowAI_Group_Presentation.pptx) | Group presentation deck and speaker plan | Human review required |
| [Assessment compliance](docs/assessment/assessment_compliance_matrix.md) | Rubric-to-evidence mapping | Human confirmation required |
| [Reflection templates](docs/assessment/reflection_template.md) | Student-authored reflection prompts | Human authoring required |

## Dashboard

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The application loads saved predictions and model manifests only. It does not
retrain a model or require the 3.35 GB original transaction file.

### Upload Transactions

The dashboard includes an experimental `Upload Transactions` page. It accepts a
transaction CSV with `customer_id` (or `client_id_fk`), `book_date`,
`amount_eur`, and `dc_indicator`. It builds Monday-Sunday weekly features and
uses the saved CatBoost experiment model to forecast the following week's net
cash flow for each eligible uploaded customer.

Use the synthetic example:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Then upload `cashflowai_sample_transactions.csv`. Do not upload real personal
banking data. Upload predictions are experimental because the CatBoost model
uses 20 input fields rather than the 18-field primary LightGBM contract and was
evaluated after the primary test split had already been opened.

Feature parity against the original weekly feature pipeline is checked with:

```powershell
.\.venv\Scripts\python.exe -B scripts\check_upload_feature_parity.py
```

The deterministic parity check compares all 20 upload features with a verified
training row. See
[upload feature parity](reports/data_inspection/upload_feature_parity.md).

Screenshots:

- `reports/figures/dashboard/overview.png`
- `reports/figures/dashboard/customer_forecast.png`
- `reports/figures/dashboard/model_performance.png`
- `reports/figures/dashboard/model_explainability.png`
- `reports/figures/dashboard/about_and_methodology.png`

## Final handover

The single final package is published at:

`C:\Users\user4\Downloads\CashFlowAI_Final_Delivery`

The files most often needed are:

| Need | File in final delivery |
| --- | --- |
| Prepared global model dataset | `02_Model_Inputs/forecasting_features.parquet` |
| Precomputed fixed split | `02_Model_Inputs/split_manifest.parquet` |
| Weekly reference panel | `02_Model_Inputs/customer_week_panel.parquet` |
| Selected trained LightGBM | `03_Trained_Model/lgbm_full18.txt` |
| Predictions and metrics | `04_Results/` |
| Final report | `05_Academic_Documents/CashFlowAI_Final_Technical_Report.pdf` |
| Presentation | `06_Presentation/CashFlowAI_Group_Presentation.pdf` |
| Launch script | `01_Application/run_dashboard.ps1` |
| Integrity evidence | `08_Checksums/SHA256SUMS` and `handover_manifest.json` |

For training or retraining, use `forecasting_features.parquet`. The
`sampled_transactions.parquet` file is the corrected reference extract and is
not itself the prepared model table. The original 3.35 GB source transaction
file is not included.

## Active documentation

- [V2 methodology](docs/data/resampling_v2_methodology.md)
- [V2 data dictionary](docs/data/v2_data_dictionary.md)
- [Data-flow architecture](docs/project_management/architecture_and_data_flow.md)
- [Reproduction instructions](docs/project_management/reproduction_instructions.md)
- [Scope decision](docs/project_management/scope_change_decision.md)
- [V2 sampling report](reports/data_inspection/resampling_v2_methodology.md)
- [V2 preprocessing summary](reports/data_inspection/resampling_v2_preprocessing_summary.md)
- [Independent Stage 04F audit](reports/audits/stage_04f_independent_audit.md)
- [Full-schema correction](reports/audits/stage_04f_schema_correction.md)
- [Plain-English project status and roadmap](reports/stage_04g_project_status_and_roadmap.md)

The original proposal, SME feasibility reports, and pre-V2 specifications are
retained as historical evidence. When a historical document conflicts with
the V2 documentation above, the V2 document is current.

Accepted historical evidence and pre-V2 specifications:

- `reports/data_inspection/customer_distribution_analysis.json`
- `reports/data_inspection/customer_distribution_analysis.md`
- `docs/data/table_usage_decision.md`
- `docs/data/forecasting_dataset_specification.md`
- `docs/data/preprocessing_specification.md`

## Dataset

The source archive is `synthetic_banking.tar.gz`. Its extracted source files
are under `synthetic_banking/student_export/`. Both the archive and extracted
directory are local-only and Git-ignored.

Key source facts:

- Customers: 200,000
- Source transactions: 120,926,662
- Customer segment in the supplied export: Private only
- Eligible customers: 189,608
- Calendar coverage: 2024-01-01 through 2025-12-31
- Complete Monday-Sunday modelling weeks: 104, ending 2025-12-28
- Excluded partial tail: 2025-12-29 through 2025-12-31

The transaction source has 20 columns. The corrected V2 extracted transaction
artifact preserves all 20 names, types, nullability and row values.

The source model tables are `customers.parquet` and `transactions.parquet`.

## Eligibility

The frozen eligibility rule is:

- `segment` is exactly `Private`
- At least 50 complete-window transactions
- At least 26 active complete weeks
- First-to-last observed history of at least 180 calendar days
- Activity in both 2024 and 2025

This produces 189,608 eligible Private customers.

## Sampling design

The official V2 sample uses 5,000 customers selected from the eligible
population.

Each customer is profiled using:

```text
total_monetary_volume_eur =
    total_credit_eur + total_debit_eur

observed_week_count =
    104 - first_observed_week_index

transactions_per_observed_week =
    transaction_count / observed_week_count
```

Zero-activity weeks after first observation remain in the frequency denominator.
Net cash flow is not used to define monetary volume.

Population-derived tertiles create nine groups:

| Monetary volume | Transaction frequency |
| --- | --- |
| low | low, medium, high |
| medium | low, medium, high |
| high | low, medium, high |

The exact thresholds are documented in the
[V2 methodology](docs/data/resampling_v2_methodology.md). Proportional Hamilton
largest-remainder allocation determines each cell's sample count. Customers are
selected deterministically using seed `202401` and SHA-256 ordering.

The fixed customer-disjoint split is:

- Train: 3,500 customers
- Validation: 750 customers
- Test: 750 customers

## Weekly forecasting dataset

Weekly credit, debit and net flow are:

```text
weekly_credit_eur = sum(amount_eur where dc_indicator = "C")
weekly_debit_eur  = sum(amount_eur where dc_indicator = "D")
weekly_net_eur    = weekly_credit_eur - weekly_debit_eur
```

For forecast origin week `t`, the target is week `t + 1`:

```text
target_net_eur = weekly_net_eur[t + 1]
```

The feature dataset requires eight complete weeks of history. It contains 18
approved predictors:

1. `lag_1_net_eur`
2. `lag_2_net_eur`
3. `lag_4_net_eur`
4. `lag_8_net_eur`
5. `rolling_2_mean_eur`
6. `rolling_4_mean_eur`
7. `rolling_8_mean_eur`
8. `rolling_8_std_eur`
9. `credit_sum_2_eur`
10. `credit_sum_4_eur`
11. `debit_sum_2_eur`
12. `debit_sum_4_eur`
13. `active_day_count_2w`
14. `active_week_count_8w`
15. `origin_week_of_year`
16. `origin_month`
17. `target_week_of_year`
18. `target_month`

Customer ID, split label, stratum, full-history sampling measures and target
cash-flow values are metadata or posterior outcomes, never predictors.

## Final V2 preprocessing outputs

Model training must use:

- `data/interim/resampling_v2/forecasting_features.parquet`
- `data/interim/resampling_v2/split_manifest.parquet`

Current fingerprints:

| Artifact | SHA-256 |
| --- | --- |
| `sampled_transactions.parquet` | `af57ff6293ebeccd8a176d939e5ecab7a637f069fa6da199d73fe4b181d7a40a` |
| `sampled_customers.parquet` | `915dac605617ed7fdb8415419ef24bc39d68df2bf95df543fe2ca0765345a774` |
| `customer_week_panel.parquet` | `f91c25fc7a3a34ffba0fe22e51f0f50a386dd8591d2eb49b4f772d5f89b4a9bc` |
| `forecasting_features.parquet` | `bffa3941fcf54fe3688d5d9016c612f56d0da36fe46fbc9c38832031d63bddc7` |

Final counts:

- Extracted transactions: 3,122,607
- Panel rows: 509,855
- Explicit zero-activity weeks: 13,330
- Feature rows: 469,855
- Train feature rows: 328,369
- Validation feature rows: 70,609
- Test feature rows: 70,877

The completion marker is
`data/interim/resampling_v2/preprocessing_completion_manifest.json`.
Customer-level Parquet outputs remain Git-ignored.

## Leakage prevention

- Every predictor uses only weeks at or before its forecast origin.
- The target is strictly the following week.
- Target cash-flow fields are excluded from the predictor allow-list.
- Customer-disjoint partitions prevent validation or test customers from
  appearing in training.
- Scaling, imputation and model selection must be fitted on training data only.
- Full-history sampling measures are retrospective and must not enter models.

The independent audit recomputed every feature row and performed counterfactual
future-value tests at multiple origins. No leakage was found.

## Environment

The validated local environment uses Python 3.14.9, PyArrow 23.0.1 and pytest
9.0.2.

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q
```

Create `.venv` only when a local environment does not already exist:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

## Reproduction

The complete sequence is documented in
[reproduction instructions](docs/project_management/reproduction_instructions.md).
The V2 downstream rebuild is:

```powershell
.\.venv\Scripts\python.exe -B scripts\build_resampling_v2_downstream.py
```

It expects the Stage 04E profile and manifests under
`data/interim/resampling_v2/`. It verifies source and manifest fingerprints,
extracts transactions, builds the weekly panel and features, runs validation,
and writes the completion manifest last.

The modeling/evaluation pipeline is:

```powershell
.\.venv\Scripts\python.exe -B scripts\run_modeling_pipeline.py --skip-optuna
```

## Remaining work

- Review the new XGBoost, CatBoost and upload experiments before final academic
  integration
- Team completion of manual dashboard acceptance
- Student confirmation of team number and contribution percentages
- Student-authored reflective reports
- Module-leader confirmation of scope amendment and date discrepancies
- Final Moodle submission and viva attendance

## Limitations

- The dataset is synthetic.
- The sample contains 5,000 of 189,608 eligible customers.
- Customer-disjoint evaluation measures generalization to unseen customers,
  not future-year generalization.
- The target excludes balances, loans and other accounting information.
- Some source context fields contain nulls.
- Transaction account identifiers have no complete account dimension.
- The analysis is not a live banking or credit-decision system.

## Historical work

SME feasibility work, old 8-column extraction results, and original frozen
specifications remain in repository history and reports. They document why the
scope and sampling design changed and are not instructions for future model
training.

## Dependencies

- `pyarrow==23.0.1`
- `pytest==9.0.2`
- `lightgbm==4.7.0`
- `optuna==5.1.0`
- `streamlit==1.67.0`
- `plotly==7.2.0`
- `shap==0.54.1`
- `catboost==1.2.10`
- `xgboost==3.4.1`
- `python-pptx==1.0.2`
- `python-docx==1.2.0`

DuckDB is not required. pandas is used only for the bounded model feature table
and dashboard summaries; the original raw transaction source is processed with
PyArrow.
