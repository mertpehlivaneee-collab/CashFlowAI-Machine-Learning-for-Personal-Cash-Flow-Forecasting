# CashFlowAI Scope Change Decision

## Decision status

This document records the team's repository-level decision to change the active
project scope from small-business cash-flow forecasting to personal
bank-transaction cash-flow forecasting.

The migration is a project decision, not evidence of academic approval. The
existing proposal and weekly-plan documents remain historical. Any module or
assessment approval process required after a scope change must still be
completed by the team.

## Stage 04G implementation status

Preprocessing is complete under the official Volume x Frequency resampling V2
design:

- Eligible Private customers: 189,608
- Sampled customers: 5,000
- Fixed split: 3,500 train, 750 validation, 750 test
- Weekly panel rows: 509,855
- Forecasting feature rows: 469,855
- Approved predictors: 18
- Full transaction source schema: 20 columns

Model training, baseline evaluation, dashboard implementation and final
academic approval remain outstanding. The current model inputs are the V2
feature and split files under `data/interim/resampling_v2/`.

## Title and research question

### Previous title

CashFlowAI: Machine Learning for Small Business Cash-Flow Forecasting

### Current title

CashFlowAI: Machine Learning for Personal Cash-Flow Forecasting

### Original research question

How accurately can machine-learning models forecast the next week's net
bank-transaction cash flow for simulated small businesses compared with simple
forecasting methods?

### Current research question

How accurately can machine-learning models forecast the next week's net
bank-transaction cash flow for individual banking customers compared with
simple forecasting methods?

The target remains next-week net bank-transaction cash flow, not full accounting
cash flow. It is calculated from bank transaction credits minus debits in EUR.

## Why the scope changed

The comprehensive record-level analysis established the following evidence:

- `customers.parquet` contains exactly 200,000 customers.
- Every customer has the segment value `Private`.
- There are zero SME-labelled and zero Corporate-labelled customer rows.
- Customer identifiers are non-null and unique across those 200,000 rows.
- All customer references in transactions and every product/balance table
  match the available customer table.
- No table contains an alternative authoritative SME or business
  classification.
- The data dictionary claims 20,000 SME and 1,000 Corporate customers, but
  those populations are absent from the supplied export.
- Transaction row counts and several product-table row counts also differ from
  their dictionary claims, indicating that the export is not the full
  population described by the dictionary.

The absence of SME records cannot be repaired through joining because there
are no orphan customer identifiers that could expose a hidden SME population.
Transaction amounts, product ownership, legal-entity codes and identifier
patterns are not authoritative segment labels and must not be used to relabel
Private customers.

The supporting evidence is preserved in:

- [SME feasibility report](../../reports/data_inspection/sme_feasibility.md)
- [SME feasibility summary](../../reports/data_inspection/sme_feasibility.json)
- [Comprehensive dataset analysis](../../reports/data_inspection/comprehensive_dataset_analysis.md)
- [Comprehensive structured findings](../../reports/data_inspection/comprehensive_dataset_analysis.json)

## Why the dataset supports personal cash-flow forecasting

The dataset provides a defensible basis for the revised scope:

- The customer table contains 200,000 non-null, unique Private customer
  identifiers.
- `transactions.parquet` contains 120,926,662 financial events.
- The transaction schema contains the required customer reference, booking
  date, EUR amount and credit/debit direction.
- Transaction dates cover 731 distinct days from 2024-01-01 through
  2025-12-31.
- Transaction customer references have complete overlap with the customer
  table: 120,926,662 matching rows, zero null references and zero orphans.
- Core transaction fields are complete: `amount_eur` contains no nulls, zeros
  or negative amounts, while `book_date` and `dc_indicator` contain no nulls.

These facts support forecasting individual customers' bank-transaction cash
flow, subject to eligibility, history-length and data-quality checks.

## Revised methodology

The forecasting design uses a single global panel time-series regression
model:

The official model is a single global panel time-series regression model over
the fixed, deterministic 5,000-customer subset of the full available customer
population. It uses customer-disjoint partitions, seed `202401`, both 2024 and
2025 history, strict past-only predictors, and evaluation on previously unseen
customers rather than future-year generalization. At least two simple
forecasting baselines and one global model will use MAE and RMSE, with
per-customer error distributions. Negative weekly net cash flow does not prove
insufficient account balance. The reproducible forecasting pipeline and
dashboard remain planned deliverables after model implementation.

1. Build an eligible panel of Private customers with valid customer
   identifiers, complete core transaction fields and enough observed history
   for lag construction and evaluation. The eligible population is 189,608;
   the official modelling sample is the fixed 5,000-customer V2 sample.
2. Define the prediction target as next-week net bank-transaction cash flow in
   EUR:

   `net_cash_flow_week = sum(amount_eur where dc_indicator = C)
   - sum(amount_eur where dc_indicator = D)`

3. Train one global machine-learning regression model across the panel,
   allowing information to be pooled across customers while retaining
   customer-level temporal histories.
4. Partition customers into disjoint training, validation and test groups
   using seed `202401` and the frozen ratio 3,500/750/750.
5. Retain both 2024 and 2025 information within the training population,
   subject to strict past-only feature construction. A predictor may use only
   information available before the target week for the same prediction
   origin.
6. Compare at least two simple forecasting baselines with the global
   machine-learning model. Candidate baselines include a previous-week
   forecast and a historical mean or seasonal reference; the final baseline
   definitions will be frozen before evaluation.
7. Calculate MAE and RMSE on identical customer-disjoint validation and test
   predictions for every method.
8. Report overall performance, per-customer error distributions, baseline
   comparisons and limitations.

Customer-disjoint evaluation tests how well the fitted global relationship
generalizes to previously unseen customers. It is not a future-year
generalization test: validation and test customers may contribute observations
from both 2024 and 2025. A future-year claim would require a separate
chronological holdout and must not be inferred from this design.

The V2 customer sample, customer-disjoint partitions, weekly panel and feature
dataset have been built and independently audited. No model, baseline result
or dashboard feature is implemented yet.

### Data and eligibility requirements

The original model data sources are `customers.parquet` and
`transactions.parquet`. Current model training must use the derived V2 files:

- `forecasting_features.parquet`
- `split_manifest.parquet`

Other product and balance tables are optional. They may be included only after
documenting:

- The exact field and customer-level linkage.
- Whether the information would have been available at the forecast origin.
- How monthly or snapshot data will be aligned without future information.
- How joins or aggregation will avoid multiplying transaction rows.

The frozen eligibility rule is:

- Exact Private segment.
- At least 50 complete-window transactions.
- At least 26 active complete weeks.
- At least 180 observed calendar days from first to last transaction.
- Activity in both 2024 and 2025.

These rules yield 189,608 eligible Private customers. Eligibility thresholds
were fixed before model evaluation and are not selected from model errors.

### Target interpretation

Negative weekly net cash flow means that debits are forecast to exceed credits
for that customer-week. It is not evidence of an insufficient account balance
and is not equivalent to an overdraft. Account-balance tables are not part of
the initial model and would require separate availability and leakage analysis
if considered later.

## Evaluation and leakage controls

- All features at forecast origin must use information available before the
  target week.
- Training, validation and test partitions must be disjoint at the customer
  level. No customer may appear in more than one partition.
- Assignment of customers to partitions must use a documented deterministic
  seed so the split is reproducible.
- The partition ratios are fixed at 3,500/750/750 before model comparison.
- Observations from both 2024 and 2025 may appear in the training population;
  however, every per-customer prediction origin must use only preceding
  information.
- Scaling, feature selection and model selection must be fitted using only the
  training partition.
- Baselines and machine-learning models must use the same target definition,
  evaluation periods and metric calculation.
- Per-customer results and common aggregate results must both be reported.
- Missing weeks and zero-flow weeks must be handled by a documented rule rather
  than dropped inconsistently.
- Results on synthetic banking data must not be presented as evidence of
  real-world personal financial forecasting performance.

## Reused project components

The migration preserves:

- The `cashflowai` package and existing folder architecture.
- Archive inventory and integrity controls.
- Parquet metadata inspection scripts and reports.
- SME feasibility analysis as historical decision evidence.
- Comprehensive eight-table profiling and relationship verification.
- Existing tests, deterministic reporting conventions and README verification
  commands.
- The local PyArrow/pytest environment and pinned dependencies.
- Git history and the existing remote repository.

## Deliverables and milestones

The deliverables remain technical documentation, a public project portfolio, a
reproducible forecasting pipeline, an evaluation report, a dashboard that
shows predictions and aggregate metrics, and the final presentation/viva.
Week numbers follow the existing project schedule; no calendar dates are
invented here.

| Week | Current-scope milestone | Primary responsibility | Exit condition |
| ---: | --- | --- | --- |
| 2 | Confirm revised scope and dataset readiness | All; Mert leads data evidence | Scope record reviewed; dataset limitations and SME evidence preserved |
| 3 | Define the eligible Private-customer panel and build reproducible transaction preparation | Mert, with Rahul review | Documented eligibility rules; versioned cleaning and weekly target construction |
| 4 | Explore the weekly panel and freeze customer-disjoint partitions and feature policy | Mert and Rahul; Mekha reviews | Deterministic seed and ratios documented; missing-week and leakage rules fixed |
| 5 | Implement at least two simple baselines and past-only panel features | Rahul, with Mert review | Reproducible baseline results and frozen feature specification |
| 6 | Train one global machine-learning model on the eligible panel | Rahul, with Mert and Mekha review | Reproducible model-comparison draft without leakage |
| 7 | Evaluate on unseen customers and begin dashboard integration | Rahul and Mekha | MAE/RMSE results, per-customer error distributions and first integrated forecast view |
| 8 | Finalize model comparison and test integrated prototype | Rahul and Mekha | Evaluation report, limitations and working demo |
| 9 | Finalize portfolio, tests and presentation evidence | Mekha and all | Public repository and reproducible artefacts |
| 10 | Verification and portfolio buffer | All | Independent rerun and review findings addressed |
| 11 | Reflection and viva preparation | All | Individual reflections and group rehearsal complete |

## Team responsibility changes

- Mert Pehlivan continues to lead data engineering and quality. The work
  changes from the historical SME scope to building the full eligible
  Private-customer panel, reproducible weekly target construction and
  data-quality controls.
- Rahul Ravi continues to lead forecasting and evaluation. The work changes
  from the historical per-SME design to one customer-level global panel model,
  customer-disjoint validation and per-customer error reporting while retaining
  baseline comparison and MAE/RMSE.
- Mekha Molly Raju continues to lead dashboard, integration and portfolio. The
  interface and reports must identify customers using non-sensitive labels or
  customer codes, not expose raw identifiers, and communicate synthetic-data
  limitations.
- All members remain jointly responsible for methodology review, ethics,
  limitations, task-board updates and contribution evidence.

## Historical versus current documents

The following are historical evidence and must remain unedited:

- `CashFlowAI_Final_Project_Proposal.docx`
- `CashFlowAI_Final_Project_Proposal.pdf`
- `CashFlowAI_Task_Division_Weekly_Plan.docx`
- Existing Task 2A, Task 2B, Task 2C-1 and comprehensive analysis reports
- Existing inspection scripts whose names, comments and outputs preserve the
  original SME investigation

This decision document, the README, and the V2 methodology and data dictionary
are current references. Historical reports may describe SME feasibility or
earlier sampling designs because they record evidence available before later
migrations.

## Known limitations

- The dataset is synthetic and covers a short historical window.
- The target is bank-transaction cash flow, not a complete accounting view.
- Some customers may have sparse or irregular weekly activity.
- The existing export is a partial population relative to the data dictionary.
- Transaction account identifiers have no supplied account dimension.
- Customer dates contain known inconsistencies, and transaction context fields
  contain missing values.
- The GitHub repository was renamed to
  `CashFlowAI-Machine-Learning-for-Personal-Cash-Flow-Forecasting`, and the
  Stage 04G implementation commit was pushed successfully.
- The original proposal and weekly plan still carry the old scope until any
  formally required replacement documents are prepared and approved.

## Academic approval and resubmission

No tutor or module-leader approval of this revised scope is asserted by this
repository migration.

The team must confirm with the module leader whether the revised title and
research question require:

- A formal proposal amendment or resubmission.
- Updated assessment-declaration text.
- A new project-board or portfolio notice.
- Reapproval before forecasting implementation begins.

The effective rule is that repository work follows the revised scope, while
the academic record must not be represented as approved until the team obtains
and records that approval.

## Change control

Future analytics should use the current title and research question. Historical
files should not be rewritten to match the new wording. If the scope changes
again, create another decision record rather than deleting this one.
