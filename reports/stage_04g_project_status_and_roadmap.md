# CashFlowAI Project Status and Roadmap

## 1. What CashFlowAI is

CashFlowAI is a student project that studies whether machine learning can
predict a person's next-week bank cash flow.

The project uses bank-transaction records. For each customer and week, it adds
up money entering the account and subtracts money leaving the account. It then
asks whether the next week's result can be forecast from earlier weeks.

The project is not a banking product. It is an academic test of forecasting
methods on synthetic data.

## 2. Why personal cash flow matters

People receive income and pay bills at different times. A person may have
enough money over a month but still run low in a particular week. A useful
forecast could help someone see an upcoming low-cash-flow period.

The project measures transaction cash flow only. It does not know the full
account balance, savings, debts, credit limits or whether a payment will bounce.

## 3. What the project will and will not do

The project will:

- Use synthetic banking transactions.
- Forecast next-week net transaction cash flow in EUR.
- Compare a global machine-learning model with simple baselines.
- Measure errors on customers not used to fit the model.
- Show aggregate results and per-customer error patterns.

The project will not:

- Access real customer data.
- Predict a full accounting cash-flow statement.
- Decide whether someone should receive credit.
- Claim that low transaction cash flow proves an overdraft.
- Use future information to forecast the past.

## 4. Dataset and reason for choosing it

The selected LabX synthetic export contains:

- 200,000 customers
- 120,926,662 transaction rows in the full source file
- 120,218,615 transactions in the complete study weeks
- Only Private customer labels

The earlier project idea used small businesses. Analysis showed that the export
had no authoritative small-business or Corporate labels. Relabelling Private
customers would have been unsupported. The team therefore changed the project
to personal cash-flow forecasting.

The proposal documents still contain the old scope and remain historical. Any
formal academic amendment still needs team and module confirmation.

## 5. How the large dataset was handled

The project avoids loading the 3.35 GB source transaction file into pandas or
into one full in-memory table.

PyArrow reads transactions in bounded batches. Customer totals, weekly totals
needed for sampling, and quality checks are accumulated while each batch is
processed. Only selected rows and aggregated outputs are written.

The source file is never edited.

## 6. Why only 5,000 customers were selected

The eligible population contains 189,608 customers. Processing every customer
through every downstream step would be expensive for the project environment
and would make repeated audits more difficult.

The team selected exactly 5,000 customers using a documented deterministic
method. This gives a manageable local dataset while keeping a broad mix of
customer activity.

The sample is not the whole population. This is an important limitation.

## 7. How the nine customer groups work

Two population measures are used:

### Monetary volume

This is all credits plus all debits:

```text
total_monetary_volume_eur =
    total_credit_eur + total_debit_eur
```

It measures how much money moved through the customer's account. It does not
measure profit or net flow.

### Transaction frequency

This is the number of transactions divided by the number of weeks observed
after the customer's first transaction:

```text
observed_week_count =
    104 - first_observed_week_index

transactions_per_observed_week =
    transaction_count / observed_week_count
```

Weeks with no transactions after first observation still count in the
denominator.

Each measure is divided into low, medium and high tertiles using all 189,608
eligible customers. Crossing the two measures creates nine groups.

The sample size in each group follows the group's population share. This avoids
selecting the same number from a very small group and a very large group.

## 8. What the weekly panel means

The panel has one row per customer and complete week. A row contains:

- Credits
- Debits
- Net cash flow
- Number of transactions
- Number of active days
- Split assignment
- Repeated-ID diagnostics

The study contains 104 Monday-to-Sunday weeks, from 2024-01-01 through
2025-12-28. The final three days of 2025 are excluded because they do not form
a complete week.

For each customer, the panel starts in the first week with a transaction.
Earlier weeks are unknown and are not invented as zeros. After first
observation, a week with no transactions is a real observed zero-flow week.

The V2 panel has 509,855 rows and 13,330 observed zero weeks.

## 9. What the 18 features describe

The features describe recent history available at a forecast origin:

- Net flow 1, 2, 4 and 8 weeks ago.
- Mean net flow over 2, 4 and 8 weeks.
- Variation in net flow over 8 weeks.
- Credit totals over 2 and 4 weeks.
- Debit totals over 2 and 4 weeks.
- Active days over 2 weeks.
- Active weeks over 8 weeks.
- Calendar values for origin and target weeks.

These 18 fields are the only approved model predictors.

The customer ID, train/validation/test split, sampling stratum, full-history
sampling measures and target-week financial values are not predictors.

## 10. How the next-week target is calculated

At origin week `t`, the model sees history through week `t`.

The target is:

```text
target_net_eur =
    credit_eur[t+1] - debit_eur[t+1]
```

Eight complete weeks are required before the first origin. The final origin is
week 102, so its target is week 103.

The V2 feature data contains 469,855 rows.

## 11. Checks performed

The project checks:

- Customer eligibility
- Customer uniqueness
- Disjoint train, validation and test groups
- Complete transaction extraction
- Per-customer transaction counts
- Per-customer credit and debit totals
- Full 20-column source-schema preservation
- Monday-Sunday boundaries
- No invented pre-observation weeks
- Weekly credit, debit and net arithmetic
- Active-day counts
- No duplicate customer-week keys
- Feature window boundaries and target alignment
- Population standard deviation with `ddof=0`
- Finite values and expected null handling
- No future financial data in predictors

The pipeline also rebuilds itself and compares output fingerprints.

## 12. What the independent audit found

The Stage 04F audit found that the first V2 transaction artifact contained only
8 of the source file's 20 columns.

The retained economic rows were correct. Weekly and feature results were also
correct. However, the artifact did not meet the requirement to preserve the
complete source schema.

A second strict check found that three integer fields lost a legacy Parquet
`INT_64` annotation even after all columns were restored.

## 13. How the problem was fixed

The extraction code now:

- Retains all 20 source columns.
- Preserves names, order, Arrow types and nullability.
- Preserves Parquet physical types and converted/logical metadata.
- Preserves source row order and values.
- Keeps repeated transaction IDs.

All 3,122,607 selected rows were compared with an independent source filter.
All 20 column values and row order match.

The corrected transaction fingerprint is:

`af57ff6293ebeccd8a176d939e5ecab7a637f069fa6da199d73fe4b181d7a40a`

Panel and feature files have the same fingerprints as before the schema
correction. Their numerical content did not change.

## 14. What is complete

Completed:

- Scope migration to personal cash flow
- LabX dataset feasibility checks
- Full-population eligibility profiling
- Volume x Frequency V2 sampling design
- 5,000-customer deterministic sample
- 3,500/750/750 customer-disjoint split
- 20-column transaction extraction
- 509,855-row weekly panel
- 469,855-row feature dataset
- 18-predictor allow-list
- Independent feature recomputation
- Multiple leakage counterfactual tests
- Full source-to-output schema and row validation
- Regression tests and reproducibility checks

Current monetary totals:

- Credits: 403,148,993.7184751 EUR
- Debits: 182,927,921.9887722 EUR

## 15. What remains

Completed after the main preprocessing build:

- GitHub repository rename to
  `CashFlowAI-Machine-Learning-for-Personal-Cash-Flow-Forecasting`
- Main Stage 04G commit pushed to `main`
- Three reference baselines and rolling-window variants
- 64-trial Optuna optimization across four regression objectives
- Customer-grouped five-fold model development
- Frozen LightGBM selection and untouched test evaluation
- Five-page Streamlit dashboard
- Technical report, presentation and final delivery package

Not yet completed by students:

- Team confirmation of contribution percentages
- Student-authored personal reflections
- Final rehearsal and manual dashboard acceptance
- Any formal academic approval needed after the scope change
- Moodle upload and viva attendance

## 16. What the baselines and LightGBM will do

Simple baselines provide reference scores.

Planned baselines include:

- A zero forecast, or the simplest previous-value rule selected by the team
- A previous-week forecast
- Optionally a rolling-mean reference

The global LightGBM model will learn one relationship across all training
customers. It will use only the 18 approved features.

Baselines and LightGBM used the same validation and test customer rows. The
selected LightGBM reached **730.997 EUR** test MAE versus **889.070 EUR** for
the strongest validation-selected simple baseline, the zero forecast. The
rolling-8 baseline reached **1130.410 EUR**.

## 17. How accuracy will be evaluated

Mean Absolute Error:

```text
MAE = mean(abs(actual - predicted))
```

Root Mean Squared Error:

```text
RMSE = sqrt(mean((actual - predicted)^2))
```

Lower values are better.

The project will report:

- Overall validation MAE and RMSE
- Overall test MAE and RMSE
- Per-customer error distributions
- Counts of customers improved or worsened against the baselines
- Extremely large target values

Customer-disjoint testing answers whether results carry to unseen customers.
It does not prove future-year performance.

## 18. Limitations to acknowledge

- The data are synthetic.
- The sample has 5,000 of 189,608 eligible customers.
- Volume and frequency are correlated retrospective measures.
- Sampling measures must never become predictors.
- The target is not an account balance.
- Some source context columns contain nulls.
- The export lacks a complete account dimension.
- Train, validation and test customers share calendar time.
- Results should not be presented as proof of real-world banking performance.

## 19. How another team member can use the handover

The local handover package contains:

- `01_Model_Inputs`: feature and split files
- `02_Reference_Data`: panel and transaction/profile references
- `03_Documentation`: README, methodology, dictionaries, audits and this report
- `04_Checksums`: SHA-256 list and source/destination manifest

For model work, start with:

1. `forecasting_features.parquet`
2. `split_manifest.parquet`
3. `v2_data_dictionary.md`

Do not use the old V1 sample or V1 feature path. Do not include sampling strata
as model predictors.

Before any model run, verify the SHA-256 values in `SHA256SUMS`.

## Current recommendation

Preprocessing, model optimization, final evaluation, dashboard development,
academic documents and repository closure are complete. Remaining items are
human-authored academic actions.
