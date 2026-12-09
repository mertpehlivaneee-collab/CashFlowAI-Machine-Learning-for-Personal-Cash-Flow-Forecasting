# CashFlowAI Final Project Closure

## Status

- Technical closure: **PASS**
- Academic submission: **HUMAN ACTION REQUIRED**
- Automated test suite: **139 passed**
- Independent model and optimization audit: **PASS**

The software, model, evaluation, dashboard and documentation are technically
complete. This is not a claim that academic submission is complete.

## Technical verification

| Item | Status | Evidence |
| --- | --- | --- |
| Frozen V2 preprocessing | PASS | Fingerprints match the recorded completion contract |
| Three required baselines | PASS | Zero, persistence and four-week rolling mean are implemented and evaluated |
| Global LightGBM | PASS | Selected full 18-feature model and native model fingerprint exist |
| Validation-only model selection | PASS | Selection decision and test-unlock records precede test evaluation; post-test metadata repair is separately disclosed |
| Final test evaluation | PASS | 70,877 test rows and 750 test customers |
| Metric reproduction | PASS | Independent audit recomputed validation and test metrics exactly |
| Prediction completeness | PASS | Nine evaluated candidates each contain 70,877 test predictions |
| Explainability | PASS | Gain/split importance and bounded SHAP sample with additivity check |
| Automated dashboard checks | PASS | Streamlit AppTest, data contracts and numerical cross-checks pass |
| Full test suite | PASS | 139 tests pass |
| Dependency environment | PASS | Python 3.14.9 and `pip check` report no broken requirements |
| Technical reports | PASS | Actual metrics, negative results, limitations and model-selection rationale are recorded |
| References | PASS | Sources are cited or explicitly flagged for final style checking |
| Proposal word limit | PASS | Updated proposal records 818 extracted words, below 1,000 |
| Presentation files | PASS | 14-slide PowerPoint and PDF with notes, demo script and viva guide |
| Reflection templates | PASS | Templates exist; first-person authorship remains human work |
| Ethical, social, legal and economic review | PASS | Discussed in report, README and dashboard limitations |
| Additional XGBoost/CatBoost experiments | PASS | Metrics reconcile with saved predictions; results remain exploratory |
| CSV upload and CatBoost inference | PASS | Synthetic sample inference works for three customers |
| Upload feature parity | PASS | All 20 generated features match one deterministic verified training row |
| Academic integration of new experiments | HUMAN ACTION REQUIRED | Final narrative must distinguish exploratory test reuse from the frozen confirmatory result |

## Delivery and repository status

| Item | Status | Evidence |
| --- | --- | --- |
| Staged final delivery | PASS | The Python application rendered all six pages from a copied staging package |
| Delivery checksums | PASS | Payload files were verified against both manifest and SHA256SUMS |
| Git synchronization | PASS | Source/documentation checkpoint `9d7e9a6` was pushed normally to `origin/main`; closure documentation is included in the subsequent final Git checkpoint |
| Dataset and secret exclusion | PASS | Staged-file review found no raw Parquet/archive, virtual environment, artifact store, delivery staging, secret token or private key |

## Human actions still required

| Action | Status |
| --- | --- |
| Confirm team number | HUMAN ACTION REQUIRED |
| Confirm per-member contribution percentages | HUMAN ACTION REQUIRED |
| Obtain academic approval or resubmission evidence for the scope amendment | HUMAN ACTION REQUIRED |
| Confirm official presentation date and all Moodle deadlines | HUMAN ACTION REQUIRED |
| Confirm institutional AI-use requirements | HUMAN ACTION REQUIRED |
| Author each student's genuine reflective report | HUMAN ACTION REQUIRED |
| Complete the manual dashboard acceptance checklist | HUMAN ACTION REQUIRED |
| Review and rehearse the group presentation | HUMAN ACTION REQUIRED |
| Submit the approved files to Moodle | HUMAN ACTION REQUIRED |
| Attend and participate in the viva | HUMAN ACTION REQUIRED |

## Material caveats

- The data are synthetic.
- Evaluation is customer-disjoint, not future-year or production validation.
- The minimum eight-week history means available forecast origins start later
  while customers can still contribute later weekly rows.
- The customer sample and eligibility criteria are retrospective.
- Negative net cash flow is not an account-balance or credit-risk prediction.
- `model_selection_decision.json` received a disclosed post-test metadata-only
  repair. The selected candidate, model, predictions and test results did not
  change; the ordering limitation is not concealed.

## Decision

**Technical GO, subject to successful final delivery checksum verification.**

Academic submission remains **HUMAN ACTION REQUIRED**.
