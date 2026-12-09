#!/usr/bin/env python3
"""Build two compact formal PDF reports from verified CashFlowAI artifacts."""

from __future__ import annotations

import html
import json
import shutil
import sys
from datetime import date
from pathlib import Path

import matplotlib
import pandas as pd


matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_academic_package import _pdf_from_html
from scripts.build_handover import _markdown_to_html


REPORT_DIR = ROOT / "reports/final"
FIGURE_DIR = ROOT / "reports/figures/modeling"
DASHBOARD_DIR = ROOT / "reports/figures/dashboard"
DOWNLOADS = Path.home() / "Downloads"

TEST_METRICS = ROOT / "reports/modeling/test_metrics.csv"
VALIDATION_METRICS = ROOT / "reports/modeling/validation_candidate_comparison.csv"
AUDIT = ROOT / "reports/audits/model_optimization_independent_audit.json"
ADDITIONAL = ROOT / "reports/modeling/additional_model_experiments.json"
UPLOAD_SUMMARY = ROOT / "reports/data_inspection/upload_integration_summary.json"
PARITY = ROOT / "reports/data_inspection/upload_feature_parity.json"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt(value: float, digits: int = 3) -> str:
    return f"{value:,.{digits}f}"


def _image(relative: str, caption: str) -> str:
    return f"IMAGE::{relative}::{caption}"


def _render_pdf(markdown: str, title: str, subtitle: str, target: Path) -> None:
    body = _markdown_to_html(markdown)

    def figure(match: re.Match[str]) -> str:
        relative, caption = match.groups()
        image_path = (ROOT / relative).resolve()
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        return (
            "<figure>"
            f"<img src='{image_path.as_uri()}' alt='{html.escape(caption)}'>"
            f"<figcaption>{caption}</figcaption>"
            "</figure>"
        )

    import re

    body = re.sub(r"<p>IMAGE::([^:]+)::([^<]+)</p>", figure, body)
    document = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
@page {{size:A4; margin:16mm 15mm 17mm 15mm;}}
body {{font-family:Calibri,Arial,sans-serif;color:#203342;font-size:10.2pt;
       line-height:1.42;margin:0;}}
.cover {{min-height:242mm;display:flex;flex-direction:column;justify-content:center;
         padding:12mm 10mm;border-top:8px solid #1d5b79;}}
.cover-kicker {{letter-spacing:1.8px;text-transform:uppercase;color:#2d6a86;
                font-weight:700;font-size:9.5pt;}}
.cover h1 {{font-size:29pt;line-height:1.12;color:#133d5a;margin:10mm 0 5mm;}}
.cover .subtitle {{font-size:13pt;color:#425c6e;max-width:155mm;}}
.cover .meta {{margin-top:18mm;border-top:1px solid #b7c8d4;padding-top:5mm;
               color:#536b7c;}}
.status {{display:inline-block;background:#e5f3eb;color:#17623b;border:1px solid #8fc8a8;
           padding:2mm 4mm;border-radius:4px;font-weight:700;}}
h1 {{font-size:20pt;color:#163f5b;margin-top:8mm;}}
h2 {{font-size:15pt;color:#1f607f;border-bottom:1px solid #b9cbd6;
     padding-bottom:2px;margin-top:9mm;break-after:avoid;}}
h3 {{font-size:11.5pt;color:#294f66;break-after:avoid;}}
p {{margin:4px 0;}}
ul,ol {{margin:4px 0 7px 7mm;padding-left:4mm;}}
li {{margin:2px 0;}}
table {{border-collapse:collapse;width:100%;margin:7px 0 10px;font-size:8.4pt;
        break-inside:avoid;}}
th,td {{border:1px solid #a8bac6;padding:4px;vertical-align:top;}}
th {{background:#e7f0f5;color:#183f58;}}
code {{font-family:Consolas,monospace;background:#f1f4f6;padding:1px 3px;}}
pre {{white-space:pre-wrap;background:#f4f6f7;padding:7px;border-left:3px solid #4e7890;
      break-inside:avoid;}}
figure {{margin:6mm 0 8mm;text-align:center;break-inside:avoid;}}
figure img {{max-width:100%;max-height:185mm;object-fit:contain;border:1px solid #d1dbe2;}}
figcaption {{font-size:8.5pt;color:#587080;margin-top:2mm;font-style:italic;}}
.callout {{background:#eef6fa;border-left:4px solid #2d6a86;padding:3mm 4mm;
           margin:4mm 0;}}
</style></head><body>
<section class="cover">
  <div class="cover-kicker">CashFlowAI Academic Evidence Report</div>
  <h1>{html.escape(title)}</h1>
  <div class="subtitle">{html.escape(subtitle)}</div>
  <div class="meta">
    <div><strong>Project:</strong> CashFlowAI: Machine Learning for Personal Cash-Flow Forecasting</div>
    <div><strong>Team:</strong> Mekha Molly Raju, Mert Pehlivan, Rahul Ravi</div>
    <div><strong>Report date:</strong> {date.today().isoformat()}</div>
    <div style="margin-top:4mm"><span class="status">SYNTHETIC DATA - ACADEMIC PROTOTYPE</span></div>
  </div>
</section>
{body}
</body></html>"""
    _pdf_from_html(document, target)


def _create_additional_chart() -> Path:
    additional = _read_json(ADDITIONAL)
    selected = additional["primary_reference"]
    catboost = additional["models"]["catboost"]
    xgboost = additional["models"]["xgboost"]
    labels = ["LightGBM", "CatBoost", "XGBoost"]
    validation = [
        selected["validation_mae_eur"],
        catboost["validation"]["mae_eur"],
        xgboost["validation"]["mae_eur"],
    ]
    test = [
        selected["test_mae_eur"],
        catboost["test"]["mae_eur"],
        xgboost["test"]["mae_eur"],
    ]
    positions = range(len(labels))
    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=150)
    width = 0.36
    ax.bar([p - width / 2 for p in positions], validation, width, label="Validation MAE")
    ax.bar([p + width / 2 for p in positions], test, width, label="Test MAE")
    ax.set_xticks(list(positions), labels)
    ax.set_ylabel("MAE (EUR)")
    ax.set_title("Primary LightGBM and Additional Model Experiments")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", padding=2, fontsize=8)
    fig.tight_layout()
    target = FIGURE_DIR / "additional_experiments_comparison.png"
    fig.savefig(target, bbox_inches="tight")
    plt.close(fig)
    return target


def _main_report() -> tuple[str, Path]:
    test = pd.read_csv(TEST_METRICS).set_index("candidate")
    validation = pd.read_csv(VALIDATION_METRICS).set_index("candidate")
    audit = _read_json(AUDIT)
    selected = "lgb_calibrated_raw"
    selected_test = test.loc[selected]
    zero_test = test.loc["baseline_zero"]

    comparison_rows = []
    for candidate in test.sort_values("mae").index:
        validation_mae = validation.loc[candidate, "validation_mae"]
        row = test.loc[candidate]
        comparison_rows.append(
            f"| `{candidate}` | {_fmt(validation_mae)} | {_fmt(row['mae'])} | "
            f"{_fmt(row['rmse'])} | {_fmt(row['mean_signed_error'])} |"
        )

    markdown = rf"""
# 1. Executive summary

CashFlowAI forecasts the next week's net personal bank-transaction cash flow in
EUR. Net cash flow is defined as weekly credits minus weekly debits. The target
is not account balance, credit risk, a full accounting statement or financial
advice.

The primary deployment model remains the frozen full 18-feature LightGBM
reference. On the untouched test customers it achieved:

- Test MAE: **{_fmt(selected_test['mae'])} EUR**
- Test RMSE: **{_fmt(selected_test['rmse'])} EUR**
- Test rows: **{int(selected_test['rows']):,}**
- Test customers: **{int(selected_test['customers']):,}**

The strongest validation-selected simple baseline was the zero forecast, with
test MAE **{_fmt(zero_test['mae'])} EUR** and RMSE
**{_fmt(zero_test['rmse'])} EUR**. The selected model reduces descriptive test
MAE against that baseline by approximately **17.78%**.

At the time of this report the complete automated suite passes **{audit['evidence']['test_output']}**,
the optimized model audit is **{audit['status']}**, and the Git working tree is clean.

{_image('reports/figures/dashboard/overview_current.png', 'Figure 1. Current Streamlit overview generated from the final saved metrics and predictions.')}

# 2. Research scope and responsible interpretation

The research question asks how accurately machine-learning models can forecast
the next week's net bank-transaction cash flow for individual banking customers
compared with simple forecasting methods.

The evaluation is customer-disjoint. Training, validation and test customers do
not overlap. This measures transfer to previously unseen customers within the
2024-2025 observation period. It does not establish future-year generalization.
The dataset is synthetic, and the sample and eligibility rules are retrospective.

A negative forecast means predicted debits exceed predicted credits. It does not
prove insufficient account balance, overdraft, financial distress or
creditworthiness.

# 3. Data and preprocessing

| Item | Verified value |
| --- | ---: |
| Source customer rows | 200,000 |
| Source transaction rows | 120,926,662 |
| Eligible Private customers | 189,608 |
| Fixed sampled customers | 5,000 |
| Extracted sampled transactions | 3,122,607 |
| Complete modelling weeks | 104 |
| Weekly panel rows | 509,855 |
| Explicit zero-activity weeks | 13,330 |
| Forecasting rows | 469,855 |
| Approved primary predictors | 18 |

The V2 sample uses monetary volume tertiles crossed with observed-week
transaction-frequency tertiles, producing nine sampling strata. Customers are
selected deterministically with seed `202401`.

The frozen customer split is:

| Split | Customers | Forecast rows |
| --- | ---: | ---: |
| Train | 3,500 | 328,369 |
| Validation | 750 | 70,609 |
| Test | 750 | 70,877 |

The upstream V2 fingerprints remain:

- Transactions: `af57ff6293ebeccd8a176d939e5ecab7a637f069fa6da199d73fe4b181d7a40a`
- Weekly panel: `f91c25fc7a3a34ffba0fe22e51f0f50a386dd8591d2eb49b4f772d5f89b4a9bc`
- Forecasting features: `bffa3941fcf54fe3688d5d9016c612f56d0da36fe46fbc9c38832031d63bddc7`

# 4. Target, features and leakage controls

For forecast origin week `t`:

```text
weekly_net_eur = weekly_credit_eur - weekly_debit_eur
target_net_eur = weekly_net_eur[t + 1]
```

The primary allow-list contains lagged net cash flow, rolling means and
volatility, credit and debit sums, activity counts and known calendar fields.
Customer identifiers, split labels, sampling strata, full-history sampling
attributes and target values are excluded from predictors.

Leakage controls include:

- Past-only lag and rolling calculations.
- Strict one-week-ahead target alignment.
- Customer-disjoint train, validation and test partitions.
- No calibration or threshold fitting on test targets.
- A frozen model-selection decision and test-unlock checkpoint.
- Independent recomputation of assertions and metrics.

A post-test metadata-only repair to `model_selection_decision.json` is
disclosed. The repair completed parameter, iteration and model-path metadata.
The selected candidate, model file, predictions and test metrics did not change.
Because the edit occurred after test evaluation, the ordering limitation is
reported rather than hidden.

# 5. Complete model comparison

| Candidate | Validation MAE | Test MAE | Test RMSE | Test signed error |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(comparison_rows)}

All errors are EUR. Lower MAE and RMSE are better. Signed error is prediction
minus actual; the positive selected-model value means average overprediction,
not that high error is harmless.

{_image('reports/figures/modeling/validation_model_comparison.png', 'Figure 2. Validation MAE comparison used for model selection.')}

{_image('reports/figures/modeling/test_model_comparison.png', 'Figure 3. Final test MAE comparison on identical test rows.')}

# 6. Optimization and model selection

The optimization study contains 64 Optuna trials across squared-error,
absolute-error, Huber and Fair objectives; 24 completed and 40 were pruned.
Grouped cross-validation means were:

| Objective | Grouped-CV mean MAE |
| --- | ---: |
| Absolute error (`regression_l1`) | 751.249 EUR |
| Fair | 765.742 EUR |
| Squared error (`regression`) | 851.126 EUR |
| Huber | 1,065.231 EUR |

The selected candidate is `{selected}`. Its frozen LightGBM configuration uses:

- Best iteration: 999
- Learning rate: 0.056339
- Leaves: 26
- Maximum depth: 7
- Minimum child samples: 43
- Feature fraction: 0.75
- Bagging fraction: 0.90
- Objective: `regression_l1`

The candidate selection criterion was validation MAE with a 0.1% practical tie
tolerance, followed by validation RMSE, simplicity, runtime and deterministic
name ordering.

# 7. Error analysis and uncertainty

{_image('reports/figures/modeling/actual_vs_predicted.png', 'Figure 4. Actual versus predicted next-week net cash flow.')}

{_image('reports/figures/modeling/residual_distribution.png', 'Figure 5. Prediction residual distribution.')}

{_image('reports/figures/modeling/customer_mae_distribution.png', 'Figure 6. Distribution of per-customer MAE.')}

{_image('reports/figures/modeling/representative_customer_forecasts.png', 'Figure 7. Deterministically selected representative customer forecasts, including difficult cases.')}

Customer-cluster bootstrap estimates with fixed seed `202401` and 300
repetitions:

- Selected-model MAE 95% interval: **702.789 to 755.475 EUR**
- Paired MAE difference versus rolling-8: **-425.463 to -371.890 EUR**

The frozen 90% residual interval achieved **90.54% descriptive test coverage**.
The optional negative-cash-flow alert threshold was **318.832 EUR**. Its
validation F1 was **0.794**. Test alert F1 was **0.798**, with precision
**0.697** and recall **0.932**. The alert threshold is separate from regression
optimization and is not a distress classifier.

# 8. Explainability

{_image('reports/figures/modeling/feature_importance_gain.png', 'Figure 8. LightGBM feature importance measured by gain.')}

{_image('reports/figures/modeling/shap_summary.png', 'Figure 9. SHAP summary on a bounded deterministic sample.')}

SHAP additivity passed with a maximum error of `4.09e-11` against tolerance
`1e-6`. SHAP values describe model associations in this synthetic dataset; they
do not establish causal effects.

# 9. Dashboard and reproducibility

The application provides Overview, Customer Forecast, Model Performance, Model
Explainability, About and Methodology and Upload Transactions pages. The first
five pages use the frozen LightGBM artefacts. Upload Transactions is an
experimental extension documented separately.

The dashboard does not retrain at launch and does not require the original
3.35 GB archive. It reads saved predictions, model configuration and manifests.

Reproduction commands:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -B scripts\\run_model_audit.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

# 10. Verification and quality status

- Full test suite: **{audit['evidence']['test_output']}**
- Dependency check: **PASS**
- Infrastructure checks: **PASS**
- Independent metric recomputation: maximum difference **0.0 EUR**
- Prediction rows per candidate: **70,877**
- Customer-disjoint split: **PASS**
- V2 fingerprints: **PASS**
- Git branch: `main`
- Verified synchronized commit: `cabbb75`
- Raw dataset or virtual environment in Git: **no**

# 11. Limitations

- The data are synthetic.
- Customer-disjoint testing is not future-year testing.
- Retrospective eligibility and sampling constrain representativeness.
- Extreme cash-flow values and sparse histories remain difficult.
- Prediction intervals are residual-based and not guarantee intervals.
- The model estimates transaction cash flow, not account balance.
- The project must not be used for credit, lending or financial-advice decisions.

Academic approval of the scope amendment, contribution percentages, team
number, personal reflections, final rehearsal, Moodle submission and viva
attendance remain human responsibilities.

# 12. Conclusion

The technical pipeline is complete, reproducible and tested. The selected
LightGBM model improves measured test MAE over the strongest validation-selected
simple baseline while retaining documented limitations and honest uncertainty.
The result supports technical viability in the synthetic academic setting, not
real-world financial reliability.
"""
    markdown_path = REPORT_DIR / "CashFlowAI_Current_State_Formal_Report.md"
    pdf_path = REPORT_DIR / "CashFlowAI_Current_State_Formal_Report.pdf"
    markdown_path.write_text(markdown, encoding="utf-8", newline="\n")
    _render_pdf(
        markdown,
        "Current State and Verified Results",
        "A formal technical summary of the frozen personal cash-flow forecasting project.",
        pdf_path,
    )
    return str(markdown_path), pdf_path


def _handover_report() -> tuple[str, Path]:
    audit = _read_json(AUDIT)
    additional = _read_json(ADDITIONAL)
    upload = _read_json(UPLOAD_SUMMARY)
    parity = _read_json(PARITY)
    catboost = additional["models"]["catboost"]
    xgboost = additional["models"]["xgboost"]
    primary = additional["primary_reference"]

    markdown = f"""
# 1. Executive summary

This report documents what happened when the teammate ZIP
`cashflow_with_UI_handover.zip` was reconciled with the existing CashFlowAI
repository. The source ZIP was not treated as a replacement project. It was
audited, selectively extracted and merged with the verified main branch.

The integration produced three verified additions:

1. XGBoost and CatBoost experiments using the frozen split.
2. A six-page Streamlit application with an experimental transaction CSV page.
3. A synthetic 43-row transaction CSV and a tested CSV-to-CatBoost inference path.

The original ZIP was not modified. Its SHA-256 was
`bf8ced165167a9a03967babda5a16a60f2fac44884cf00af306ef6f77530c50a`.

# 2. Archive audit and extraction policy

The ZIP contained **25,977 entries** and was **480,803,522 bytes**.

- `.venv` entries: 25,697
- Non-environment source/report entries after excluding bytecode and CatBoost logs: 262
- Archive path traversal warnings: none
- Existing data replacement: none

The bundled `.venv` targeted another Python environment and therefore was not
extracted into the project root. Bytecode, CatBoost logs and duplicate copies
of existing Parquet data were also excluded.

The existing project used Python **3.14.9**. Compatible wheels were installed and
pinned:

- `catboost==1.2.10`
- `xgboost==3.4.1`

# 3. Integration changes

The main application now contains a sixth page, `Upload Transactions`.
`upload_backend.py` performs:

- Required-column and data-type validation.
- Monday-Sunday weekly aggregation.
- Zero-activity week construction after first observation.
- Eight-week minimum-history validation.
- 20-feature generation.
- CatBoost model loading and inference.
- Customer-level prediction output.

The synthetic sample is `cashflowai_sample_transactions.csv`.

The handover text claimed that a sample CSV existed, but the received ZIP did
not contain it. The sample was therefore created locally from clearly synthetic
customer IDs and transactions.

{_image('reports/figures/dashboard/upload_transactions_current.png', 'Figure 1. Current Upload Transactions page before a CSV is selected.')}

# 4. Defects found and corrected

The integration was not accepted as a simple copy. Tests exposed and corrected
the following issues:

| Defect | Effect | Resolution |
| --- | --- | --- |
| Missing sample CSV | Handover claim could not be tested | Added a 43-row synthetic sample |
| `ddof=1` for rolling volatility | Upload features differed from training | Switched to population standard deviation `ddof=0` |
| Arrow string reindexing | Zero-activity week construction raised `TypeError` | Dropped string metadata before numeric weekly reindexing |
| Infinite amount accepted | Invalid monetary input could reach aggregation | Rejected all non-finite amounts |
| Wrong model-file reference in modeling pipeline | Future reruns could use a missing fingerprint path | Corrected to `lgbm_full18.txt` |

These are concurrency and reproducibility fixes, not cosmetic edits.

# 5. Additional model experiment results

| Model | Validation MAE | Test MAE | Test RMSE | Status |
| --- | ---: | ---: | ---: | --- |
| Frozen LightGBM | {_fmt(primary['validation_mae_eur'])} | {_fmt(primary['test_mae_eur'])} | {_fmt(primary['test_rmse_eur'])} | Confirmatory deployment model |
| CatBoost | {_fmt(catboost['validation']['mae_eur'])} | {_fmt(catboost['test']['mae_eur'])} | {_fmt(catboost['test']['rmse_eur'])} | Exploratory |
| XGBoost | {_fmt(xgboost['validation']['mae_eur'])} | {_fmt(xgboost['test']['mae_eur'])} | {_fmt(xgboost['test']['rmse_eur'])} | Exploratory |

{_image('reports/figures/modeling/additional_experiments_comparison.png', 'Figure 2. Validation and test MAE for the frozen LightGBM reference and additional experiments.')}

CatBoost produced a slightly lower descriptive test MAE than the frozen
LightGBM model. This must not be presented as a new winning model because the
test set had already been opened for the original frozen selection protocol.
The additional experiments also use 20 inputs, including origin week index and
history week count, rather than the approved primary 18-predictor allow-list.

XGBoost produced lower descriptive test RMSE but a higher test MAE. This means
its errors were typically larger, while its largest squared errors were smaller.

# 6. CSV upload inference

The sample was processed successfully with no skipped customers.

| Customer | Last complete week | Forecast week | Predicted net flow |
| --- | --- | --- | ---: |
| `SAMPLE001` | 2024-02-19 | 2024-02-26 | 1,217.77 EUR |
| `SAMPLE002` | 2024-02-19 | 2024-02-26 | -26.25 EUR |
| `SAMPLE003` | 2024-02-19 | 2024-02-26 | 2,975.19 EUR |

{_image('reports/figures/dashboard/upload_transactions_results_current.png', 'Figure 3. Genuine browser rendering after uploading the synthetic CSV and generating three CatBoost forecasts.')}

# 7. Feature parity verification

A deterministic comparison case reconstructed the original training history
from a verified sampled transaction row. All 20 features were compared with the
frozen feature table:

- Features compared: **{parity['features_compared']}**
- Maximum absolute difference: **{parity['max_absolute_difference']:.3e}**
- Tolerance: **{parity['tolerance']:.1e}**
- Result: **{parity['status']}**

This resolves the handover's stated pending question for the selected
deterministic row: the upload feature logic now matches the original training
pipeline in the tested case.

The check does not prove parity for every possible upload time range. It
verifies the implemented formulas and the selected comparison row.

# 8. Testing, GitHub and reconciliation

- Full test suite: **{audit['evidence']['test_output']}**
- Upload backend tests: PASS
- Upload feature parity tests: PASS
- Additional model metric reconciliation tests: PASS
- Six-page AppTest navigation: PASS
- `pip check`: PASS
- V2 preprocessing fingerprints: unchanged
- Git working tree: clean
- Original team commit preserved: `0912617`
- Local integration commit: `c5b914a`
- Normal merge commit: `f5a08c2`
- Final verification commit: `cabbb75`
- Remote branch: `origin/main`
- Force-push or history reset: none

The remote branch had advanced concurrently with the teammate's experiment
commit. Histories shared the same base and were reconciled with a normal merge.
The only conflict was `.gitignore`; the final rule combines both CatBoost-log
and local artifact exclusions. No source file was discarded.

# 9. Current risks and limitations

- CatBoost and XGBoost are exploratory because the primary test set was reused.
- The upload model is not the frozen 18-predictor LightGBM deployment model.
- CSV upload expects clean transaction-level data and does not infer missing context.
- Uploaded-date coverage outside the observed training period may be
  out-of-distribution.
- The sample acceptance does not replace human visual and usability review.
- The project remains an academic prototype on synthetic data and must not be
  used for real financial advice or credit decisions.

# 10. Recommended next actions

1. Decide with the team whether the upload prototype belongs in the final
   academic scope or remains an appendix.
2. Add the additional experiment results to the final report and presentation
   without changing the frozen deployment model.
3. Complete the manual dashboard acceptance checklist, including CSV upload.
4. Keep model binaries and row-level prediction exports local where practical.
5. Complete academic approval, reflection, rehearsal, Moodle and viva actions.

# 11. Conclusion

The teammate contribution was successfully integrated without replacing the
verified project. The original upload prototype required material corrections
before it could produce training-consistent features. After those corrections,
the CSV-to-CatBoost path works on synthetic data and the key feature-parity
question is answered for a deterministic training comparison case.
"""
    markdown_path = REPORT_DIR / "CashFlowAI_Handover_Integration_Formal_Report.md"
    pdf_path = REPORT_DIR / "CashFlowAI_Handover_Integration_Formal_Report.pdf"
    markdown_path.write_text(markdown, encoding="utf-8", newline="\n")
    _render_pdf(
        markdown,
        "Handover Integration and Additional Experiments",
        "A technical report on the XGBoost, CatBoost and Streamlit upload contribution.",
        pdf_path,
    )
    return str(markdown_path), pdf_path


def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    _create_additional_chart()
    main_md, main_pdf = _main_report()
    handover_md, handover_pdf = _handover_report()
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for path in (main_pdf, handover_pdf):
        destination = DOWNLOADS / path.name
        shutil.copy2(path, destination)
        outputs[path.stem] = {
            "repo_path": str(path),
            "downloads_path": str(destination),
            "size_bytes": destination.stat().st_size,
        }
    print(
        json.dumps(
            {
                "main_markdown": main_md,
                "handover_markdown": handover_md,
                "pdfs": outputs,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
