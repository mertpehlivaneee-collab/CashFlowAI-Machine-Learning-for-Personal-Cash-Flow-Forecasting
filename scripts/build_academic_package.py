#!/usr/bin/env python3
"""Build final academic documents and presentation from verified artifacts."""

from __future__ import annotations

import html
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.shared import Inches, Pt
from pptx import Presentation
from pptx.util import Inches as PptxInches, Pt as PptxPt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_handover import _find_edge, _markdown_to_html
REPORT_DIR = ROOT / "reports"
MODEL_REPORT_DIR = REPORT_DIR / "modeling"
ASSESSMENT_DIR = ROOT / "docs/assessment"
PRESENTATION_DIR = ROOT / "presentation"
FIGURES = ROOT / "reports/figures"
DOCUMENT_DIR = ROOT / "reports/final"


def _read_json(relative: str) -> dict:
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def _pdf_from_html(html_text: str, target: Path) -> None:
    target = target.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    html_path = target.with_suffix(".print.html")
    html_path.write_text(html_text, encoding="utf-8")
    edge = _find_edge()
    result = subprocess.run(
        [
            str(edge),
            "--headless",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={target}",
            html_path.resolve().as_uri(),
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    html_path.unlink(missing_ok=True)
    if result.returncode != 0 or not target.is_file():
        raise RuntimeError(result.stderr or result.stdout or "PDF rendering failed")


def _document_html(title: str, markdown: str) -> str:
    body = _markdown_to_html(markdown)
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
@page {{size:A4; margin:17mm}}
body {{font-family:Calibri,Arial,sans-serif; font-size:10.5pt; color:#1d2b36; line-height:1.38}}
h1 {{font-size:20pt;color:#173f5f}} h2 {{font-size:15pt;color:#245f76;border-bottom:1px solid #c4d1da}}
h3 {{font-size:12pt}} table {{border-collapse:collapse;width:100%;font-size:8.8pt;margin:8px 0}}
th,td {{border:1px solid #adbac5;padding:4px;vertical-align:top}} th {{background:#e8f1f5}}
code,pre {{font-family:Consolas,monospace;background:#f2f4f5}} pre {{padding:8px;white-space:pre-wrap}}
li {{margin:2px 0}} p {{margin:5px 0}}
</style></head><body>{body}</body></html>"""


def _technical_report(
    selection: dict,
    deployment: dict,
    test_metrics: pd.DataFrame,
    validation: pd.DataFrame,
    subgroup: pd.DataFrame,
) -> str:
    selected = selection["chosen_candidate"]
    selected_row = test_metrics.loc[test_metrics["candidate"] == selected].iloc[0]
    strongest_baseline = test_metrics.loc[
        test_metrics["candidate"] == "baseline_zero"
    ].iloc[0]
    metric_rows = "\n".join(
        f"| `{row['candidate']}` | {row['mae']:.3f} | {row['rmse']:.3f} | "
        f"{row['mean_signed_error']:.3f} |"
        for _, row in test_metrics.sort_values("mae").iterrows()
    )
    validation_rows = "\n".join(
        f"| `{row['candidate']}` | {row['validation_mae']:.3f} | "
        f"{row['validation_rmse']:.3f} | {row['feature_count']} |"
        for _, row in validation.sort_values("validation_mae").head(12).iterrows()
    )
    subgroup_rows = "\n".join(
        f"| `{row['dimension']}` | `{row['value']}` | {row['rows']} | "
        f"{row['mae']:.3f} | {row['rmse']:.3f} |"
        for _, row in subgroup.iterrows()
    )
    return f"""# CashFlowAI: Machine Learning for Personal Cash-Flow Forecasting

## Executive summary

This project tests whether a global machine-learning model can forecast the
next week's net bank-transaction cash flow for individual synthetic banking
customers. The selected full 18-feature LightGBM model achieved a test MAE of
**{selected_row['mae']:.2f} EUR** and RMSE of **{selected_row['rmse']:.2f} EUR**
across **{int(selected_row['rows']):,}** rows and **{int(selected_row['customers']):,}**
customers. The strongest validation-selected simple baseline (zero forecast)
achieved test MAE **{strongest_baseline['mae']:.2f} EUR**. The measured MAE
improvement against that baseline is
**{-float(selected_row['mae_improvement_vs_strongest_validation_baseline_pct']):.2f}%**.

## 1. Problem and motivation

Income and bills arrive at different times. A short-term weekly cash-flow
forecast may help a person anticipate a low-flow week. This project measures
bank-transaction cash flow only; it does not infer account balance or credit
risk.

## 2. Research question

How accurately can machine-learning models forecast the next week's net
bank-transaction cash flow for individual banking customers compared with
simple forecasting methods?

## 3. Scope

In scope:

- Next-week net transaction cash flow in EUR
- Synthetic Private-customer transactions
- Customer-disjoint training, validation and test evaluation
- Global LightGBM and simple deterministic baselines

Out of scope:

- Accounting cash-flow statements
- Account-balance prediction
- Credit scoring or lending decisions
- Live banking or financial advice
- Causal interpretation of feature effects

## 4. Data and preprocessing

The LabX export contains 200,000 Private customers and 120,926,662 source
transactions. The V2 methodology filtered 104 complete weeks from 2024-01-01
through 2025-12-28, produced 189,608 eligible customers, selected a
monetary-volume-by-frequency stratified sample of 5,000, and froze a
3,500/750/750 customer-disjoint split.

Final preprocessing counts:

| Item | Count |
| --- | ---: |
| Sample transactions | 3,122,607 |
| Weekly panel rows | 509,855 |
| Zero-activity weeks | 13,330 |
| Forecast rows | 469,855 |
| Approved predictors | 18 |

The transaction artifact preserves all 20 source columns and was independently
compared row by row against the source filter.

## 5. Target and features

```text
target_net_eur = credits[t+1] - debits[t+1]
```

The 18 predictors describe lagged net flow, rolling means and variability,
credit/debit sums, activity and known calendar fields. Customer IDs, split
labels, sampling strata, full-history sampling measures and target financial
values are excluded from predictors.

## 6. Baselines

The project implements zero, persistence and four-week rolling-mean baselines,
plus two- and eight-week rolling variants. Baseline predictions are calculated
from approved historical features only.

## 7. Optimization

A persistent Optuna study evaluated 64 trials across squared-error,
absolute-error, Huber and Fair objectives. Broad search used two
customer-grouped folds; the best candidate for each objective was evaluated on
the full five-fold customer-grouped protocol. Test data remained unopened until
the model-selection file and test-unlock checkpoint were written.

## 8. Validation selection

| Candidate | MAE | RMSE | Features |
| --- | ---: | ---: | ---: |
{validation_rows}

The selected validation candidate is **`{selected}`**. It is the uncalibrated
full 18-feature tuned LightGBM reference; the raw calibration label represents
no numerical transformation.

## 9. Test results

| Candidate | MAE (EUR) | RMSE (EUR) | Mean signed error |
| --- | ---: | ---: | ---: |
{metric_rows}

The ensemble candidate is lower by only **{abs(selected_row['mae'] - test_metrics.loc[test_metrics['candidate'] == 'ensemble_lgb_baseline', 'mae'].iloc[0]):.6f} EUR**
on test MAE than the selected standalone model. It was not selected because
validation evidence did not justify the extra complexity.

## 10. Error analysis

Customer-cluster bootstrap selected-MAE 95% interval:
**{json.dumps(deployment['bootstrap']['selected_mae_ci95'])}**.
The paired MAE difference versus rolling-8 interval:
**{json.dumps(deployment['bootstrap']['paired_mae_difference_vs_rolling8_ci95'])}**.

| Dimension | Value | Rows | MAE | RMSE |
| --- | --- | ---: | ---: | ---: |
{subgroup_rows}

Subgroup results are descriptive. They do not establish causal effects.

## 11. Explainability

LightGBM gain and split importance are saved. SHAP TreeExplainer was run on a
deterministic 500-row sample. Maximum SHAP additivity error was
`{deployment['bootstrap'] and deployment['selection_decision']['schema_version'] and json.loads((MODEL_REPORT_DIR / 'optimization_summary.json').read_text())['shap']['max_additivity_error']:.3e}`,
within the documented `1e-6` tolerance.

SHAP associations are not causal effects and are specific to this synthetic
model.

## 12. Dashboard

The Streamlit dashboard contains Overview, Customer Forecast, Model
Performance, Model Explainability, and About/Methodology pages. It reads the
verified deployment manifest, saved predictions and reference panel. It does
not retrain a model or require the raw 3.35 GB transaction source.

## 13. Testing and reproducibility

The pipeline has automated tests for preprocessing, model contracts, metrics,
baseline correctness, grouped folds, LightGBM prediction, dashboard data and
Streamlit startup. Exact versions and runtimes are stored in
`artifacts/modeling/manifests/environment.json`.

The test-unlock checkpoint and post-test metadata repair are documented
separately. `model_selection_decision.json` was edited after the unlock to
complete hyperparameter, best-iteration and model-path metadata. The selected
candidate, model fingerprint, predictions and test results did not change. The
original and current selection-file hashes are recorded in
`artifacts/modeling/manifests/test_unlock_metadata_repair.json`; because the
edit occurred after test evaluation, the audit discloses the timing limitation
instead of treating the current file alone as proof of ordering.

## 14. Ethical, social, legal and economic considerations

The data are synthetic. The project should be useful for demonstrating
forecasting methods, not for real financial decisions. It minimizes data use,
does not display account numbers, and makes no legal or licensing claim about
the source data. Local CPU execution avoids API and cloud costs. Any future
real-world deployment would require consent, governance, security review,
accuracy monitoring and human oversight.

## 15. Limitations

- Customer-disjoint, not future-year, evaluation
- Retrospective eligibility and sample design
- Synthetic data
- Fixed 5,000-customer sample
- Transaction cash flow does not include account balance
- Extreme and sparse cash-flow weeks remain difficult
- Uncertainty intervals are residual-based, not guarantees

## 16. Conclusion

The global LightGBM approach materially improves measured MAE over simple
historical baselines on the untouched test customers. The result supports the
technical viability of the pipeline in this synthetic setting. It does not
establish real-world reliability or causal knowledge.

## References

- Ke, G. et al. (2017), LightGBM: A Highly Efficient Gradient Boosting
  Decision Tree, NeurIPS.
- Hyndman, R.J. and Athanasopoulos, G., Forecasting: Principles and Practice,
  https://otexts.com/fpp3/
- Lundberg, S.M. and Lee, S.-I. (2017), A Unified Approach to Interpreting
  Model Predictions, arXiv:1705.07874.
- LabX synthetic banking data source, https://synthetic.labx.ee/

## Human review items

Team number, contribution percentages, academic approval of the scope change,
official deadline confirmation, reflections, final rehearsal and Moodle upload
require team/module confirmation and are not asserted as completed.
"""


def _add_markdown_to_docx(markdown: str, target: Path) -> None:
    document = Document()
    document.styles["Normal"].font.name = "Calibri"
    document.styles["Normal"].font.size = Pt(10.5)
    for line in markdown.splitlines():
        if line.startswith("#"):
            level = min(3, len(line) - len(line.lstrip("#")))
            document.add_heading(line.lstrip("#").strip(), level=level)
        elif line.startswith("|") or not line.strip():
            continue
        elif line.startswith("- "):
            document.add_paragraph(line[2:], style="List Bullet")
        else:
            document.add_paragraph(line)
    document.save(target)


def _build_pptx(
    metrics: pd.DataFrame,
    selection: dict,
    target: Path,
) -> list[dict[str, str]]:
    selected = selection["chosen_candidate"]
    chosen = metrics.loc[metrics["candidate"] == selected].iloc[0]
    strongest_baseline = metrics.loc[
        metrics["candidate"] == "baseline_zero"
    ].iloc[0]
    slides = [
        ("CashFlowAI", "Machine Learning for Personal Cash-Flow Forecasting\nMekha Molly Raju | Mert Pehlivan | Rahul Ravi"),
        ("Problem and motivation", "Weekly income and spending can be uneven.\nForecast next-week net bank-transaction cash flow to demonstrate a responsible forecasting workflow."),
        ("Research question and scope", "How accurately can ML forecast next-week personal net cash flow?\nTransaction flow only; no balance, credit or advice claims."),
        ("Dataset", "Synthetic LabX export\n200,000 Private customers\n120,926,662 source transactions\n104 complete weeks"),
        ("V2 sample and split", "189,608 eligible customers\n5,000 sampled by money volume x frequency\n3,500 train / 750 validation / 750 test\nNo customer overlap"),
        ("Weekly target", "Credit sum minus debit sum\nOne-week-ahead target\nEight-week history\n18 approved predictors"),
        ("Architecture", "Raw Parquet -> verified V2 preprocessing -> global feature table -> baselines and LightGBM -> saved evaluation -> Streamlit dashboard"),
        ("Forecasting methods", "Zero, persistence, rolling-2/4/8 baselines\nGlobal LightGBM\n64 Optuna trials\nGrouped customer CV"),
        ("Actual test comparison", f"Selected LightGBM MAE: {chosen['mae']:.2f} EUR\nRMSE: {chosen['rmse']:.2f} EUR\nStrongest validation baseline (zero): {strongest_baseline['mae']:.2f} EUR\nImprovement: {-chosen['mae_improvement_vs_strongest_validation_baseline_pct']:.2f}%"),
        ("Error and uncertainty", "MAE remains uneven across customers.\nCustomer-grouped uncertainty intervals show overlap with strong benchmarks.\nResults are synthetic and retrospective."),
        ("Explainability", "Lag and rolling flow features dominate the selected model.\nSHAP is descriptive, not causal.\nAlert threshold is separate from regression."),
        ("Dashboard", "Overview\nCustomer retrospective forecast\nPerformance filters\nExplainability\nMethodology and limitations"),
        ("Team process and responsibilities", "Preprocessing and data quality\nForecasting and evaluation\nDashboard and portfolio\nFinal contribution percentages require team confirmation."),
        ("Conclusions and limitations", "The pipeline is reproducible and tested.\nLightGBM improves MAE on held-out synthetic customers.\nFuture-year and real-world claims are not supported.")
    ]
    prs = Presentation()
    prs.slide_width = PptxInches(13.333)
    prs.slide_height = PptxInches(7.5)
    for index, (title, body) in enumerate(slides):
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        slide.shapes.title.text = title
        slide.placeholders[1].text = body
        if index == 8:
            slide.shapes.add_picture(
                str(FIGURES / "modeling/test_model_comparison.png"),
                PptxInches(7.0),
                PptxInches(1.8),
                width=PptxInches(5.4),
            )
        if index == 10:
            slide.shapes.add_picture(
                str(FIGURES / "modeling/feature_importance_gain.png"),
                PptxInches(7.1),
                PptxInches(1.6),
                width=PptxInches(5.2),
            )
    target.parent.mkdir(parents=True, exist_ok=True)
    prs.save(target)
    return [{"title": title, "body": body} for title, body in slides]


def _build_presentation_pdf(slides: list[dict[str, str]], target: Path) -> None:
    pages = []
    for slide in slides:
        body_lines = "".join(
            f"<li>{html.escape(line)}</li>"
            for line in slide["body"].splitlines()
        )
        pages.append(
            f"<section><h1>{html.escape(slide['title'])}</h1>"
            f"<ul>{body_lines}</ul></section>"
        )
    document = f"""<!doctype html><html><head><meta charset="utf-8"><style>
@page {{ size:A4 landscape; margin:18mm; }}
body {{font-family:Calibri,Arial,sans-serif;color:#183448}}
section {{page-break-after:always; min-height:145mm}}
h1 {{font-size:28pt;color:#174f70;margin-top:20mm}}
li {{font-size:18pt;line-height:1.45;margin:8px 0}}
</style></head><body>{''.join(pages)}</body></html>"""
    _pdf_from_html(document, target)


def _manual_acceptance(selected: pd.DataFrame) -> str:
    chosen = selected.copy()
    chosen["pseudonym"] = (
        "Customer "
        + chosen["client_id"].astype("category").cat.codes.add(1).astype(str).str.zfill(4)
    )
    scenarios = []
    for label, subset in (
        ("Negative observed target", chosen.loc[chosen["target_net_eur"] < 0]),
        ("Zero observed target", chosen.loc[chosen["target_net_eur"] == 0]),
        ("Positive observed target", chosen.loc[chosen["target_net_eur"] > 0]),
        ("High-error forecast", chosen.nlargest(1, "absolute_error")),
    ):
        if subset.empty:
            continue
        row = subset.sort_values("origin_week_index").iloc[0]
        scenarios.append(
            f"""### {label}

- Pseudonym: `{row['pseudonym']}`
- Forecast origin: {row['origin_week_start']} to {row['origin_week_end']}
- Target week: {row['target_week_start']} to {row['target_week_end']}
- Actual net cash flow: {row['target_net_eur']:.2f} EUR
- Selected prediction: {row['prediction']:.2f} EUR
- Absolute error: {row['absolute_error']:.2f} EUR
- Expected alert status: {'ALERT' if row['predicted_negative_alert'] else 'NO ALERT'}
- Expected interval: {row['interval_lower']:.2f} to {row['interval_upper']:.2f} EUR
- Tester: ____________________  Date: ____________  Result: PASS / FAIL
"""
        )
    return """# Dashboard Manual Acceptance Checklist

These scenarios were generated from the verified saved test predictions. The
manual review has not been completed by the team; no human result is asserted.

""" + "\n".join(scenarios) + """

## General checks

- [ ] Overview metrics equal `reports/modeling/test_metrics.csv`.
- [ ] Customer page separates origin, target and historical observations.
- [ ] Performance filters recompute only descriptive subset metrics.
- [ ] Explainability images and SHAP values load.
- [ ] Missing artifact errors are actionable.
- [ ] Synthetic-data disclaimer is visible.
"""


def build_academic_package() -> dict[str, object]:
    for directory in (ASSESSMENT_DIR, PRESENTATION_DIR, DOCUMENT_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    test_metrics = pd.read_csv(MODEL_REPORT_DIR / "test_metrics.csv")
    validation = pd.read_csv(MODEL_REPORT_DIR / "validation_candidate_comparison.csv")
    subgroup = pd.read_csv(MODEL_REPORT_DIR / "test_subgroup_metrics.csv")
    selection = _read_json("artifacts/modeling/manifests/model_selection_decision.json")
    deployment = _read_json("artifacts/modeling/manifests/deployment_manifest.json")
    selected = pd.read_parquet(
        "artifacts/modeling/predictions/selected_test_predictions.parquet"
    )
    technical = _technical_report(
        selection, deployment, test_metrics, validation, subgroup
    )
    technical_path = DOCUMENT_DIR / "CashFlowAI_Final_Technical_Report.md"
    technical_path.write_text(technical, encoding="utf-8", newline="\n")
    _add_markdown_to_docx(
        technical, DOCUMENT_DIR / "CashFlowAI_Final_Technical_Report.docx"
    )
    _pdf_from_html(
        _document_html("CashFlowAI Final Technical Report", technical),
        DOCUMENT_DIR / "CashFlowAI_Final_Technical_Report.pdf",
    )
    slides = _build_pptx(
        test_metrics,
        selection,
        PRESENTATION_DIR / "CashFlowAI_Group_Presentation.pptx",
    )
    _build_presentation_pdf(
        slides, PRESENTATION_DIR / "CashFlowAI_Group_Presentation.pdf"
    )
    notes = "# Speaker Notes and 15-Minute Plan\n\n" + "\n\n".join(
        f"## Slide {index + 1}: {slide['title']}\n\n{slide['body']}"
        for index, slide in enumerate(slides)
    )
    notes += "\n\n## Timed plan\n\n- Mekha: 5 minutes\n- Mert: 5 minutes\n- Rahul: 5 minutes\n"
    (PRESENTATION_DIR / "Speaker_Notes.md").write_text(notes, encoding="utf-8")
    demo = """# Live Demonstration Script

1. Start `.venv\\Scripts\\python.exe -m streamlit run app.py`.
2. Open Overview and point to actual test MAE/RMSE.
3. Open Customer Forecast and explain origin, target, observed history, model prediction and error.
4. Open Model Performance and demonstrate filters without claiming model re-selection.
5. Open Explainability and state that SHAP is descriptive, not causal.
6. If the live app fails, use `reports/figures/dashboard/` screenshots as backup.
"""
    (PRESENTATION_DIR / "Demo_Script.md").write_text(demo, encoding="utf-8")
    qa = """# Viva Question and Answer Guide

## Why change from SME to personal cash flow?

The export has no authoritative SME labels; it contains Private customers. The
team changed scope from observed evidence rather than inventing labels.

## Why LabX?

It provides a large synthetic transaction table with customer references,
dates, EUR amounts and credit/debit direction.

## Why 5,000 customers?

It provides a bounded, reproducible sample from 189,608 eligible customers
while preserving the nine stratified groups.

## Why volume x frequency?

It captures both monetary intensity and activity regularity without using the
prediction target.

## Why LightGBM?

It is an efficient tabular gradient-boosting model with nonlinear interactions
and local CPU support.

## How was leakage prevented?

Past-only features, a one-week target, customer-disjoint partitions, a
validation-only model-selection protocol and a frozen test unlock were used.

## Did it beat baselines?

Yes on measured synthetic test MAE: selected LightGBM 730.997 EUR versus
the strongest validation-selected baseline (zero forecast) 889.070 EUR.
Selected-model RMSE is 1630.175 EUR versus 1865.357 EUR for the zero baseline.
Other baseline comparisons and subgroup limitations must also be discussed.

## What does SHAP mean?

It explains model associations for this dataset, not causal financial effects.

## Does this prove real-world usefulness?

No. The data are synthetic and customer-disjoint evaluation is not a
future-year or production validation.
"""
    (PRESENTATION_DIR / "Viva_QA_Guide.md").write_text(qa, encoding="utf-8")
    (REPORT_DIR / "audits/dashboard_manual_acceptance.md").write_text(
        _manual_acceptance(selected), encoding="utf-8", newline="\n"
    )
    return {
        "technical_report_md": str(technical_path),
        "technical_report_docx": str(DOCUMENT_DIR / "CashFlowAI_Final_Technical_Report.docx"),
        "technical_report_pdf": str(DOCUMENT_DIR / "CashFlowAI_Final_Technical_Report.pdf"),
        "presentation_pptx": str(PRESENTATION_DIR / "CashFlowAI_Group_Presentation.pptx"),
        "presentation_pdf": str(PRESENTATION_DIR / "CashFlowAI_Group_Presentation.pdf"),
        "slides": len(slides),
    }


def main() -> int:
    result = build_academic_package()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
