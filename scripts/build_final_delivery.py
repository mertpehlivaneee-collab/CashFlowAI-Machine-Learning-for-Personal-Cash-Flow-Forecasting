#!/usr/bin/env python3
"""Build the single final CashFlowAI Downloads delivery package."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_academic_package import _pdf_from_html
from scripts.build_handover import _find_edge, _markdown_to_html


V2 = ROOT / "data/interim/resampling_v2"
ARTIFACTS = ROOT / "artifacts/modeling"
REPORTS = ROOT / "reports"
MODEL_REPORT_DIR = REPORTS / "modeling"
DOCS = ROOT / "docs"
PRESENTATION = ROOT / "presentation"
FINAL_REPORTS = REPORTS / "final"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _copy(source: Path, target: Path, inventory: list[dict]) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    source_hash = _sha256(source)
    target_hash = _sha256(target)
    if source_hash != target_hash:
        raise ValueError(f"Copy hash mismatch: {source} -> {target}")
    inventory.append(
        {
            "relative_path": target.relative_to(target.parents[len(target.relative_to(target.parents[0]).parts) - 1]).as_posix()
            if False
            else target.as_posix(),
            "source": source.relative_to(ROOT).as_posix(),
            "size_bytes": target.stat().st_size,
            "sha256": target_hash,
        }
    )


def _start_here() -> str:
    return """# CashFlowAI Final Delivery

## Read this first

This package contains the validated final technical project.

### Application

Open `01_Application`.

```powershell
.\run_dashboard.ps1
```

The dashboard does not retrain a model. It reads the saved model and prediction
artifacts in `04_Results`. Install `07_Reproduction/requirements.txt` first if
Streamlit is not available.

The experimental `Upload Transactions` page additionally uses
`01_Application/experiments/catboost/models/catboost_cashflow.cbm` and the
synthetic `cashflowai_sample_transactions.csv`. Do not upload real personal
banking data.

### Main model input

For the prepared global model dataset, use:

`02_Model_Inputs/forecasting_features.parquet`

The split is already included in the `split` column. Use
`02_Model_Inputs/split_manifest.parquet` for a split audit or optional join.

Do not use `sampled_transactions.parquet` directly for model training. It is
the full corrected source transaction extract kept for reference and
reproduction.

### Trained model

The selected full 18-feature LightGBM model is:

`03_Trained_Model/lgbm_full18.txt`

The selected validation candidate was the uncalibrated full 18-feature tuned
LightGBM reference. The saved deployment manifest contains the predictor order,
target, metrics, calibration, alert threshold and interval configuration.

### Results

Use `04_Results` for:

- test metrics
- per-customer evaluation artifacts
- prediction tables
- validation and test comparisons
- plots and explainability
- optimization study history and experiment comparisons
- independent audit and final-closure evidence
- deployment and evaluation manifests

### Academic documents

Use `05_Academic_Documents` for the final technical report, proposal, methodology,
audit evidence, assessment matrix, process evidence and reflection template.

### Presentation

Use `06_Presentation` for the PowerPoint, PDF, speaker notes, demo script and
viva question guide.

### Reproduction

Use `07_Reproduction` for sourced code, dependency pins, setup instructions and
end-to-end command sequence.

### Checksums

Every payload file is listed in `08_Checksums/handover_manifest.json` and
`08_Checksums/SHA256SUMS`.

## Important limitations

The data are synthetic. Evaluation is customer-disjoint rather than future-year.
The target is next-week transaction cash flow, not account balance, credit risk
or financial advice. Team number, contribution percentages, academic approval,
reflections and final submission remain human actions.
"""


def build_final_delivery(staging: Path) -> dict:
    staging = staging.resolve()
    if staging.exists():
        raise FileExistsError(f"Staging destination already exists: {staging}")
    delivery = (staging / "CashFlowAI_Final_Delivery").resolve()
    folders = (
        "01_Application/src/cashflowai",
        "01_Application/experiments/catboost/models",
        "02_Model_Inputs",
        "03_Trained_Model",
        "04_Results/figures",
        "04_Results/explainability",
        "04_Results/optimization",
        "04_Results/reproducibility",
        "04_Results/additional_experiments",
        "05_Academic_Documents",
        "06_Presentation",
        "07_Reproduction/src/cashflowai",
        "07_Reproduction/scripts",
        "07_Reproduction/tests",
        "07_Reproduction/docs",
        "08_Checksums",
    )
    for folder in folders:
        (delivery / folder).mkdir(parents=True, exist_ok=True)
    inventory: list[dict] = []
    mappings = [
        (ROOT / "app.py", "01_Application/app.py"),
        (ROOT / "upload_backend.py", "01_Application/upload_backend.py"),
        (ROOT / "cashflowai_sample_transactions.csv", "01_Application/cashflowai_sample_transactions.csv"),
        (ROOT / "experiments/catboost/models/catboost_cashflow.cbm", "01_Application/experiments/catboost/models/catboost_cashflow.cbm"),
        (ROOT / "run_dashboard.ps1", "01_Application/run_dashboard.ps1"),
        (V2 / "forecasting_features.parquet", "02_Model_Inputs/forecasting_features.parquet"),
        (V2 / "split_manifest.parquet", "02_Model_Inputs/split_manifest.parquet"),
        (V2 / "customer_week_panel.parquet", "02_Model_Inputs/customer_week_panel.parquet"),
        (V2 / "sampled_transactions.parquet", "02_Model_Inputs/sampled_transactions.parquet"),
        (V2 / "sampled_customers.parquet", "02_Model_Inputs/sampled_customers.parquet"),
        (V2 / "sample_manifest.parquet", "02_Model_Inputs/sample_manifest.parquet"),
        (V2 / "eligible_customer_profile.parquet", "02_Model_Inputs/eligible_customer_profile.parquet"),
        (V2 / "preprocessing_completion_manifest.json", "02_Model_Inputs/preprocessing_completion_manifest.json"),
        (DOCS / "data/v2_data_dictionary.md", "02_Model_Inputs/V2_Data_Dictionary.md"),
        (ARTIFACTS / "models/lgbm_full18.txt", "03_Trained_Model/lgbm_full18.txt"),
        (ARTIFACTS / "manifests/selected_model_configuration.json", "03_Trained_Model/selected_model_configuration.json"),
        (MODEL_REPORT_DIR / "model_card.md", "03_Trained_Model/model_card.md"),
        (MODEL_REPORT_DIR / "model_card.json", "03_Trained_Model/model_card.json"),
        (ARTIFACTS / "manifests/deployment_manifest.json", "04_Results/deployment_manifest.json"),
        (ARTIFACTS / "manifests/evaluation_manifest.json", "04_Results/evaluation_manifest.json"),
        (ARTIFACTS / "manifests/model_selection_decision.json", "04_Results/reproducibility/model_selection_decision.json"),
        (ARTIFACTS / "manifests/test_unlock.json", "04_Results/reproducibility/test_unlock.json"),
        (ARTIFACTS / "manifests/test_unlock_metadata_repair.json", "04_Results/reproducibility/test_unlock_metadata_repair.json"),
        (ARTIFACTS / "manifests/experiment_contract.json", "04_Results/reproducibility/experiment_contract.json"),
        (ARTIFACTS / "manifests/optimization_contract.json", "04_Results/reproducibility/optimization_contract.json"),
        (ARTIFACTS / "manifests/grouped_cv_folds.json", "04_Results/reproducibility/grouped_cv_folds.json"),
        (ARTIFACTS / "manifests/environment.json", "04_Results/reproducibility/environment.json"),
        (ARTIFACTS / "predictions/test_predictions.parquet", "04_Results/test_predictions.parquet"),
        (ARTIFACTS / "predictions/selected_test_predictions.parquet", "04_Results/selected_test_predictions.parquet"),
        (REPORTS / "modeling/test_metrics.csv", "04_Results/test_metrics.csv"),
        (REPORTS / "modeling/test_subgroup_metrics.csv", "04_Results/test_subgroup_metrics.csv"),
        (REPORTS / "modeling/validation_candidate_comparison.csv", "04_Results/validation_candidate_comparison.csv"),
        (REPORTS / "modeling/validation_model_comparison.csv", "04_Results/validation_model_comparison.csv"),
        (REPORTS / "modeling/grouped_cv_results.csv", "04_Results/grouped_cv_results.csv"),
        (REPORTS / "modeling/objective_comparison.csv", "04_Results/objective_comparison.csv"),
        (REPORTS / "modeling/experiment_comparison.csv", "04_Results/optimization/experiment_comparison.csv"),
        (REPORTS / "modeling/optimization_methodology.md", "04_Results/optimization/optimization_methodology.md"),
        (REPORTS / "modeling/optimization_methodology.json", "04_Results/optimization/optimization_methodology.json"),
        (REPORTS / "modeling/optimization_summary.md", "04_Results/optimization_summary.md"),
        (REPORTS / "modeling/optimization_summary.json", "04_Results/optimization_summary.json"),
        (REPORTS / "modeling/additional_model_experiments.md", "04_Results/additional_experiments/additional_model_experiments.md"),
        (REPORTS / "modeling/additional_model_experiments.json", "04_Results/additional_experiments/additional_model_experiments.json"),
        (REPORTS / "data_inspection/upload_integration_summary.md", "04_Results/additional_experiments/upload_integration_summary.md"),
        (REPORTS / "data_inspection/upload_integration_summary.json", "04_Results/additional_experiments/upload_integration_summary.json"),
        (REPORTS / "data_inspection/upload_feature_parity.md", "04_Results/additional_experiments/upload_feature_parity.md"),
        (REPORTS / "data_inspection/upload_feature_parity.json", "04_Results/additional_experiments/upload_feature_parity.json"),
        (ROOT / "experiments/catboost/results/catboost_metrics.json", "04_Results/additional_experiments/catboost_metrics.json"),
        (ROOT / "experiments/catboost/results/catboost_feature_importance.csv", "04_Results/additional_experiments/catboost_feature_importance.csv"),
        (ROOT / "experiments/catboost/results/catboost_test_predictions.csv", "04_Results/additional_experiments/catboost_test_predictions.csv"),
        (ROOT / "experiments/xgboost/results/xgboost_metrics.json", "04_Results/additional_experiments/xgboost_metrics.json"),
        (ROOT / "experiments/xgboost/results/xgboost_feature_importance.csv", "04_Results/additional_experiments/xgboost_feature_importance.csv"),
        (ROOT / "experiments/xgboost/results/xgboost_test_predictions.csv", "04_Results/additional_experiments/xgboost_test_predictions.csv"),
        (REPORTS / "modeling/feature_ablation.md", "04_Results/optimization/feature_ablation.md"),
        (REPORTS / "modeling/model_selection_decision.md", "04_Results/optimization/model_selection_decision.md"),
        (REPORTS / "modeling/model_selection_decision.json", "04_Results/optimization/model_selection_decision.json"),
        (REPORTS / "modeling/calibration_and_uncertainty.md", "04_Results/optimization/calibration_and_uncertainty.md"),
        (REPORTS / "modeling/execution_log.md", "04_Results/optimization/execution_log.md"),
        (REPORTS / "modeling/test_unlock_metadata_repair.json", "04_Results/reproducibility/test_unlock_metadata_repair_public_copy.json"),
        (ARTIFACTS / "optuna/study_trials.csv", "04_Results/optimization/study_trials.csv"),
        (ARTIFACTS / "optuna/cashflowai_optuna.sqlite3", "04_Results/optimization/cashflowai_optuna.sqlite3"),
        (ARTIFACTS / "bootstrap_uncertainty.json", "04_Results/bootstrap_uncertainty.json"),
        (ARTIFACTS / "explainability/feature_importance.csv", "04_Results/explainability/feature_importance.csv"),
        (ARTIFACTS / "explainability/shap_values_sample.csv", "04_Results/explainability/shap_values_sample.csv"),
        (ROOT / "README.md", "05_Academic_Documents/Project_README.md"),
        (ROOT / "CashFlowAI_Updated_Project_Proposal.docx", "05_Academic_Documents/CashFlowAI_Updated_Project_Proposal.docx"),
        (ROOT / "CashFlowAI_Updated_Project_Proposal.pdf", "05_Academic_Documents/CashFlowAI_Updated_Project_Proposal.pdf"),
        (FINAL_REPORTS / "CashFlowAI_Final_Technical_Report.md", "05_Academic_Documents/CashFlowAI_Final_Technical_Report.md"),
        (FINAL_REPORTS / "CashFlowAI_Final_Technical_Report.docx", "05_Academic_Documents/CashFlowAI_Final_Technical_Report.docx"),
        (FINAL_REPORTS / "CashFlowAI_Final_Technical_Report.pdf", "05_Academic_Documents/CashFlowAI_Final_Technical_Report.pdf"),
        (FINAL_REPORTS / "CashFlowAI_Current_State_Formal_Report.pdf", "05_Academic_Documents/CashFlowAI_Current_State_Formal_Report.pdf"),
        (FINAL_REPORTS / "CashFlowAI_Handover_Integration_Formal_Report.pdf", "05_Academic_Documents/CashFlowAI_Handover_Integration_Formal_Report.pdf"),
        (DOCS / "data/resampling_v2_methodology.md", "05_Academic_Documents/V2_Methodology.md"),
        (DOCS / "data/v2_data_dictionary.md", "05_Academic_Documents/V2_Data_Dictionary.md"),
        (DOCS / "assessment/assessment_compliance_matrix.md", "05_Academic_Documents/Assessment_Compliance_Matrix.md"),
        (DOCS / "assessment/team_process_evidence.md", "05_Academic_Documents/Team_Process_Evidence.md"),
        (DOCS / "assessment/reflection_template.md", "05_Academic_Documents/Reflection_Template.md"),
        (DOCS / "assessment/literature_review.md", "05_Academic_Documents/Literature_Review.md"),
        (REPORTS / "audits/stage_04f_independent_audit.md", "05_Academic_Documents/Stage_04F_Independent_Audit.md"),
        (REPORTS / "audits/stage_04f_schema_correction.md", "05_Academic_Documents/Stage_04F_Schema_Correction.md"),
        (REPORTS / "audits/stage_04g_closure.md", "05_Academic_Documents/Stage_04G_Closure.md"),
        (REPORTS / "audits/model_optimization_independent_audit.md", "05_Academic_Documents/Model_Optimization_Independent_Audit.md"),
        (REPORTS / "audits/model_optimization_independent_audit.json", "05_Academic_Documents/Model_Optimization_Independent_Audit.json"),
        (REPORTS / "audits/dashboard_manual_acceptance.md", "05_Academic_Documents/Dashboard_Manual_Acceptance.md"),
        (REPORTS / "audits/final_project_closure.md", "05_Academic_Documents/Final_Project_Closure.md"),
        (REPORTS / "audits/final_project_closure.json", "05_Academic_Documents/Final_Project_Closure.json"),
        (PRESENTATION / "CashFlowAI_Group_Presentation.pptx", "06_Presentation/CashFlowAI_Group_Presentation.pptx"),
        (PRESENTATION / "CashFlowAI_Group_Presentation.pdf", "06_Presentation/CashFlowAI_Group_Presentation.pdf"),
        (PRESENTATION / "Speaker_Notes.md", "06_Presentation/Speaker_Notes.md"),
        (PRESENTATION / "Demo_Script.md", "06_Presentation/Demo_Script.md"),
        (PRESENTATION / "Viva_QA_Guide.md", "06_Presentation/Viva_QA_Guide.md"),
        (ROOT / "requirements.txt", "07_Reproduction/requirements.txt"),
        (ROOT / "requirements-dev.txt", "07_Reproduction/requirements-dev.txt"),
        (DOCS / "project_management/reproduction_instructions.md", "07_Reproduction/docs/Reproduction_Instructions.md"),
    ]
    for source, relative in mappings:
        _copy(source, delivery / relative, inventory)
    # Copy application package and all source/reproduction scripts.
    for source in sorted((ROOT / "src/cashflowai").glob("*.py")):
        _copy(source, delivery / "01_Application/src/cashflowai" / source.name, inventory)
        _copy(source, delivery / "07_Reproduction/src/cashflowai" / source.name, inventory)
    for source in sorted((ROOT / "scripts").glob("*.py")):
        _copy(source, delivery / "07_Reproduction/scripts" / source.name, inventory)
    for source in sorted((ROOT / "experiments").rglob("*")):
        if source.is_file() and "__pycache__" not in source.parts:
            relative = source.relative_to(ROOT / "experiments")
            _copy(source, delivery / "07_Reproduction/experiments" / relative, inventory)
    for source in sorted((ROOT / "tests").glob("*.py")):
        _copy(source, delivery / "07_Reproduction/tests" / source.name, inventory)
    _copy(ROOT / "conftest.py", delivery / "07_Reproduction/conftest.py", inventory)
    # Plots and dashboard screenshots.
    for folder in (REPORTS / "figures/modeling", REPORTS / "figures/dashboard"):
        for source in sorted(folder.glob("*")):
            if source.is_file():
                target_group = "04_Results/figures" if "modeling" in folder.name else "06_Presentation/dashboard_screenshots"
                _copy(source, delivery / target_group / source.name, inventory)
    start_markdown = _start_here()
    (delivery / "START_HERE.md").write_text(start_markdown, encoding="utf-8", newline="\n")
    _pdf_from_html(
        f"<html><body><pre style='font-family:Arial;white-space:pre-wrap'>{start_markdown}</pre></body></html>",
        delivery / "START_HERE.pdf",
    )
    inventory.append(
        {
            "relative_path": "START_HERE.md",
            "source": "generated",
            "size_bytes": (delivery / "START_HERE.md").stat().st_size,
            "sha256": _sha256(delivery / "START_HERE.md"),
        }
    )
    inventory.append(
        {
            "relative_path": "START_HERE.pdf",
            "source": "generated",
            "size_bytes": (delivery / "START_HERE.pdf").stat().st_size,
            "sha256": _sha256(delivery / "START_HERE.pdf"),
        }
    )
    # Normalize inventory paths to delivery-relative paths.
    for item in inventory:
        path = Path(item["relative_path"])
        if path.is_absolute():
            item["relative_path"] = path.relative_to(delivery).as_posix()
    checksums = delivery / "08_Checksums/SHA256SUMS"
    checksums.write_text(
        "\n".join(
            f"{item['sha256']}  {item['relative_path']}"
            for item in sorted(inventory, key=lambda x: x["relative_path"])
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    manifest = {
        "schema_version": "1.0",
        "delivery_name": "CashFlowAI_Final_Delivery",
        "files": sorted(inventory, key=lambda x: x["relative_path"]),
        "file_count_before_manifest": len(inventory),
        "total_size_bytes_before_manifest": sum(item["size_bytes"] for item in inventory),
        "checksums_file": {
            "relative_path": "08_Checksums/SHA256SUMS",
            "size_bytes": checksums.stat().st_size,
            "sha256": _sha256(checksums),
        },
        "model_input": "02_Model_Inputs/forecasting_features.parquet",
        "trained_model": "03_Trained_Model/lgbm_full18.txt",
        "raw_dataset_included": False,
        "historical_handover_included": False,
    }
    manifest_path = delivery / "08_Checksums/handover_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    all_files = sorted(path for path in delivery.rglob("*") if path.is_file())
    return {
        "staging": str(staging),
        "delivery": str(delivery),
        "file_count": len(all_files),
        "total_size_bytes": sum(path.stat().st_size for path in all_files),
        "manifest_sha256": _sha256(manifest_path),
        "checksums_sha256": _sha256(checksums),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staging", type=Path, required=True)
    args = parser.parse_args()
    result = build_final_delivery(args.staging)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
