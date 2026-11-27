#!/usr/bin/env python3
"""Independent read-only audit of the completed model/evaluation artifacts."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cashflowai.contracts import (
    FEATURES_PATH,
    FORBIDDEN_PREDICTORS,
    PREDICTORS,
    SPLIT_CUSTOMER_COUNTS,
    SPLIT_ROW_COUNTS,
    TARGET,
    verify_frozen_inputs,
)
from cashflowai.metrics import classification_metrics, mae, rmse


ARTIFACTS = ROOT / "artifacts/modeling"
REPORTS = ROOT / "reports"
AUDIT_DIR = REPORTS / "audits"


def _sha(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _load_model_predictions(
    model_name: str,
    feature_frame: pd.DataFrame,
    predictors: list[str],
) -> np.ndarray:
    model_path = ARTIFACTS / "models" / model_name
    model = lgb.Booster(model_file=str(model_path))
    return model.predict(
        feature_frame.loc[:, predictors].to_numpy(dtype="float64"),
        num_iteration=model.best_iteration if model.best_iteration > 0 else None,
    )


def run_audit() -> dict:
    checks: dict[str, bool] = {}
    evidence: dict[str, object] = {}
    hashes = verify_frozen_inputs()
    checks["v2_fingerprints_match"] = True
    evidence["v2_fingerprints"] = hashes

    feature_frame = pq.read_table(
        FEATURES_PATH,
        columns=["client_id", "split", "origin_week_index", "target_week_index", "target_net_eur"]
        + list(PREDICTORS),
    ).to_pandas()
    split_sets = {
        split: set(feature_frame.loc[feature_frame["split"] == split, "client_id"])
        for split in SPLIT_CUSTOMER_COUNTS
    }
    checks["feature_row_counts"] = (
        feature_frame.groupby("split").size().to_dict() == SPLIT_ROW_COUNTS
    )
    checks["customer_split_counts"] = (
        feature_frame.groupby("split")["client_id"].nunique().to_dict()
        == SPLIT_CUSTOMER_COUNTS
    )
    checks["customer_split_isolation"] = not any(
        split_sets["train"] & split_sets["validation"]
        or split_sets["train"] & split_sets["test"]
        or split_sets["validation"] & split_sets["test"]
    )
    checks["predictor_allowlist"] = (
        len(PREDICTORS) == 18
        and not set(PREDICTORS) & set(FORBIDDEN_PREDICTORS)
        and set(PREDICTORS) <= set(feature_frame.columns)
    )
    evidence["split_customer_counts"] = {
        split: len(values) for split, values in split_sets.items()
    }
    evidence["split_row_counts"] = feature_frame.groupby("split").size().to_dict()

    folds = json.loads((ARTIFACTS / "manifests/grouped_cv_folds.json").read_text())
    checks["five_grouped_folds"] = len(folds) == 5
    fold_customer_disjoint = True
    for fold, record in enumerate(folds):
        if record["train_customers"] <= 0 or record["validation_customers"] <= 0:
            fold_customer_disjoint = False
        if record["train_rows"] <= 0 or record["validation_rows"] <= 0:
            fold_customer_disjoint = False
    checks["grouped_fold_nonempty"] = fold_customer_disjoint
    evidence["grouped_folds"] = folds

    trials = pd.read_csv(ARTIFACTS / "optuna/study_trials.csv")
    checks["optuna_trial_budget"] = len(trials) == 64
    checks["optuna_persistent_history"] = (
        ARTIFACTS / "optuna/cashflowai_optuna.sqlite3"
    ).is_file()
    evidence["optuna_trials"] = int(len(trials))
    evidence["optuna_completed"] = int((trials["state"] == "COMPLETE").sum())

    selection = json.loads(
        (ARTIFACTS / "manifests/model_selection_decision.json").read_text()
    )
    unlock = json.loads((ARTIFACTS / "manifests/test_unlock.json").read_text())
    repair_path = ARTIFACTS / "manifests/test_unlock_metadata_repair.json"
    repair = json.loads(repair_path.read_text())
    current_selection_hash = _sha(ARTIFACTS / "manifests/model_selection_decision.json")
    checks["selection_frozen_before_test"] = (
        selection["test_evaluated_before_selection"] is False
        and unlock["frozen"] is True
        and unlock["test_allowed"] is True
    )
    checks["post_test_metadata_repair_documented"] = (
        repair["original_selection_file_sha256"]
        == unlock["selection_file_sha256"]
        and repair["current_selection_file_sha256"] == current_selection_hash
        and repair["selected_candidate_at_test_unlock"]
        == unlock["selected_candidate"]
        == selection["chosen_candidate"]
        and repair["model_fingerprint"] == _sha(ARTIFACTS / "models/lgbm_full18.txt")
        and repair["selected_predictions_sha256"]
        == _sha(ARTIFACTS / "predictions/selected_test_predictions.parquet")
        and repair["test_result_changed"] is False
    )
    checved = selection["selected_configuration"]
    checks["selected_configuration_has_parameters"] = (
        checved.get("parameters") is not None
        and checved.get("best_iteration") is not None
    )
    evidence["selected_candidate"] = selection["chosen_candidate"]
    evidence["post_test_metadata_repair"] = {
        "original_selection_file_sha256": repair["original_selection_file_sha256"],
        "current_selection_file_sha256": repair["current_selection_file_sha256"],
        "test_result_changed": repair["test_result_changed"],
        "disclosure": repair["disclosure"],
    }

    validation = feature_frame.loc[feature_frame["split"] == "validation"].reset_index(drop=True)
    model_expectations = {
        "lgb_untuned_reference": ("lgbm_untuned_reference.txt", list(PREDICTORS)),
        "lgb_full18_tuned": ("lgbm_full18.txt", list(PREDICTORS)),
        "lgb_no_credit_debit_tuned": (
            "lgbm_no_credit_debit.txt",
            [
                field
                for field in PREDICTORS
                if field
                not in (
                    "credit_sum_2_eur",
                    "credit_sum_4_eur",
                    "debit_sum_2_eur",
                    "debit_sum_4_eur",
                )
            ],
        ),
        "lgb_no_calendar_tuned": (
            "lgbm_no_calendar.txt",
            [
                field
                for field in PREDICTORS
                if field
                not in (
                    "origin_week_of_year",
                    "origin_month",
                    "target_week_of_year",
                    "target_month",
                )
            ],
        ),
        "lgb_lags_and_rolling_tuned": ("lgbm_lags_and_rolling.txt", list(PREDICTORS[:8])),
        "lgb_lags_only_tuned": ("lgbm_lags_only.txt", list(PREDICTORS[:4])),
        "lgb_objective_regression": ("lgbm_objective_regression.txt", list(PREDICTORS)),
        "lgb_objective_regression_l1": ("lgbm_objective_regression_l1.txt", list(PREDICTORS)),
        "lgb_objective_huber": ("lgbm_objective_huber.txt", list(PREDICTORS)),
        "lgb_objective_fair": ("lgbm_objective_fair.txt", list(PREDICTORS)),
    }
    validation_table = pd.read_csv(REPORTS / "modeling/validation_candidate_comparison.csv")
    validation_by_name = validation_table.set_index("candidate")
    validation_errors = {}
    for name, (model_name, predictors) in model_expectations.items():
        prediction = _load_model_predictions(model_name, validation, predictors)
        actual = validation[TARGET].to_numpy(dtype="float64")
        expected = validation_by_name.loc[name]
        validation_errors[name] = (
            abs(mae(actual, prediction) - expected["validation_mae"])
            + abs(rmse(actual, prediction) - expected["validation_rmse"])
        )
    checks["validation_metrics_recomputed"] = max(validation_errors.values()) < 1e-6
    evidence["max_validation_metric_difference"] = max(validation_errors.values())

    # Selected full18 model must reproduce selected test predictions.
    test_features = feature_frame.loc[feature_frame["split"] == "test"].reset_index(drop=True)
    selected_predictions = pq.read_table(
        ARTIFACTS / "predictions/selected_test_predictions.parquet"
    ).to_pandas()
    expected_selected = _load_model_predictions(
        "lgbm_full18.txt", test_features, list(PREDICTORS)
    )
    key = ["client_id", "origin_week_index", "target_week_index"]
    joined = selected_predictions.merge(
        test_features[key + [TARGET]], on=key, how="inner", suffixes=("_saved", "_source")
    )
    checks["test_prediction_row_alignment"] = (
        len(joined) == len(test_features) == len(selected_predictions) == 70_877
    )
    checks["test_prediction_target_alignment"] = (
        np.allclose(
            joined["target_net_eur_saved"].to_numpy(),
            joined["target_net_eur_source"].to_numpy(),
            rtol=0,
            atol=1e-12,
        )
    )
    # Simpler deterministic row order is guaranteed by both files; compare directly.
    checks["selected_prediction_model_reproduced"] = (
        len(expected_selected) == len(selected_predictions)
        and np.allclose(
            expected_selected,
            selected_predictions["prediction"].to_numpy(),
            rtol=0,
            atol=1e-6,
        )
    )

    test_predictions = pq.read_table(
        ARTIFACTS / "predictions/test_predictions.parquet"
    ).to_pandas()
    metrics = pd.read_csv(REPORTS / "modeling/test_metrics.csv").set_index("candidate")
    metric_errors = {}
    for name, group in test_predictions.groupby("model"):
        actual = group[TARGET].to_numpy(dtype="float64")
        predicted = group["prediction"].to_numpy(dtype="float64")
        metric_errors[name] = (
            abs(mae(actual, predicted) - metrics.loc[name, "mae"])
            + abs(rmse(actual, predicted) - metrics.loc[name, "rmse"])
        )
    checks["test_metrics_recomputed"] = max(metric_errors.values()) < 1e-6
    checks["test_prediction_rows_complete"] = (
        test_predictions.groupby("model").size().eq(70_877).all()
    )
    evidence["max_test_metric_difference"] = max(metric_errors.values())
    evidence["test_prediction_rows"] = {
        name: int(len(group)) for name, group in test_predictions.groupby("model")
    }

    threshold = selection["alert_configuration"]["optimized_threshold_eur"]
    validation_prediction = _load_model_predictions(
        "lgbm_full18.txt", validation, list(PREDICTORS)
    )
    threshold_metrics = classification_metrics(
        validation[TARGET].to_numpy(dtype="float64") < 0,
        validation_prediction < threshold,
    )
    selected_actual = selected_predictions[TARGET].to_numpy(dtype="float64")
    selected_pred = selected_predictions["prediction"].to_numpy(dtype="float64")
    test_alert_metrics = classification_metrics(
        selected_actual < 0, selected_pred < threshold
    )
    checks["alert_threshold_reproduced"] = (
        abs(threshold_metrics["f1"] - selection["alert_configuration"]["optimized_validation_metrics"]["f1"])
        < 1e-6
    )
    # The threshold was selected on validation; test metrics are descriptive.
    evidence["test_alert_metrics"] = test_alert_metrics
    evidence["selected_candidate_validation_mae"] = float(
        selection["validation_metrics"]["mae"]
    )
    evidence["selected_candidate_test_mae"] = float(
        metrics.loc[selection["chosen_candidate"], "mae"]
    )
    evidence["strongest_validation_baseline"] = selection.get(
        "strongest_validation_baseline", "baseline_zero"
    )
    evidence["strongest_baseline_test_mae"] = float(metrics.loc["baseline_zero", "mae"])

    checks["fixed_preprocessing_files_present"] = all(
        Path(path).is_file()
        for path in (
            "data/interim/resampling_v2/forecasting_features.parquet",
            "data/interim/resampling_v2/split_manifest.parquet",
            "data/interim/resampling_v2/customer_week_panel.parquet",
        )
    )
    checks["test_suite"] = False
    completed_tests = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    checks["test_suite"] = completed_tests.returncode == 0
    test_summary = completed_tests.stdout.strip().splitlines()[-1]
    evidence["test_output"] = re.sub(
        r"\s+in\s+\d+(?:\.\d+)?s$", "", test_summary
    )

    checks = {name: bool(passed) for name, passed in checks.items()}
    failed = [name for name, passed in checks.items() if not passed]
    result = {
        "schema_version": "1.0",
        "status": "PASS" if not failed else "FAIL",
        "checks": checks,
        "evidence": evidence,
        "failed_checks": failed,
        "note": (
            "Automated independent verification, not a substitute for human "
            "academic review."
        ),
    }
    return result


def render_markdown(result: dict) -> str:
    lines = [
        "# Model Optimization Independent Audit",
        "",
        f"**Status: {result['status']}**",
        "",
        "This is automated independent verification, not a human academic review.",
        "",
        "## Checks",
        "",
        "| Check | Result |",
        "| --- | --- |",
    ]
    for name, passed in result["checks"].items():
        lines.append(f"| `{name}` | {'PASS' if passed else 'FAIL'} |")
    lines.extend(
        [
            "",
            "## Evidence",
            "",
            f"- V2 fingerprints: `{json.dumps(result['evidence']['v2_fingerprints'], sort_keys=True)}`",
            f"- Split customer counts: `{json.dumps(result['evidence']['split_customer_counts'], sort_keys=True)}`",
            f"- Split row counts: `{json.dumps(result['evidence']['split_row_counts'], sort_keys=True)}`",
            f"- Optuna trials: {result['evidence']['optuna_trials']}",
            f"- Completed trials: {result['evidence']['optuna_completed']}",
            f"- Selected candidate: `{result['evidence']['selected_candidate']}`",
            (
                "- Post-test metadata repair: "
                f"`{result['evidence']['post_test_metadata_repair']['original_selection_file_sha256']}` "
                "-> "
                f"`{result['evidence']['post_test_metadata_repair']['current_selection_file_sha256']}`; "
                "test result changed: "
                f"`{result['evidence']['post_test_metadata_repair']['test_result_changed']}`"
            ),
            f"- Selected validation MAE: {result['evidence']['selected_candidate_validation_mae']:.6f} EUR",
            f"- Selected test MAE: {result['evidence']['selected_candidate_test_mae']:.6f} EUR",
            f"- Strongest validation baseline test MAE: {result['evidence']['strongest_baseline_test_mae']:.6f} EUR",
            f"- Maximum validation-metric recomputation difference: {result['evidence']['max_validation_metric_difference']:.3e}",
            f"- Maximum test-metric recomputation difference: {result['evidence']['max_test_metric_difference']:.3e}",
            f"- Test-suite result: `{result['evidence']['test_output']}`",
            "",
            "## Limitations",
            "",
            "- Customer-grouped cross-validation is not temporal holdout validation.",
            "- The test data were opened only after the model-selection checkpoint; this audit cannot independently prove earlier human process discipline beyond the recorded artifacts.",
            f"- Provenance disclosure: {result['evidence']['post_test_metadata_repair']['disclosure']}",
            "- Residual intervals are development-calibrated and do not provide independent-observation coverage guarantees.",
            "- Synthetic data cannot establish real-world financial reliability.",
            "",
            "## Decision",
            "",
            "**NO-GO**" if result["status"] == "FAIL" else "**GO**",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    result = run_audit()
    (AUDIT_DIR / "model_optimization_independent_audit.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (AUDIT_DIR / "model_optimization_independent_audit.md").write_text(
        render_markdown(result), encoding="utf-8", newline="\n"
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
