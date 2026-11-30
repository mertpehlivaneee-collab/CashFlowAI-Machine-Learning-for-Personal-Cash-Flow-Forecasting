#!/usr/bin/env python3
"""Train, optimize and evaluate CashFlowAI on the frozen V2 feature contract."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cashflowai.baselines import baseline_predictions
from cashflowai.contracts import (
    FORBIDDEN_PREDICTORS,
    FEATURES_PATH,
    PREDICTORS,
    ROOT,
    SEED,
    SPLIT_CUSTOMER_COUNTS,
    SPLIT_ROW_COUNTS,
    TARGET,
    THREADS,
    LoadedData,
    experiment_contract,
    load_modeling_data,
    sha256_file,
    verify_frozen_inputs,
    write_json,
)
from cashflowai.metrics import (
    classification_metrics,
    customer_metrics,
    macro_customer_mae,
    mae,
    mean_signed_error,
    percentage_change,
    regression_metrics,
    rmse,
)


ARTIFACT_DIR = ROOT / "artifacts/modeling"
MODEL_DIR = ARTIFACT_DIR / "models"
PREDICTION_DIR = ARTIFACT_DIR / "predictions"
MANIFEST_DIR = ARTIFACT_DIR / "manifests"
OPTUNA_DIR = ARTIFACT_DIR / "optuna"
EXPLAIN_DIR = ARTIFACT_DIR / "explainability"
REPORT_DIR = ROOT / "reports/modeling"
FIGURE_DIR = ROOT / "reports/figures/modeling"
EXECUTION_LOG = REPORT_DIR / "execution_log.md"
CHECKPOINT = MANIFEST_DIR / "checkpoint.json"
CONTRACT_PATH = MANIFEST_DIR / "experiment_contract.json"
OPTIMIZATION_CONTRACT_PATH = MANIFEST_DIR / "optimization_contract.json"
SELECTION_PATH = MANIFEST_DIR / "model_selection_decision.json"
TEST_UNLOCK_PATH = MANIFEST_DIR / "test_unlock.json"
DEPLOYMENT_MANIFEST_PATH = MANIFEST_DIR / "deployment_manifest.json"
OPTUNA_DB = OPTUNA_DIR / "cashflowai_optuna.sqlite3"

OBJECTIVES = ("regression", "regression_l1", "huber", "fair")
TRIALS = 64
TIMEOUT_SECONDS = 6 * 60 * 60
EARLY_STOPPING_ROUNDS = 70


def _ensure_directories() -> None:
    for path in (
        ARTIFACT_DIR,
        MODEL_DIR,
        PREDICTION_DIR,
        MANIFEST_DIR,
        OPTUNA_DIR,
        EXPLAIN_DIR,
        REPORT_DIR,
        FIGURE_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def _log(stage: str, status: str, **values: Any) -> None:
    _ensure_directories()
    payload = {"stage": stage, "status": status, **values}
    if not EXECUTION_LOG.exists():
        EXECUTION_LOG.write_text(
            "# CashFlowAI Modeling Execution Log\n\n", encoding="utf-8"
        )
    with EXECUTION_LOG.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(
            f"- {datetime.now(timezone.utc).isoformat()} | `{stage}` | "
            f"**{status}** | `{json.dumps(values, sort_keys=True, default=str)}`\n"
        )
    checkpoint = {}
    if CHECKPOINT.exists():
        checkpoint = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    checkpoint[stage] = {
        "status": status,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        **values,
    }
    write_json(CHECKPOINT, checkpoint)


def _atomic_save_joblib(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(value, temp)
    os.replace(temp, path)


def _atomic_save_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False, encoding="utf-8")
    os.replace(temp, path)


def _atomic_save_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temp, index=False, engine="pyarrow", compression="snappy")
    os.replace(temp, path)


def _save_figure(fig: plt.Figure, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"{stem}.png", dpi=170, bbox_inches="tight")
    fig.savefig(FIGURE_DIR / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def _markdown_table(frame: pd.DataFrame) -> str:
    columns = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        lines.append(
            "| " + " | ".join(str(value) for value in row) + " |"
        )
    return "\n".join(lines)


def _feature_matrix(frame: pd.DataFrame, predictors: list[str]) -> np.ndarray:
    return frame.loc[:, predictors].to_numpy(dtype="float64", copy=True)


def _target(frame: pd.DataFrame) -> np.ndarray:
    return frame[TARGET].to_numpy(dtype="float64", copy=True)


def _lightgbm_parameters(parameters: dict[str, Any]) -> dict[str, Any]:
    params = {
        "objective": parameters["objective"],
        "metric": "mae",
        "learning_rate": parameters["learning_rate"],
        "num_leaves": parameters["num_leaves"],
        "max_depth": parameters["max_depth"],
        "min_child_samples": parameters["min_child_samples"],
        "min_child_weight": parameters["min_child_weight"],
        "min_split_gain": parameters["min_split_gain"],
        "feature_fraction": parameters["feature_fraction"],
        "bagging_fraction": parameters["bagging_fraction"],
        "bagging_freq": parameters["bagging_freq"],
        "lambda_l1": parameters["lambda_l1"],
        "lambda_l2": parameters["lambda_l2"],
        "max_bin": parameters["max_bin"],
        "verbosity": -1,
        "num_threads": THREADS,
        "seed": SEED,
        "bagging_seed": SEED + 1,
        "feature_fraction_seed": SEED + 2,
        "data_random_seed": SEED + 3,
        "force_col_wise": True,
        "deterministic": True,
    }
    if parameters["objective"] == "huber":
        params["alpha"] = parameters["huber_alpha"]
    if parameters["objective"] == "fair":
        params["fair_c"] = parameters["fair_c"]
    return params


def _train_lightgbm(
    parameters: dict[str, Any],
    train_frame: pd.DataFrame,
    valid_frame: pd.DataFrame | None,
    predictors: list[str],
) -> tuple[lgb.Booster, np.ndarray | None, int, float]:
    started = time.perf_counter()
    x_train = _feature_matrix(train_frame, predictors)
    y_train = _target(train_frame)
    train_set = lgb.Dataset(x_train, label=y_train, free_raw_data=True)
    valid_sets = []
    valid_x = valid_y = None
    if valid_frame is not None:
        valid_x = _feature_matrix(valid_frame, predictors)
        valid_y = _target(valid_frame)
        valid_sets = [
            lgb.Dataset(
                valid_x,
                label=valid_y,
                reference=train_set,
                free_raw_data=True,
            )
        ]
    callbacks = [lgb.log_evaluation(0)]
    if valid_sets:
        callbacks.append(
            lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)
        )
    model = lgb.train(
        _lightgbm_parameters(parameters),
        train_set,
        num_boost_round=int(parameters["num_boost_rounds"]),
        valid_sets=valid_sets,
        callbacks=callbacks,
    )
    prediction = model.predict(valid_x, num_iteration=model.best_iteration) if valid_x is not None else None
    elapsed = time.perf_counter() - started
    return model, prediction, int(model.best_iteration or model.current_iteration()), elapsed


def _group_folds(train: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    groups = train["client_id"].astype(str).to_numpy()
    splitter = GroupKFold(n_splits=5)
    folds = list(splitter.split(np.zeros(len(train)), groups=groups))
    for train_index, valid_index in folds:
        if set(groups[train_index]) & set(groups[valid_index]):
            raise AssertionError("Grouped CV contains customer leakage")
    return folds


def _suggest_parameters(trial: optuna.Trial, objective: str) -> dict[str, Any]:
    num_leaves = trial.suggest_int("num_leaves", 12, 96, log=True)
    max_depth = trial.suggest_int("max_depth", 3, 11)
    if num_leaves > 2**max_depth:
        num_leaves = min(num_leaves, 2**max_depth)
    bagging_fraction = trial.suggest_float(
        "bagging_fraction", 0.65, 1.0, step=0.05
    )
    parameters = {
        "objective": objective,
        "learning_rate": trial.suggest_float(
            "learning_rate", 0.015, 0.12, log=True
        ),
        "num_leaves": num_leaves,
        "max_depth": max_depth,
        "min_child_samples": trial.suggest_int(
            "min_child_samples", 10, 120, log=True
        ),
        "min_child_weight": trial.suggest_float(
            "min_child_weight", 1e-3, 20.0, log=True
        ),
        "min_split_gain": trial.suggest_float(
            "min_split_gain", 1e-8, 0.2, log=True
        ),
        "feature_fraction": trial.suggest_float(
            "feature_fraction", 0.65, 1.0, step=0.05
        ),
        "bagging_fraction": bagging_fraction,
        "bagging_freq": 1 if bagging_fraction < 1.0 else 0,
        "lambda_l1": trial.suggest_float(
            "lambda_l1", 1e-8, 20.0, log=True
        ),
        "lambda_l2": trial.suggest_float(
            "lambda_l2", 1e-8, 20.0, log=True
        ),
        "max_bin": trial.suggest_categorical("max_bin", [127, 255]),
        "num_boost_rounds": trial.suggest_int(
            "num_boost_rounds", 300, 1_200, step=100
        ),
        "huber_alpha": trial.suggest_float("huber_alpha", 0.1, 10.0, log=True)
        if objective == "huber"
        else None,
        "fair_c": trial.suggest_float("fair_c", 0.1, 10.0, log=True)
        if objective == "fair"
        else None,
    }
    return parameters


def _evaluate_folds(
    parameters: dict[str, Any],
    train: pd.DataFrame,
    folds: list[tuple[np.ndarray, np.ndarray]],
    predictors: list[str],
    trial: optuna.Trial | None = None,
) -> list[dict[str, Any]]:
    records = []
    for fold_index, (train_index, valid_index) in enumerate(folds):
        fold_train = train.iloc[train_index].reset_index(drop=True)
        fold_valid = train.iloc[valid_index].reset_index(drop=True)
        model, prediction, best_iteration, elapsed = _train_lightgbm(
            parameters, fold_train, fold_valid, predictors
        )
        metrics = regression_metrics(_target(fold_valid), prediction)
        records.append(
            {
                "fold": fold_index,
                "train_rows": len(fold_train),
                "validation_rows": len(fold_valid),
                "train_customers": fold_train["client_id"].nunique(),
                "validation_customers": fold_valid["client_id"].nunique(),
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "best_iteration": best_iteration,
                "runtime_seconds": elapsed,
            }
        )
        del model
        if trial is not None:
            trial.report(metrics["mae"], fold_index)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return records


def _optuna_storage_url() -> str:
    return f"sqlite:///{(OPTUNA_DIR / 'cashflowai_optuna.sqlite3').as_posix()}"


def run_optuna(
    data: LoadedData,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[optuna.Study, pd.DataFrame]:
    study = optuna.create_study(
        study_name="cashflowai_v2_grouped_cv",
        direction="minimize",
        storage=_optuna_storage_url(),
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=SEED, multivariate=True),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=8, n_warmup_steps=1
        ),
    )

    def objective(trial: optuna.Trial) -> float:
        objective_name = OBJECTIVES[trial.number % len(OBJECTIVES)]
        parameters = _suggest_parameters(trial, objective_name)
        started = time.perf_counter()
        records = _evaluate_folds(
            parameters,
            data.train,
            folds[:2],
            list(PREDICTORS),
            trial=trial,
        )
        search_mae = float(np.mean([row["mae"] for row in records]))
        search_rmse = float(np.mean([row["rmse"] for row in records]))
        trial.set_user_attr("objective_name", objective_name)
        trial.set_user_attr("search_mae", search_mae)
        trial.set_user_attr("search_rmse", search_rmse)
        trial.set_user_attr("runtime_seconds", time.perf_counter() - started)
        return search_mae

    remaining = max(0, TRIALS - len(study.trials))
    if remaining:
        def progress_callback(current_study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
            print(
                f"Optuna trial {trial.number + 1}/{TRIALS}: "
                f"state={trial.state.name}, value={trial.value}",
                flush=True,
            )

        study.optimize(
            objective,
            n_trials=remaining,
            timeout=TIMEOUT_SECONDS,
            n_jobs=1,
            callbacks=[progress_callback],
        )
    trials = study.trials_dataframe(attrs=("number", "state", "value", "params", "user_attrs", "duration"))
    _atomic_save_csv(trials, OPTUNA_DIR / "study_trials.csv")
    _atomic_save_joblib(study, OPTUNA_DIR / "study.pkl")
    _log(
        "optuna",
        "PASS",
        trials=len(study.trials),
        completed=sum(
            trial.state == optuna.trial.TrialState.COMPLETE
            for trial in study.trials
        ),
    )
    return study, trials


def _best_trial_by_objective(study: optuna.Study) -> dict[str, optuna.trial.FrozenTrial]:
    best = {}
    for objective in OBJECTIVES:
        candidates = [
            trial
            for trial in study.trials
            if trial.state == optuna.trial.TrialState.COMPLETE
            and trial.user_attrs.get("objective_name") == objective
        ]
        if not candidates:
            raise ValueError(f"No completed Optuna trial for objective {objective}")
        best[objective] = min(
            candidates,
            key=lambda trial: (
                trial.user_attrs["search_mae"],
                trial.user_attrs["search_rmse"],
                trial.number,
            ),
        )
    return best


def _full_cv_for_config(
    trial: optuna.trial.FrozenTrial,
    data: LoadedData,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[dict[str, Any], pd.DataFrame, np.ndarray]:
    parameters = dict(trial.params)
    parameters["objective"] = trial.user_attrs["objective_name"]
    parameters["bagging_freq"] = (
        1 if parameters["bagging_fraction"] < 1.0 else 0
    )
    parameters.setdefault("huber_alpha", 1.0)
    parameters.setdefault("fair_c", 1.0)
    if parameters["objective"] == "huber":
        parameters["huber_alpha"] = trial.params.get("huber_alpha", 1.0)
    if parameters["objective"] == "fair":
        parameters["fair_c"] = trial.params.get("fair_c", 1.0)
    fold_records = []
    oof_prediction = np.full(len(data.train), np.nan, dtype="float64")
    for fold_index, (train_index, valid_index) in enumerate(folds):
        fold_train = data.train.iloc[train_index].reset_index(drop=True)
        fold_valid = data.train.iloc[valid_index].reset_index(drop=True)
        model, prediction, best_iteration, elapsed = _train_lightgbm(
            parameters, fold_train, fold_valid, list(PREDICTORS)
        )
        oof_prediction[valid_index] = prediction
        metrics = regression_metrics(_target(fold_valid), prediction)
        fold_records.append(
            {
                "objective": parameters["objective"],
                "fold": fold_index,
                "train_customers": fold_train["client_id"].nunique(),
                "validation_customers": fold_valid["client_id"].nunique(),
                "train_rows": len(fold_train),
                "validation_rows": len(fold_valid),
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "best_iteration": best_iteration,
                "runtime_seconds": elapsed,
            }
        )
    if np.isnan(oof_prediction).any():
        raise AssertionError("OOF prediction contains missing rows")
    return parameters, pd.DataFrame(fold_records), oof_prediction


def _predict_frame(model: lgb.Booster, frame: pd.DataFrame, predictors: list[str]) -> np.ndarray:
    return model.predict(
        _feature_matrix(frame, predictors),
        num_iteration=model.best_iteration,
    )


def _collect_validation_candidates(
    data: LoadedData,
    best_trials: dict[str, optuna.trial.FrozenTrial],
    full_cv_records: pd.DataFrame,
) -> tuple[dict[str, dict[str, Any]], pd.DataFrame, np.ndarray, dict[str, Any]]:
    candidates: dict[str, dict[str, Any]] = {}
    baseline_pred = baseline_predictions(data.validation)
    for name, prediction in baseline_pred.items():
        candidates[f"baseline_{name}"] = {
            "family": "baseline",
            "features": list(PREDICTORS),
            "prediction": prediction,
            "simplicity": 1,
            "runtime": 0.0,
        }

    reference_parameters = {
        "objective": "regression",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": 7,
        "min_child_samples": 30,
        "min_child_weight": 1e-3,
        "min_split_gain": 0.0,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.9,
        "bagging_freq": 1,
        "lambda_l1": 0.0,
        "lambda_l2": 0.0,
        "max_bin": 255,
        "num_boost_rounds": 800,
    }
    reference_model, reference_prediction, reference_iter, reference_time = (
        _train_lightgbm(
            reference_parameters,
            data.train,
            data.validation,
            list(PREDICTORS),
        )
    )
    reference_model.save_model(str(MODEL_DIR / "lgbm_untuned_reference.txt"))
    candidates["lgb_untuned_reference"] = {
        "family": "lightgbm",
        "features": list(PREDICTORS),
        "prediction": reference_prediction,
        "model": reference_model,
        "parameters": reference_parameters,
        "best_iteration": reference_iter,
        "simplicity": 5,
        "runtime": reference_time,
    }

    feature_variants = {
        "full18": list(PREDICTORS),
        "no_calendar": [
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
        "lags_and_rolling": list(PREDICTORS[:8]),
        "lags_only": list(PREDICTORS[:4]),
        "no_credit_debit": [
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
    }
    overall_best_trial = min(
        full_cv_records.groupby("objective")["mae"].mean().items(),
        key=lambda item: (item[1], item[0]),
    )[0]
    selected_trial = best_trials[overall_best_trial]
    tuned_parameters, _, tuned_oof = _full_cv_for_config(
        selected_trial, data, _group_folds(data.train)
    )
    model_records: dict[str, dict[str, Any]] = {}
    for variant_name, predictors in feature_variants.items():
        model, prediction, best_iteration, elapsed = _train_lightgbm(
            tuned_parameters, data.train, data.validation, predictors
        )
        model.save_model(str(MODEL_DIR / f"lgbm_{variant_name}.txt"))
        model_records[variant_name] = {
            "model": model,
            "prediction": prediction,
            "predictors": predictors,
            "best_iteration": best_iteration,
            "runtime": elapsed,
            "parameters": tuned_parameters,
        }
        candidates[f"lgb_{variant_name}_tuned"] = {
            "family": "lightgbm",
            "features": predictors,
            "prediction": prediction,
            "model": model,
            "parameters": tuned_parameters,
            "best_iteration": best_iteration,
            "simplicity": len(predictors),
            "runtime": elapsed,
        }

    # Objective comparison candidates selected from full grouped CV.
    objective_models = {}
    for objective, trial in best_trials.items():
        parameters, _, oof = _full_cv_for_config(trial, data, _group_folds(data.train))
        model, prediction, best_iteration, elapsed = _train_lightgbm(
            parameters, data.train, data.validation, list(PREDICTORS)
        )
        model.save_model(str(MODEL_DIR / f"lgbm_objective_{objective}.txt"))
        objective_models[objective] = {
            "model": model,
            "prediction": prediction,
            "parameters": parameters,
            "best_iteration": best_iteration,
            "runtime": elapsed,
            "oof": oof,
        }
        candidates[f"lgb_objective_{objective}"] = {
            "family": "lightgbm",
            "features": list(PREDICTORS),
            "prediction": prediction,
            "model": model,
            "parameters": parameters,
            "best_iteration": best_iteration,
            "simplicity": 18,
            "runtime": elapsed,
        }

    ridge = make_pipeline(
        StandardScaler(),
        Ridge(alpha=10.0, random_state=SEED),
    )
    ridge_started = time.perf_counter()
    ridge.fit(_feature_matrix(data.train, list(PREDICTORS)), _target(data.train))
    ridge_prediction = ridge.predict(
        _feature_matrix(data.validation, list(PREDICTORS))
    )
    ridge_runtime = time.perf_counter() - ridge_started
    _atomic_save_joblib(dict(ridge.named_steps), MODEL_DIR / "ridge_parts.joblib")
    _atomic_save_joblib(ridge, MODEL_DIR / "ridge_pipeline.joblib")
    candidates["ridge_linear"] = {
        "family": "benchmark",
        "features": list(PREDICTORS),
        "prediction": ridge_prediction,
        "model": ridge,
        "simplicity": 4,
        "runtime": ridge_runtime,
    }

    calibration_models = _fit_calibration_candidates(
        tuned_oof, data.train, data.validation, model_records["full18"]["prediction"]
    )
    for name, item in calibration_models.items():
        candidates[name] = {
            "family": "calibrated_lightgbm",
            "features": list(PREDICTORS),
            "prediction": item["prediction"],
            "model": model_records["full18"]["model"],
            "calibration": item["calibration"],
            "parameters": model_records["full18"]["parameters"],
            "best_iteration": model_records["full18"]["best_iteration"],
            "base_candidate": "lgb_full18_tuned",
            "simplicity": 6,
            "runtime": model_records["full18"]["runtime"] + item["fit_seconds"],
        }

    raw_ml_names = [
        name
        for name, candidate in candidates.items()
        if candidate["family"] in ("lightgbm", "calibrated_lightgbm", "benchmark")
    ]
    base_name = min(
        raw_ml_names,
        key=lambda name: mae(
            _target(data.validation), candidates[name]["prediction"]
        ),
    )
    baseline_names = [
        name
        for name, candidate in candidates.items()
        if candidate["family"] == "baseline"
    ]
    baseline_name = min(
        baseline_names,
        key=lambda name: mae(
            _target(data.validation), candidates[name]["prediction"]
        ),
    )
    base_prediction = candidates[base_name]["prediction"]
    baseline_prediction = candidates[baseline_name]["prediction"]
    best_weight = 1.0
    best_prediction = base_prediction
    best_mae = mae(_target(data.validation), base_prediction)
    for weight in np.linspace(0.0, 1.0, 21):
        prediction = weight * base_prediction + (1.0 - weight) * baseline_prediction
        score = mae(_target(data.validation), prediction)
        if score < best_mae:
            best_mae = score
            best_weight = float(weight)
            best_prediction = prediction
    candidates["ensemble_lgb_baseline"] = {
        "family": "ensemble",
        "features": list(PREDICTORS),
        "prediction": best_prediction,
        "model": candidates[base_name].get("model"),
        "base_candidate": base_name,
        "baseline_candidate": baseline_name,
        "weight_lightgbm": best_weight,
        "weight_baseline": 1.0 - best_weight,
        "calibration": candidates[base_name].get("calibration"),
        "simplicity": 7,
        "runtime": candidates[base_name]["runtime"]
        + candidates[baseline_name]["runtime"],
    }
    comparison = _candidate_validation_table(candidates, data.validation)
    _atomic_save_csv(comparison, REPORT_DIR / "validation_candidate_comparison.csv")
    return candidates, comparison, tuned_oof, {
        "baseline_predictions": baseline_pred,
        "selected_trial_objective": overall_best_trial,
        "tuned_parameters": tuned_parameters,
        "model_records": model_records,
        "objective_models": objective_models,
        "ridge": ridge,
        "calibration_models": calibration_models,
    }


def _candidate_validation_table(
    candidates: dict[str, dict[str, Any]],
    validation: pd.DataFrame,
) -> pd.DataFrame:
    target = _target(validation)
    records = []
    for name, candidate in candidates.items():
        metrics = regression_metrics(target, candidate["prediction"])
        records.append(
            {
                "candidate": name,
                "family": candidate["family"],
                "feature_count": len(candidate["features"]),
                "validation_mae": metrics["mae"],
                "validation_rmse": metrics["rmse"],
                "validation_signed_error": metrics["mean_signed_error"],
                "simplicity": candidate["simplicity"],
                "runtime_seconds": candidate["runtime"],
            }
        )
    return pd.DataFrame(records).sort_values(
        ["validation_mae", "validation_rmse", "feature_count", "candidate"]
    )


def _fit_calibration_candidates(
    oof_prediction: np.ndarray,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    validation_prediction: np.ndarray,
) -> dict[str, dict[str, Any]]:
    target = _target(train)
    residual = target - oof_prediction
    additive = float(np.mean(residual))
    median_additive = float(np.median(residual))
    slope, intercept = np.polyfit(oof_prediction, target, deg=1)
    calibration = {
        "raw": {"kind": "raw"},
        "additive_mean": {"kind": "additive", "offset": additive},
        "additive_median": {"kind": "additive", "offset": median_additive},
        "linear": {
            "kind": "linear",
            "slope": float(slope),
            "intercept": float(intercept),
        },
    }
    output = {}
    for name, item in calibration.items():
        started = time.perf_counter()
        if item["kind"] == "raw":
            prediction = validation_prediction.copy()
        elif item["kind"] == "additive":
            prediction = validation_prediction + item["offset"]
        else:
            prediction = validation_prediction * item["slope"] + item["intercept"]
        output[f"lgb_calibrated_{name}"] = {
            "prediction": prediction,
            "calibration": item,
            "fit_seconds": time.perf_counter() - started,
        }
    return output


def _apply_calibration(prediction: np.ndarray, calibration: dict[str, Any] | None) -> np.ndarray:
    if not calibration or calibration["kind"] == "raw":
        return prediction.copy()
    if calibration["kind"] == "additive":
        return prediction + calibration["offset"]
    if calibration["kind"] == "linear":
        return prediction * calibration["slope"] + calibration["intercept"]
    raise ValueError("Unknown calibration")


def _optimize_alert_threshold(
    actual: np.ndarray, prediction: np.ndarray
) -> tuple[float, dict[str, Any]]:
    actual_negative = actual < 0
    candidates = np.quantile(prediction, np.linspace(0.02, 0.98, 97))
    candidates = np.unique(np.concatenate(([0.0], candidates)))
    best = None
    for threshold in candidates:
        metrics = classification_metrics(actual_negative, prediction < threshold)
        score = (
            metrics["f1"],
            metrics["precision"],
            -abs(float(threshold)),
        )
        if best is None or score > best[0]:
            best = (score, float(threshold), metrics)
    return best[1], best[2]


def _prediction_intervals(
    oof_prediction: np.ndarray,
    train: pd.DataFrame,
) -> tuple[float, float, dict[str, Any]]:
    residual = _target(train) - oof_prediction
    lower_offset = float(np.quantile(residual, 0.05))
    upper_offset = float(np.quantile(residual, 0.95))
    return lower_offset, upper_offset, {
        "method": "training out-of-fold residual quantiles",
        "nominal_coverage": 0.90,
        "lower_residual_offset": lower_offset,
        "upper_residual_offset": upper_offset,
    }


def _evaluate_intervals(
    prediction: np.ndarray,
    actual: np.ndarray,
    lower_offset: float,
    upper_offset: float,
) -> dict[str, float]:
    lower = prediction + lower_offset
    upper = prediction + upper_offset
    covered = (actual >= lower) & (actual <= upper)
    width = upper - lower
    return {
        "coverage": float(np.mean(covered)),
        "mean_width_eur": float(np.mean(width)),
        "median_width_eur": float(np.median(width)),
    }


def _freeze_selection(
    candidates: dict[str, dict[str, Any]],
    comparison: pd.DataFrame,
    data: LoadedData,
    tuned_oof: np.ndarray,
    context: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    sorted_rows = comparison.sort_values(
        ["validation_mae", "validation_rmse", "feature_count", "candidate"]
    ).to_dict("records")
    best_mae = sorted_rows[0]["validation_mae"]
    tie_tolerance = max(1e-9, abs(best_mae) * 0.001)
    nearby = [
        row for row in sorted_rows if row["validation_mae"] <= best_mae + tie_tolerance
    ]
    chosen_row = sorted(
        nearby,
        key=lambda row: (
            row["validation_rmse"],
            row["simplicity"],
            row["runtime_seconds"],
            row["candidate"],
        ),
    )[0]
    selected_name = chosen_row["candidate"]
    selected = candidates[selected_name]
    selected_prediction = selected["prediction"]
    threshold, threshold_metrics = _optimize_alert_threshold(
        _target(data.validation), selected_prediction
    )
    natural_threshold_metrics = classification_metrics(
        _target(data.validation) < 0, selected_prediction < 0
    )
    lower_offset, upper_offset, interval_config = _prediction_intervals(
        tuned_oof, data.train
    )
    interval_metrics = _evaluate_intervals(
        selected_prediction,
        _target(data.validation),
        lower_offset,
        upper_offset,
    )
    decision = {
        "schema_version": "1.0",
        "selection_metric": "validation MAE with 0.1% practical tie tolerance",
        "chosen_candidate": selected_name,
        "validation_metrics": regression_metrics(
            _target(data.validation), selected_prediction
        ),
        "selected_configuration": {
            "family": selected["family"],
            "features": selected["features"],
            "parameters": selected.get("parameters"),
            "best_iteration": selected.get("best_iteration"),
            "calibration": selected.get("calibration"),
            "base_candidate": selected.get("base_candidate"),
            "baseline_candidate": selected.get("baseline_candidate"),
            "weight_lightgbm": selected.get("weight_lightgbm"),
            "weight_baseline": selected.get("weight_baseline"),
        },
        "alert_configuration": {
            "optimized_threshold_eur": threshold,
            "optimized_validation_metrics": threshold_metrics,
            "natural_zero_threshold_validation_metrics": natural_threshold_metrics,
        },
        "prediction_interval_configuration": interval_config,
        "prediction_interval_validation_metrics": interval_metrics,
        "test_evaluated_before_selection": False,
        "primary_ml_reference": "lgb_full18_tuned",
        "trial_objective": context["selected_trial_objective"],
    }
    write_json(SELECTION_PATH, decision)
    unlock = {
        "schema_version": "1.0",
        "frozen": True,
        "selection_file": SELECTION_PATH.name,
        "selection_file_sha256": sha256_file(SELECTION_PATH),
        "selected_candidate": selected_name,
        "test_allowed": True,
    }
    write_json(TEST_UNLOCK_PATH, unlock)
    _log("model_selection", "FROZEN", selected_candidate=selected_name)
    return selected_name, decision


def _prediction_frame(
    data: pd.DataFrame,
    name: str,
    prediction: np.ndarray,
    selected_threshold: float,
    lower_offset: float,
    upper_offset: float,
) -> pd.DataFrame:
    frame = data.loc[
        :,
        [
            "client_id",
            "split",
            "origin_week_index",
            "origin_week_start",
            "origin_week_end",
            "target_week_index",
            "target_week_start",
            "target_week_end",
            TARGET,
        ],
    ].copy()
    frame["model"] = name
    frame["prediction"] = prediction
    frame["absolute_error"] = np.abs(frame[TARGET] - frame["prediction"])
    frame["signed_error"] = frame[TARGET] - frame["prediction"]
    frame["predicted_negative_alert"] = prediction < selected_threshold
    frame["interval_lower"] = prediction + lower_offset
    frame["interval_upper"] = prediction + upper_offset
    frame["interval_covered"] = (
        (frame[TARGET] >= frame["interval_lower"])
        & (frame[TARGET] <= frame["interval_upper"])
    )
    return frame


def _test_predictions(
    candidates: dict[str, dict[str, Any]],
    selected_name: str,
    strongest_baseline_name: str,
    decision: dict[str, Any],
    data: LoadedData,
    context: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    test = data.test
    target = _target(test)
    selected = candidates[selected_name]
    selected_prediction = selected["prediction"]
    threshold = decision["alert_configuration"]["optimized_threshold_eur"]
    interval = decision["prediction_interval_configuration"]
    frames = []
    metric_records = []
    comparison_names = [
        "baseline_zero",
        "baseline_persistence",
        "baseline_rolling_2",
        "baseline_rolling_4",
        "baseline_rolling_8",
        "lgb_untuned_reference",
        selected_name,
    ]
    ensemble_name = "ensemble_lgb_baseline"
    if ensemble_name not in comparison_names:
        comparison_names.append(ensemble_name)
    if "ridge_linear" not in comparison_names:
        comparison_names.append("ridge_linear")
    for name in dict.fromkeys(comparison_names):
        candidate = candidates[name]
        prediction = candidate["prediction"]
        frame = _prediction_frame(
            test,
            name,
            prediction,
            threshold,
            interval["lower_residual_offset"],
            interval["upper_residual_offset"],
        )
        frames.append(frame)
        metrics = regression_metrics(target, prediction)
        metrics.update(
            {
                "candidate": name,
                "family": candidate["family"],
                "rows": len(test),
                "customers": test["client_id"].nunique(),
                "mae_improvement_vs_strongest_validation_baseline_pct": percentage_change(
                    mae(target, candidates[strongest_baseline_name]["prediction"]),
                    metrics["mae"],
                ),
                "baseline_reference": strongest_baseline_name,
                "interval_coverage": float(np.mean(frame["interval_covered"])),
            }
        )
        metric_records.append(metrics)
    predictions = pd.concat(frames, ignore_index=True)
    _atomic_save_parquet(predictions, PREDICTION_DIR / "test_predictions.parquet")
    metrics_frame = pd.DataFrame(metric_records).sort_values(
        ["mae", "rmse", "candidate"]
    )
    _atomic_save_csv(metrics_frame, REPORT_DIR / "test_metrics.csv")

    selected_frame = predictions.loc[predictions["model"] == selected_name].copy()
    selected_frame = selected_frame.merge(
        data.strata, on="client_id", how="left", validate="many_to_one"
    ).merge(
        data.profiles, on="client_id", how="left", validate="many_to_one"
    )
    selected_frame["activity_band"] = pd.cut(
        selected_frame["active_week_count"],
        bins=[-1, 97, 103, 104],
        labels=["partial", "near_full", "full"],
    ).astype(str)
    selected_frame["target_sign"] = np.select(
        [selected_frame[TARGET] < 0, selected_frame[TARGET] > 0],
        ["negative", "positive"],
        default="zero",
    )
    _atomic_save_parquet(
        selected_frame, PREDICTION_DIR / "selected_test_predictions.parquet"
    )
    customer = customer_metrics(
        selected_frame["client_id"].tolist(),
        selected_frame[TARGET].tolist(),
        selected_frame["prediction"].tolist(),
    )
    customer_frame = pd.DataFrame(
        [
            {"client_id": customer_id, **metrics}
            for customer_id, metrics in customer.items()
        ]
    ).sort_values("mae")
    _atomic_save_csv(
        customer_frame, ARTIFACT_DIR / "test_customer_metrics.csv"
    )
    _atomic_save_csv(
        _subgroup_metrics(selected_frame),
        REPORT_DIR / "test_subgroup_metrics.csv",
    )
    return predictions, metrics_frame, selected_frame


def _candidate_test_prediction(
    name: str,
    candidates: dict[str, dict[str, Any]],
    test_frame: pd.DataFrame,
) -> np.ndarray:
    candidate = candidates[name]
    family = candidate["family"]
    if family == "baseline":
        baseline_name = name.removeprefix("baseline_")
        return baseline_predictions(test_frame)[baseline_name]
    if family in ("lightgbm", "calibrated_lightgbm"):
        prediction = _predict_frame(
            candidate["model"], test_frame, candidate["features"]
        )
        return _apply_calibration(prediction, candidate.get("calibration"))
    if family == "benchmark":
        return candidate["model"].predict(
            _feature_matrix(test_frame, candidate["features"])
        )
    if family == "ensemble":
        base = _candidate_test_prediction(
            candidate["base_candidate"], candidates, test_frame
        )
        baseline_name = candidate["baseline_candidate"].removeprefix("baseline_")
        baseline = baseline_predictions(test_frame)[baseline_name]
        return (
            candidate["weight_lightgbm"] * base
            + candidate["weight_baseline"] * baseline
        )
    raise ValueError(f"Unsupported candidate family: {family}")


def _subgroup_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in (
        "stratum",
        "monetary_tier",
        "frequency_tier",
        "activity_band",
        "target_sign",
    ):
        for value, group in frame.groupby(column, dropna=False):
            metrics = regression_metrics(group[TARGET], group["prediction"])
            rows.append(
                {
                    "dimension": column,
                    "value": str(value),
                    "rows": len(group),
                    "customers": group["client_id"].nunique(),
                    **metrics,
                }
            )
    for year, group in frame.groupby(
        pd.to_datetime(frame["target_week_start"]).dt.year
    ):
        metrics = regression_metrics(group[TARGET], group["prediction"])
        rows.append(
            {
                "dimension": "target_year",
                "value": str(year),
                "rows": len(group),
                "customers": group["client_id"].nunique(),
                **metrics,
            }
        )
    return pd.DataFrame(rows).sort_values(["dimension", "value"])


def _bootstrap_uncertainty(
    selected: pd.DataFrame,
    predictions: pd.DataFrame,
    repetitions: int = 300,
    seed: int = SEED,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    customers = selected["client_id"].drop_duplicates().to_numpy()
    customer_mae = selected.groupby("client_id")["absolute_error"].mean()
    estimates = []
    for _ in range(repetitions):
        sampled = rng.choice(customers, size=len(customers), replace=True)
        values = customer_mae.reindex(sampled).to_numpy()
        estimates.append(float(np.mean(values)))
    selected_name = selected["model"].iloc[0]
    rolling = predictions.loc[
        predictions["model"] == "baseline_rolling_8"
    ].set_index(["client_id", "origin_week_index"])["absolute_error"]
    selected_errors = selected.set_index(["client_id", "origin_week_index"])[
        "absolute_error"
    ].reindex(rolling.index)
    paired_difference = selected_errors.to_numpy() - rolling.to_numpy()
    paired_estimates = []
    customer_difference = pd.Series(
        paired_difference,
        index=rolling.index,
    ).groupby(level=0).mean()
    for _ in range(repetitions):
        sampled = rng.choice(customers, size=len(customers), replace=True)
        paired_estimates.append(
            float(np.mean(customer_difference.reindex(sampled).to_numpy()))
        )
    return {
        "method": "customer-cluster bootstrap",
        "seed": seed,
        "repetitions": repetitions,
        "selected_candidate": selected_name,
        "selected_mae_ci95": [
            float(np.quantile(estimates, 0.025)),
            float(np.quantile(estimates, 0.975)),
        ],
        "paired_mae_difference_vs_rolling8_ci95": [
            float(np.quantile(paired_estimates, 0.025)),
            float(np.quantile(paired_estimates, 0.975)),
        ],
    }


def _plots(
    validation: pd.DataFrame,
    candidates: dict[str, dict[str, Any]],
    test_metrics: pd.DataFrame,
    selected_frame: pd.DataFrame,
    customer_frame: pd.DataFrame,
    subgroup: pd.DataFrame,
    featured_model: lgb.Booster,
    test_frame: pd.DataFrame,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    subset = validation.sort_values("validation_mae")
    ax.barh(subset["candidate"], subset["validation_mae"])
    ax.set_xlabel("Validation MAE (EUR)")
    ax.invert_yaxis()
    _save_figure(fig, "validation_model_comparison")

    fig, ax = plt.subplots(figsize=(9, 5))
    ordered = test_metrics.sort_values("mae")
    ax.barh(ordered["candidate"], ordered["mae"])
    ax.set_xlabel("Test MAE (EUR)")
    ax.invert_yaxis()
    _save_figure(fig, "test_model_comparison")

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.hexbin(
        selected_frame[TARGET],
        selected_frame["prediction"],
        gridsize=45,
        mincnt=1,
    )
    limit = np.quantile(
        np.abs(
            np.concatenate(
                [selected_frame[TARGET].to_numpy(), selected_frame["prediction"].to_numpy()]
            )
        ),
        0.995,
    )
    ax.plot([-limit, limit], [-limit, limit], color="red", linewidth=1)
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_xlabel("Actual target (EUR)")
    ax.set_ylabel("Prediction (EUR)")
    _save_figure(fig, "actual_vs_predicted")

    fig, ax = plt.subplots(figsize=(8, 5))
    residual = selected_frame["signed_error"]
    clip = np.quantile(np.abs(residual), 0.99)
    ax.hist(residual.clip(-clip, clip), bins=60)
    ax.set_xlabel("Signed error: actual - prediction (EUR)")
    ax.set_ylabel("Rows")
    _save_figure(fig, "residual_distribution")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(customer_frame["mae"], bins=50)
    ax.set_xlabel("Per-customer MAE (EUR)")
    ax.set_ylabel("Customers")
    _save_figure(fig, "customer_mae_distribution")

    stratum = subgroup.loc[subgroup["dimension"] == "stratum"].sort_values("mae")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(stratum["value"], stratum["mae"])
    ax.set_xlabel("MAE (EUR)")
    ax.invert_yaxis()
    _save_figure(fig, "error_by_sampling_stratum")

    gain_importance = featured_model.feature_importance(importance_type="gain")
    split_importance = featured_model.feature_importance(importance_type="split")
    importance = pd.DataFrame(
        {
            "feature": PREDICTORS,
            "gain": gain_importance,
            "split": split_importance,
        }
    ).sort_values("gain", ascending=False)
    _atomic_save_csv(importance, EXPLAIN_DIR / "feature_importance.csv")
    fig, ax = plt.subplots(figsize=(10, 7))
    top = importance.sort_values("gain").tail(18)
    ax.barh(top["feature"], top["gain"])
    ax.set_xlabel("Gain")
    _save_figure(fig, "feature_importance_gain")

    _representative_examples(selected_frame, test_frame)


def _representative_examples(selected: pd.DataFrame, test: pd.DataFrame) -> None:
    customer_stats = (
        selected.groupby("client_id")
        .agg(mae=("absolute_error", "mean"), target_mean=(TARGET, "mean"))
        .reset_index()
    )
    typical_index = int(
        np.argmin(np.abs(customer_stats["mae"] - customer_stats["mae"].median()))
    )
    good = customer_stats.nsmallest(1, "mae").iloc[0]
    poor = customer_stats.nlargest(1, "mae").iloc[0]
    typical = customer_stats.iloc[typical_index]
    chosen = [("Typical", typical), ("Strong", good), ("High-error", poor)]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (label, row) in zip(axes, chosen):
        customer_id = str(row["client_id"])
        history = test.loc[
            (test["client_id"].astype(str) == customer_id)
            & (test["target_week_index"] <= selected["target_week_index"].max())
        ].sort_values("origin_week_index")
        prediction_rows = selected.loc[
            selected["client_id"].astype(str) == customer_id
        ].sort_values("origin_week_index").tail(16)
        ax.plot(
            prediction_rows["origin_week_index"],
            prediction_rows[TARGET],
            label="Actual target",
            color="#1f77b4",
        )
        ax.plot(
            prediction_rows["origin_week_index"],
            prediction_rows["prediction"],
            label="Prediction",
            color="#d62728",
        )
        ax.set_title(f"{label} forecast example")
        ax.set_xlabel("Origin week index")
        ax.set_ylabel("Net cash flow (EUR)")
        ax.legend(fontsize=8)
    _save_figure(fig, "representative_customer_forecasts")


def _shap_analysis(
    model: lgb.Booster,
    frame: pd.DataFrame,
    sample_size: int = 500,
) -> dict[str, Any]:
    import shap

    if len(frame) > sample_size:
        sample = frame.sample(n=sample_size, random_state=SEED).reset_index(drop=True)
    else:
        sample = frame.reset_index(drop=True)
    x_sample = _feature_matrix(sample, list(PREDICTORS))
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(x_sample)
    prediction = model.predict(x_sample, num_iteration=model.best_iteration)
    expected = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    additivity = np.abs(prediction - (expected + values.sum(axis=1)))
    tolerance = 1e-6
    fig = plt.figure(figsize=(10, 7))
    shap.summary_plot(values, x_sample, feature_names=list(PREDICTORS), show=False)
    _save_figure(fig, "shap_summary")
    output = pd.DataFrame(values, columns=PREDICTORS)
    output.insert(0, "sample_row", np.arange(len(output)))
    _atomic_save_csv(output, EXPLAIN_DIR / "shap_values_sample.csv")
    return {
        "sample_rows": len(sample),
        "expected_value": expected,
        "max_additivity_error": float(np.max(additivity)),
        "tolerance": tolerance,
        "additivity_passed": bool(np.max(additivity) <= tolerance),
    }


def _write_reports(
    contract: dict[str, Any],
    study: optuna.Study,
    best_trials: dict[str, optuna.trial.FrozenTrial],
    full_cv_records: pd.DataFrame,
    validation_comparison: pd.DataFrame,
    selection: dict[str, Any],
    test_metrics: pd.DataFrame,
    subgroup: pd.DataFrame,
    bootstrap: dict[str, Any],
    shap_result: dict[str, Any],
    environment: dict[str, Any],
) -> None:
    trials = study.trials_dataframe(attrs=("number", "state", "value", "params", "user_attrs", "duration"))
    _atomic_save_csv(trials, REPORT_DIR / "experiment_comparison.csv")
    full_cv_records.to_csv(REPORT_DIR / "grouped_cv_results.csv", index=False)
    validation_comparison.to_csv(REPORT_DIR / "validation_model_comparison.csv", index=False)
    objective_summary = (
        full_cv_records.groupby("objective")
        .agg(
            mean_mae=("mae", "mean"),
            std_mae=("mae", "std"),
            mean_rmse=("rmse", "mean"),
            mean_best_iteration=("best_iteration", "mean"),
            mean_runtime_seconds=("runtime_seconds", "mean"),
        )
        .reset_index()
    )
    objective_summary.to_csv(REPORT_DIR / "objective_comparison.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 5))
    values = [
        trial.value
        for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE
    ]
    ax.plot(range(1, len(values) + 1), values, marker=".", linewidth=1)
    ax.plot(
        range(1, len(values) + 1),
        np.minimum.accumulate(values),
        linewidth=2,
        color="red",
    )
    ax.set_xlabel("Completed trial")
    ax.set_ylabel("Search MAE (EUR)")
    _save_figure(fig, "optuna_history")

    best = selection["chosen_candidate"]
    best_metrics = selection["validation_metrics"]
    test_best = test_metrics.loc[test_metrics["candidate"] == best]
    if test_best.empty:
        test_best = test_metrics.iloc[[0]]
    text = f"""# CashFlowAI Model Optimization Summary

## Result

- Selected validation candidate: **{best}**
- Validation MAE: **{best_metrics['mae']:.6f} EUR**
- Validation RMSE: **{best_metrics['rmse']:.6f} EUR**
- Test MAE: **{float(test_best.iloc[0]['mae']):.6f} EUR**
- Test RMSE: **{float(test_best.iloc[0]['rmse']):.6f} EUR**
- Optimized negative-cash-flow alert threshold: **{selection['alert_configuration']['optimized_threshold_eur']:.6f} EUR**
- 90% residual interval coverage on validation: **{selection['prediction_interval_validation_metrics']['coverage']:.4f}**

## Experiment scope

- Optuna trials: {len(study.trials)}
- Completed trials: {sum(trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials)}
- Objectives: {', '.join(OBJECTIVES)}
- Grouped CV folds: 5 for final objective candidates
- Test set used only after selection freeze: Yes

## Important limitations

- The data are synthetic.
- Evaluation is customer-disjoint, not future-year.
- Sampling and eligibility are retrospective.
- Residual intervals target 90% coverage but do not carry an independent-observation guarantee.
- Negative net cash flow is not an account-balance or overdraft measure.
"""
    (REPORT_DIR / "optimization_summary.md").write_text(text, encoding="utf-8", newline="\n")
    write_json(
        REPORT_DIR / "optimization_summary.json",
        {
            "contract": contract,
            "environment": environment,
            "best_trials": {
                objective: {
                    "number": trial.number,
                    "params": trial.params,
                    "search_mae": trial.user_attrs["search_mae"],
                }
                for objective, trial in best_trials.items()
            },
            "selection": selection,
            "test_metrics": test_metrics.to_dict("records"),
            "subgroup_metrics": subgroup.to_dict("records"),
            "bootstrap": bootstrap,
            "shap": shap_result,
        },
    )
    model_card = f"""# CashFlowAI LightGBM Model Card

## Intended use

Research demonstration of one-week-ahead personal transaction cash-flow
forecasting on synthetic banking data.

## Model

- Selected deployment candidate: `{best}`
- Primary ML reference: 18-feature tuned global LightGBM
- Training split: 3,500 customers / 328,369 rows
- Validation split: 750 customers / 70,609 rows
- Test split: 750 customers / 70,877 rows
- Target: next-week net bank-transaction cash flow in EUR

## Metrics

- Validation MAE: {best_metrics['mae']:.6f} EUR
- Validation RMSE: {best_metrics['rmse']:.6f} EUR
- Test MAE: {float(test_best.iloc[0]['mae']):.6f} EUR
- Test RMSE: {float(test_best.iloc[0]['rmse']):.6f} EUR

## Limitations

Synthetic data; customer-disjoint rather than future-year evaluation;
retrospective sampling; no account balances; no credit, lending or advisory use.
"""
    (REPORT_DIR / "model_card.md").write_text(model_card, encoding="utf-8", newline="\n")
    write_json(
        REPORT_DIR / "model_card.json",
        {
            "selected_candidate": best,
            "validation": best_metrics,
            "test": test_metrics.to_dict("records"),
            "limitations": [
                "Synthetic data",
                "Customer-disjoint not future-year evaluation",
                "Retrospective sampling",
                "No account balance",
                "Not for credit or financial advice",
            ],
        },
    )
    (REPORT_DIR / "feature_ablation.md").write_text(
        "# Feature Ablation Results\n\n"
        + _markdown_table(
            validation_comparison.loc[
                validation_comparison["candidate"].str.startswith("lgb_"),
                [
                    "candidate",
                    "feature_count",
                    "validation_mae",
                    "validation_rmse",
                ],
            ]
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (REPORT_DIR / "model_selection_decision.md").write_text(
        "# Model Selection Decision\n\n"
        f"The selected validation candidate is **{best}**.\n\n"
        f"Validation MAE is **{best_metrics['mae']:.6f} EUR** and "
        f"validation RMSE is **{best_metrics['rmse']:.6f} EUR**.\n\n"
        "The test set was evaluated only after this decision file was frozen.\n",
        encoding="utf-8",
        newline="\n",
    )
    (REPORT_DIR / "calibration_and_uncertainty.md").write_text(
        "# Calibration and Uncertainty\n\n"
        f"- Optimized alert threshold: {selection['alert_configuration']['optimized_threshold_eur']:.6f} EUR\n"
        f"- Optimized alert validation F1: {selection['alert_configuration']['optimized_validation_metrics']['f1']:.6f}\n"
        f"- Natural zero-threshold validation F1: {selection['alert_configuration']['natural_zero_threshold_validation_metrics']['f1']:.6f}\n"
        f"- 90% validation interval coverage: {selection['prediction_interval_validation_metrics']['coverage']:.6f}\n"
        f"- Mean interval width: {selection['prediction_interval_validation_metrics']['mean_width_eur']:.6f} EUR\n",
        encoding="utf-8",
        newline="\n",
    )
    optimization_method = """# Optimization Methodology

The frozen 18-feature LightGBM model is the primary ML reference. A persistent
Optuna study uses seed 202401 and a MedianPruner. Sixty-four broad trials are
split evenly across squared-error, absolute-error, Huber and Fair objectives.
Each broad trial uses two customer-grouped folds from the training split. The
best configuration for each objective is re-evaluated with the full five-fold
customer-grouped protocol.

Official validation customers select the final candidate using MAE, then RMSE.
A 0.1% practical tie tolerance favors simpler and faster candidates. Test rows
remain unavailable until the model-selection decision and test-unlock files are
written.

Calibration uses training-only out-of-fold residuals. Prediction intervals use
5% and 95% training OOF residual offsets. Negative-cash-flow alert thresholds
are optimized on validation F1 and remain separate from regression metrics.
"""
    (REPORT_DIR / "optimization_methodology.md").write_text(
        optimization_method, encoding="utf-8", newline="\n"
    )
    write_json(REPORT_DIR / "optimization_methodology.json", contract)


def _environment_metadata() -> dict[str, Any]:
    import lightgbm
    import matplotlib
    import numpy
    import optuna
    import pandas
    import shap
    import sklearn

    return {
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_threads": THREADS,
        "packages": {
            "lightgbm": lightgbm.__version__,
            "optuna": optuna.__version__,
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
            "matplotlib": matplotlib.__version__,
            "shap": shap.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }


def finalize_from_artifacts() -> dict[str, Any]:
    """Complete report/manifest publication from already computed artifacts."""

    required = [
        OPTUNA_DB,
        SELECTION_PATH,
        TEST_UNLOCK_PATH,
        PREDICTION_DIR / "test_predictions.parquet",
        PREDICTION_DIR / "selected_test_predictions.parquet",
        REPORT_DIR / "test_metrics.csv",
        REPORT_DIR / "test_subgroup_metrics.csv",
        REPORT_DIR / "grouped_cv_results.csv",
        REPORT_DIR / "validation_candidate_comparison.csv",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing completed artifacts: {missing}")
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    selection = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
    test_metrics = pd.read_csv(REPORT_DIR / "test_metrics.csv")
    subgroup = pd.read_csv(REPORT_DIR / "test_subgroup_metrics.csv")
    full_cv_records = pd.read_csv(REPORT_DIR / "grouped_cv_results.csv")
    comparison = pd.read_csv(REPORT_DIR / "validation_candidate_comparison.csv")
    bootstrap = json.loads(
        (ARTIFACT_DIR / "bootstrap_uncertainty.json").read_text(encoding="utf-8")
    )
    shap_result = json.loads(
        (EXPLAIN_DIR / "shap_validation.json").read_text(encoding="utf-8")
    )
    environment = json.loads(
        (MANIFEST_DIR / "environment.json").read_text(encoding="utf-8")
    )
    study = optuna.load_study(
        study_name="cashflowai_v2_grouped_cv",
        storage=_optuna_storage_url(),
    )
    best_trials = _best_trial_by_objective(study)
    _write_reports(
        contract,
        study,
        best_trials,
        full_cv_records,
        comparison,
        selection,
        test_metrics,
        subgroup,
        bootstrap,
        shap_result,
        environment,
    )
    comparison = pd.read_csv(REPORT_DIR / "validation_candidate_comparison.csv")
    baseline_rows = comparison.loc[
        comparison["candidate"].str.startswith("baseline_")
    ].sort_values(["validation_mae", "candidate"])
    strongest_baseline_name = str(baseline_rows.iloc[0]["candidate"])
    selected_model_path = MODEL_DIR / "lgbm_full18.txt"
    write_json(
        MANIFEST_DIR / "selected_model_configuration.json",
        {
            **selection["selected_configuration"],
            "predictor_order": list(PREDICTORS),
            "target": TARGET,
            "training_split": "train only",
            "early_stopping_split": "validation",
            "test_split_used_for_selection": False,
            "model_path": "artifacts/modeling/models/lgbm_full18.txt",
        },
    )
    input_hashes = verify_frozen_inputs()
    evaluation_manifest = {
        "schema_version": "1.0",
        "selected_candidate": selection["chosen_candidate"],
        "selected_validation": selection["validation_metrics"],
        "test_metrics": test_metrics.to_dict("records"),
        "input_fingerprints": input_hashes,
        "population": {
            "eligible_customers": 189_608,
            "sample_customers": 5_000,
            "training_customers": 3_500,
            "validation_customers": 750,
            "test_customers": 750,
            "feature_rows": 469_855,
            "approved_predictors": len(PREDICTORS),
        },
        "strongest_validation_baseline": strongest_baseline_name,
        "selection_file_sha256": sha256_file(SELECTION_PATH),
        "test_unlock_sha256": sha256_file(TEST_UNLOCK_PATH),
        "prediction_file": "artifacts/modeling/predictions/test_predictions.parquet",
        "selected_prediction_file": "artifacts/modeling/predictions/selected_test_predictions.parquet",
        "bootstrap": bootstrap,
        "shap": shap_result,
    }
    write_json(MANIFEST_DIR / "evaluation_manifest.json", evaluation_manifest)
    write_json(
        DEPLOYMENT_MANIFEST_PATH,
        {
            "schema_version": "1.0",
            "dataset_fingerprint": input_hashes[FEATURES_PATH.name],
            "population": {
                "eligible_customers": 189_608,
                "sample_customers": 5_000,
                "training_customers": 3_500,
                "validation_customers": 750,
                "test_customers": 750,
                "feature_rows": 469_855,
                "approved_predictors": len(PREDICTORS),
            },
            "strongest_validation_baseline": strongest_baseline_name,
            "model_fingerprint": sha256_file(selected_model_path),
            "experiment_id": "cashflowai_v2_optuna_64",
            "selection_decision": selection,
            "predictor_contract": {
                "predictors": list(PREDICTORS),
                "feature_count": len(PREDICTORS),
            },
            "validation_metrics": comparison.to_dict("records"),
            "test_metrics": test_metrics.to_dict("records"),
            "prediction_paths": {
                "all_test_predictions": "artifacts/modeling/predictions/test_predictions.parquet",
                "selected_test_predictions": "artifacts/modeling/predictions/selected_test_predictions.parquet",
            },
            "feature_importance_path": "artifacts/modeling/explainability/feature_importance.csv",
            "shap_path": "artifacts/modeling/explainability/shap_values_sample.csv",
            "calibration": selection["selected_configuration"].get("calibration"),
            "alert": selection["alert_configuration"],
            "prediction_interval": selection["prediction_interval_configuration"],
            "bootstrap": bootstrap,
        },
    )
    _log("complete", "PASS", selected_candidate=selection["chosen_candidate"])
    return evaluation_manifest


def run_pipeline(skip_optuna: bool = False) -> dict[str, Any]:
    _ensure_directories()
    run_started = time.perf_counter()
    _log("start", "RUNNING")
    contract = experiment_contract()
    write_json(CONTRACT_PATH, contract)
    write_json(OPTIMIZATION_CONTRACT_PATH, contract)
    data = load_modeling_data(include_test=False)
    _log("data_contract", "PASS", input_hashes=data.input_hashes)
    folds = _group_folds(data.train)
    fold_manifest = []
    for index, (train_index, valid_index) in enumerate(folds):
        fold_manifest.append(
            {
                "fold": index,
                "train_customers": int(data.train.iloc[train_index]["client_id"].nunique()),
                "validation_customers": int(data.train.iloc[valid_index]["client_id"].nunique()),
                "train_rows": len(train_index),
                "validation_rows": len(valid_index),
            }
        )
    write_json(MANIFEST_DIR / "grouped_cv_folds.json", fold_manifest)
    if skip_optuna and OPTUNA_DB.exists():
        study = optuna.load_study(
            study_name="cashflowai_v2_grouped_cv",
            storage=_optuna_storage_url(),
        )
        trials = study.trials_dataframe()
    else:
        study, trials = run_optuna(data, folds)
    best_trials = _best_trial_by_objective(study)
    full_cv_frames = []
    oof_by_objective = {}
    for objective, trial in best_trials.items():
        _, frame, oof = _full_cv_for_config(trial, data, folds)
        full_cv_frames.append(frame)
        oof_by_objective[objective] = oof
    full_cv_records = pd.concat(full_cv_frames, ignore_index=True)
    full_cv_records.to_csv(REPORT_DIR / "grouped_cv_results.csv", index=False)
    _log("grouped_cv", "PASS", folds=len(folds))
    candidates, comparison, tuned_oof, context = _collect_validation_candidates(
        data, best_trials, full_cv_records
    )
    selected_name, selection = _freeze_selection(
        candidates, comparison, data, tuned_oof, context
    )
    selected = candidates[selected_name]
    # Test data are loaded only after selection is frozen on disk.
    test_data = load_modeling_data(include_test=True)
    # Refresh test-split candidates by applying the same trained models.
    comparison_names = [
        "baseline_zero",
        "baseline_persistence",
        "baseline_rolling_2",
        "baseline_rolling_4",
        "baseline_rolling_8",
        "lgb_untuned_reference",
        selected_name,
        "ensemble_lgb_baseline",
        "ridge_linear",
    ]
    test_candidates = {}
    for name in dict.fromkeys(comparison_names):
        test_candidates[name] = {
            "family": candidates[name]["family"],
            "prediction": _candidate_test_prediction(
                name, candidates, test_data.test
            ),
        }
    strongest_baseline_name = str(
        comparison.loc[comparison["family"] == "baseline"]
        .sort_values(["validation_mae", "candidate"])
        .iloc[0]["candidate"]
    )
    predictions, test_metrics, selected_frame = _test_predictions(
        test_candidates,
        selected_name,
        strongest_baseline_name,
        selection,
        test_data,
        context,
    )
    bootstrap = _bootstrap_uncertainty(selected_frame, predictions)
    write_json(ARTIFACT_DIR / "bootstrap_uncertainty.json", bootstrap)
    subgroup = _subgroup_metrics(selected_frame)
    _plots(
        comparison,
        candidates,
        test_metrics,
        selected_frame,
        pd.read_csv(ARTIFACT_DIR / "test_customer_metrics.csv"),
        subgroup,
        candidates["lgb_full18_tuned"]["model"],
        test_data.test,
    )
    shap_result = _shap_analysis(
        candidates["lgb_full18_tuned"]["model"],
        test_data.test.sample(n=min(2000, len(test_data.test)), random_state=SEED),
    )
    write_json(EXPLAIN_DIR / "shap_validation.json", shap_result)
    environment = _environment_metadata()
    write_json(MANIFEST_DIR / "environment.json", environment)
    _write_reports(
        contract,
        study,
        best_trials,
        full_cv_records,
        comparison,
        selection,
        test_metrics,
        subgroup,
        bootstrap,
        shap_result,
        environment,
    )
    evaluation_manifest = {
        "schema_version": "1.0",
        "selected_candidate": selected_name,
        "selected_validation": selection["validation_metrics"],
        "test_metrics": test_metrics.to_dict("records"),
        "input_fingerprints": test_data.input_hashes,
        "selection_file_sha256": sha256_file(SELECTION_PATH),
        "test_unlock_sha256": sha256_file(TEST_UNLOCK_PATH),
        "prediction_file": str(PREDICTION_DIR / "test_predictions.parquet"),
        "selected_prediction_file": str(PREDICTION_DIR / "selected_test_predictions.parquet"),
        "bootstrap": bootstrap,
        "shap": shap_result,
        "runtime_seconds": time.perf_counter() - run_started,
    }
    write_json(MANIFEST_DIR / "evaluation_manifest.json", evaluation_manifest)
    deployment = {
        "schema_version": "1.0",
        "dataset_fingerprint": test_data.input_hashes[FEATURES_PATH.name],
        "model_fingerprint": sha256_file(MODEL_DIR / "lgbm_full18.txt"),
        "experiment_id": "cashflowai_v2_optuna_64",
        "selection_decision": selection,
        "predictor_contract": {
            "predictors": list(PREDICTORS),
            "feature_count": len(PREDICTORS),
        },
        "validation_metrics": comparison.to_dict("records"),
        "test_metrics": test_metrics.to_dict("records"),
        "prediction_paths": {
            "all_test_predictions": "artifacts/modeling/predictions/test_predictions.parquet",
            "selected_test_predictions": "artifacts/modeling/predictions/selected_test_predictions.parquet",
        },
        "feature_importance_path": "artifacts/modeling/explainability/feature_importance.csv",
        "shap_path": "artifacts/modeling/explainability/shap_values_sample.csv",
        "calibration": selected.get("calibration"),
        "alert": selection["alert_configuration"],
        "prediction_interval": selection["prediction_interval_configuration"],
        "bootstrap": bootstrap,
    }
    write_json(DEPLOYMENT_MANIFEST_PATH, deployment)
    _log(
        "complete",
        "PASS",
        selected_candidate=selected_name,
        runtime_seconds=evaluation_manifest["runtime_seconds"],
    )
    return evaluation_manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-optuna",
        action="store_true",
        help="Resume using the persisted Optuna study.",
    )
    parser.add_argument(
        "--finalize-artifacts",
        action="store_true",
        help="Publish reports/manifests from completed model artifacts.",
    )
    args = parser.parse_args(argv)
    try:
        result = (
            finalize_from_artifacts()
            if args.finalize_artifacts
            else run_pipeline(skip_optuna=args.skip_optuna)
        )
    except Exception as exc:
        _log("failure", "FAIL", error=repr(exc))
        raise
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
