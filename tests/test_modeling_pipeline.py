"""Tests for model contracts, metrics and baseline forecasting."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from cashflowai.baselines import baseline_predictions
from cashflowai.contracts import (
    FORBIDDEN_PREDICTORS,
    PREDICTORS,
    experiment_contract,
    load_modeling_data,
)
from cashflowai.metrics import (
    classification_metrics,
    mae,
    percentage_change,
    regression_metrics,
    rmse,
)
from scripts import run_modeling_pipeline as pipeline


def test_metrics_equal_independent_calculation() -> None:
    actual = [0.0, -2.0, 4.0]
    predicted = [1.0, 1.0, 1.0]

    assert mae(actual, predicted) == pytest.approx((1 + 3 + 3) / 3)
    assert rmse(actual, predicted) == pytest.approx(math.sqrt(19 / 3))
    metrics = regression_metrics(actual, predicted)
    assert metrics["mean_signed_error"] == pytest.approx((-1 - 3 + 3) / 3)
    assert percentage_change(10.0, 9.0) == pytest.approx(-10.0)
    assert percentage_change(0.0, 9.0) is None


def test_classification_metric_confusion_matrix() -> None:
    result = classification_metrics(
        [True, True, False, False],
        [True, False, True, False],
    )
    assert result["true_positive"] == 1
    assert result["false_negative"] == 1
    assert result["false_positive"] == 1
    assert result["true_negative"] == 1
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(0.5)


def test_baseline_predictions_use_approved_aligned_features() -> None:
    frame = pd.DataFrame(
        {
            "lag_1_net_eur": [11.0, -3.0],
            "rolling_2_mean_eur": [5.0, 7.0],
            "rolling_4_mean_eur": [2.0, 8.0],
            "rolling_8_mean_eur": [1.0, 9.0],
        }
    )
    result = baseline_predictions(frame)
    assert np.array_equal(result["zero"], [0.0, 0.0])
    assert np.array_equal(result["persistence"], [11.0, -3.0])
    assert np.array_equal(result["rolling_2"], [5.0, 7.0])
    assert np.array_equal(result["rolling_4"], [2.0, 8.0])
    assert np.array_equal(result["rolling_8"], [1.0, 9.0])


def test_contract_has_exactly_eighteen_safe_predictors() -> None:
    contract = experiment_contract()
    assert len(contract["predictors"]) == 18
    assert tuple(contract["predictors"]) == PREDICTORS
    assert not set(PREDICTORS) & set(FORBIDDEN_PREDICTORS)
    assert contract["target"] == "target_net_eur"
    assert contract["seed"] == 202401
    assert contract["test_protocol"].startswith("Evaluate all frozen candidates")


def test_grouped_folds_have_disjoint_customers() -> None:
    frame = pd.DataFrame(
        {
            "client_id": [f"C{index // 5:03d}" for index in range(50)]
        }
    )
    folds = pipeline._group_folds(frame)
    assert len(folds) == 5
    for train_index, validation_index in folds:
        assert not set(
            frame.iloc[train_index]["client_id"]
        ) & set(frame.iloc[validation_index]["client_id"])


def test_lightgbm_training_produces_finite_predictions() -> None:
    rng = np.random.default_rng(202401)
    rows = 120
    frame = pd.DataFrame(
        {
            field: rng.normal(size=rows) for field in PREDICTORS
        }
    )
    frame["client_id"] = [f"C{index:03d}" for index in range(rows)]
    frame["target_net_eur"] = (
        0.7 * frame["lag_1_net_eur"]
        - 0.2 * frame["rolling_4_mean_eur"]
    )
    parameters = {
        "objective": "regression",
        "learning_rate": 0.1,
        "num_leaves": 8,
        "max_depth": 3,
        "min_child_samples": 5,
        "min_child_weight": 1e-3,
        "min_split_gain": 0.0,
        "feature_fraction": 1.0,
        "bagging_fraction": 1.0,
        "bagging_freq": 0,
        "lambda_l1": 0.0,
        "lambda_l2": 0.0,
        "max_bin": 127,
        "num_boost_rounds": 30,
    }
    model, prediction, best_iteration, elapsed = pipeline._train_lightgbm(
        parameters,
        frame.iloc[:90],
        frame.iloc[90:],
        list(PREDICTORS),
    )
    assert len(prediction) == 30
    assert np.isfinite(prediction).all()
    assert best_iteration >= 1
    assert elapsed >= 0


def test_calibration_and_alert_threshold_are_deterministic() -> None:
    actual = np.array([-20.0, -5.0, 0.0, 10.0, 30.0])
    prediction = actual + np.array([2.0, -2.0, 1.0, -1.0, 3.0])
    threshold_one, _ = pipeline._optimize_alert_threshold(actual, prediction)
    threshold_two, _ = pipeline._optimize_alert_threshold(actual, prediction)
    assert threshold_one == threshold_two


def test_live_contract_counts_and_split_isolation() -> None:
    data = load_modeling_data(include_test=False)
    assert len(data.train) == 328_369
    assert len(data.validation) == 70_609
    assert data.test.empty
    assert data.train["client_id"].nunique() == 3_500
    assert data.validation["client_id"].nunique() == 750
    assert not set(data.train["client_id"]) & set(data.validation["client_id"])
