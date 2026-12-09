"""Contract checks for the XGBoost and CatBoost handover experiments."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostRegressor
from xgboost import XGBRegressor

from cashflowai.metrics import mae, rmse


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("name", "model_path"),
    [
        ("xgboost", ROOT / "experiments/xgboost/models/xgboost_cashflow.json"),
        (
            "catboost",
            ROOT / "experiments/catboost/models/catboost_cashflow.cbm",
        ),
    ],
)
def test_experiment_metrics_reconcile_with_saved_predictions(
    name: str, model_path: Path
) -> None:
    base = ROOT / "experiments" / name
    metrics = json.loads(
        (base / f"results/{name}_metrics.json").read_text(encoding="utf-8")
    )
    predictions = pd.read_csv(base / f"results/{name}_test_predictions.csv")
    prediction_column = f"{name}_prediction"
    actual_column = "target_net_eur"

    assert model_path.is_file()
    assert len(predictions) == 70_877
    assert metrics["test"]["rows"] == len(predictions)
    assert mae(predictions[actual_column], predictions[prediction_column]) == pytest.approx(
        metrics["test"]["mae"], abs=1e-6
    )
    assert rmse(predictions[actual_column], predictions[prediction_column]) == pytest.approx(
        metrics["test"]["rmse"], abs=1e-6
    )
    assert np.isfinite(predictions[prediction_column]).all()

    importance = pd.read_csv(base / f"results/{name}_feature_importance.csv")
    assert len(importance) == 20
    assert importance["feature"].is_unique


def test_experiment_models_are_loadable() -> None:
    xgboost = XGBRegressor()
    xgboost.load_model(ROOT / "experiments/xgboost/models/xgboost_cashflow.json")
    assert xgboost.n_features_in_ == 20

    catboost = CatBoostRegressor()
    catboost.load_model(ROOT / "experiments/catboost/models/catboost_cashflow.cbm")
    assert len(catboost.feature_names_) == 20
