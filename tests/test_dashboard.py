"""Dashboard contract and user-facing data consistency tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from cashflowai.dashboard_data import (
    DashboardPaths,
    customer_forecast_detail,
    load_customer_rows,
    load_feature_importance,
    load_predictions,
    load_test_metrics,
    resolve_paths,
)
from cashflowai.contracts import PREDICTORS
from cashflowai.metrics import mae


def test_dashboard_artifacts_exist_and_counts_align() -> None:
    paths = resolve_paths()
    for path in (
        paths.deployment_manifest,
        paths.test_predictions,
        paths.selected_test_predictions,
        paths.test_metrics,
        paths.subgroup_metrics,
        paths.feature_importance,
        paths.panel,
    ):
        assert path.is_file(), path
    predictions = load_predictions()
    selected = load_predictions(selected_only=True)
    assert len(predictions) == 70_877 * 9
    assert len(selected) == 70_877
    assert selected["client_id"].nunique() == 750


def test_customer_pseudonyms_and_forecast_detail_are_consistent() -> None:
    customers = load_customer_rows()
    assert customers["pseudonym"].str.startswith("Customer ").all()
    pseudonym = sorted(customers["pseudonym"].unique())[0]
    origin = int(
        customers.loc[customers["pseudonym"] == pseudonym, "origin_week_index"]
        .sort_values()
        .iloc[0]
    )
    detail = customer_forecast_detail(pseudonym, origin)
    selected = detail["selected"]
    assert selected["target_week_index"] == selected["origin_week_index"] + 1
    assert len(detail["history"]) > 0
    assert len(detail["predictions"]) == 9
    assert abs(
        selected["absolute_error"]
        - abs(selected["target_net_eur"] - selected["prediction"])
    ) < 1e-9


def test_dashboard_metrics_match_saved_predictions() -> None:
    selected = load_predictions(selected_only=True)
    metrics = load_test_metrics().set_index("candidate")
    value = metrics.loc["lgb_calibrated_raw"]
    assert mae(selected["target_net_eur"], selected["prediction"]) == pytest.approx(
        value["mae"], abs=1e-9
    )
    importance = load_feature_importance()
    assert len(importance) == 18
    assert set(importance["feature"]) == set(PREDICTORS)


def test_dashboard_startup_and_page_navigation() -> None:
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(app_path, default_timeout=60).run()
    assert not app.exception
    assert any(title.value == "CashFlowAI" for title in app.title)
    app.query_params["page"] = "Model Performance"
    app.run()
    assert not app.exception
    app.query_params["page"] = "Upload Transactions"
    app.run()
    assert not app.exception


def test_delivery_paths_use_copied_explainability_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CASHFLOWAI_DELIVERY_ROOT", str(tmp_path))
    paths = resolve_paths()
    assert isinstance(paths, DashboardPaths)
    assert paths.feature_importance == (
        tmp_path / "04_Results/explainability/feature_importance.csv"
    )
    assert paths.shap_values == (
        tmp_path / "04_Results/explainability/shap_values_sample.csv"
    )
