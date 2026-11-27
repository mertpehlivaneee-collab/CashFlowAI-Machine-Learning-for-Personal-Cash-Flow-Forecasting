"""Data access helpers for the Streamlit dashboard."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class DashboardPaths:
    root: Path
    results: Path
    models: Path
    inputs: Path
    figures: Path
    deployment_manifest: Path
    test_predictions: Path
    selected_test_predictions: Path
    test_metrics: Path
    subgroup_metrics: Path
    feature_importance: Path
    shap_values: Path
    panel: Path


def resolve_paths() -> DashboardPaths:
    delivery_root = os.environ.get("CASHFLOWAI_DELIVERY_ROOT")
    if delivery_root:
        root = Path(delivery_root)
        results = root / "04_Results"
        models = root / "03_Trained_Model"
        inputs = root / "02_Model_Inputs"
        figures = results / "figures"
        return DashboardPaths(
            root=root,
            results=results,
            models=models,
            inputs=inputs,
            figures=figures,
            deployment_manifest=results / "deployment_manifest.json",
            test_predictions=results / "test_predictions.parquet",
            selected_test_predictions=results / "selected_test_predictions.parquet",
            test_metrics=results / "test_metrics.csv",
            subgroup_metrics=results / "test_subgroup_metrics.csv",
            feature_importance=results / "explainability/feature_importance.csv",
            shap_values=results / "explainability/shap_values_sample.csv",
            panel=inputs / "customer_week_panel.parquet",
        )
    artifacts = PROJECT_ROOT / "artifacts/modeling"
    return DashboardPaths(
        root=PROJECT_ROOT,
        results=artifacts / "predictions",
        models=artifacts / "models",
        inputs=PROJECT_ROOT / "data/interim/resampling_v2",
        figures=PROJECT_ROOT / "reports/figures/modeling",
        deployment_manifest=artifacts / "manifests/deployment_manifest.json",
        test_predictions=artifacts / "predictions/test_predictions.parquet",
        selected_test_predictions=artifacts
        / "predictions/selected_test_predictions.parquet",
        test_metrics=PROJECT_ROOT / "reports/modeling/test_metrics.csv",
        subgroup_metrics=PROJECT_ROOT
        / "reports/modeling/test_subgroup_metrics.csv",
        feature_importance=artifacts
        / "explainability/feature_importance.csv",
        shap_values=artifacts / "explainability/shap_values_sample.csv",
        panel=PROJECT_ROOT / "data/interim/resampling_v2/customer_week_panel.parquet",
    )


def _require(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Dashboard artifact missing: {path}")
    return path


def load_manifest(paths: DashboardPaths | None = None) -> dict:
    paths = paths or resolve_paths()
    return json.loads(_require(paths.deployment_manifest).read_text(encoding="utf-8"))


def load_test_metrics(paths: DashboardPaths | None = None) -> pd.DataFrame:
    paths = paths or resolve_paths()
    return pd.read_csv(_require(paths.test_metrics))


def load_subgroup_metrics(paths: DashboardPaths | None = None) -> pd.DataFrame:
    paths = paths or resolve_paths()
    return pd.read_csv(_require(paths.subgroup_metrics))


def load_predictions(
    selected_only: bool = False,
    paths: DashboardPaths | None = None,
) -> pd.DataFrame:
    paths = paths or resolve_paths()
    path = (
        paths.selected_test_predictions
        if selected_only
        else paths.test_predictions
    )
    return pq.read_table(_require(path)).to_pandas()


def load_feature_importance(paths: DashboardPaths | None = None) -> pd.DataFrame:
    paths = paths or resolve_paths()
    return pd.read_csv(_require(paths.feature_importance))


def load_customer_rows(paths: DashboardPaths | None = None) -> pd.DataFrame:
    paths = paths or resolve_paths()
    frame = load_predictions(selected_only=True, paths=paths)
    customers = sorted(frame["client_id"].astype(str).unique())
    mapping = {
        customer_id: f"Customer {index + 1:04d}"
        for index, customer_id in enumerate(customers)
    }
    frame = frame.copy()
    frame["pseudonym"] = frame["client_id"].astype(str).map(mapping)
    return frame


def load_customer_history(
    pseudonym: str,
    paths: DashboardPaths | None = None,
) -> pd.DataFrame:
    paths = paths or resolve_paths()
    rows = load_customer_rows(paths)
    selected = rows.loc[rows["pseudonym"] == pseudonym]
    if selected.empty:
        raise ValueError(f"Unknown dashboard customer: {pseudonym}")
    customer_id = str(selected.iloc[0]["client_id"])
    panel = pq.read_table(
        _require(paths.panel),
        columns=[
            "client_id",
            "week_index",
            "week_start",
            "week_end",
            "weekly_credit_eur",
            "weekly_debit_eur",
            "weekly_net_eur",
            "activity_status",
        ],
    ).to_pandas()
    return panel.loc[panel["client_id"].astype(str) == customer_id].copy()


def load_customer_forecast_rows(
    pseudonym: str,
    paths: DashboardPaths | None = None,
) -> pd.DataFrame:
    rows = load_customer_rows(paths)
    return rows.loc[rows["pseudonym"] == pseudonym].copy()


def customer_forecast_detail(
    pseudonym: str,
    origin_week_index: int,
    paths: DashboardPaths | None = None,
) -> dict:
    paths = paths or resolve_paths()
    selected = load_customer_forecast_rows(pseudonym, paths)
    row = selected.loc[
        selected["origin_week_index"] == int(origin_week_index)
    ]
    if len(row) != 1:
        raise ValueError("Expected exactly one selected forecast row")
    client_id = str(row.iloc[0]["client_id"])
    all_predictions = load_predictions(selected_only=False, paths=paths)
    model_rows = all_predictions.loc[
        (all_predictions["client_id"].astype(str) == client_id)
        & (all_predictions["origin_week_index"] == int(origin_week_index))
    ].copy()
    history = load_customer_history(pseudonym, paths)
    history = history.loc[history["week_index"] <= int(origin_week_index)].sort_values(
        "week_index"
    )
    return {
        "selected": row.iloc[0].to_dict(),
        "predictions": model_rows,
        "history": history,
    }
