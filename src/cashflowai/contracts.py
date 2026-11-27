"""Frozen data and experiment contracts for CashFlowAI model development."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
V2_DIR = ROOT / "data/interim/resampling_v2"
FEATURES_PATH = V2_DIR / "forecasting_features.parquet"
SPLIT_PATH = V2_DIR / "split_manifest.parquet"
PANEL_PATH = V2_DIR / "customer_week_panel.parquet"
SAMPLE_PATH = V2_DIR / "sample_manifest.parquet"
PROFILE_PATH = V2_DIR / "eligible_customer_profile.parquet"
COMPLETION_PATH = V2_DIR / "preprocessing_completion_manifest.json"

TARGET = "target_net_eur"
IDENTITY_COLUMNS = (
    "client_id",
    "split",
    "origin_week_index",
    "origin_week_start",
    "origin_week_end",
    "target_week_index",
    "target_week_start",
    "target_week_end",
    "history_week_count",
)
TARGET_DIAGNOSTICS = (
    "target_credit_eur",
    "target_debit_eur",
)
PREDICTORS = (
    "lag_1_net_eur",
    "lag_2_net_eur",
    "lag_4_net_eur",
    "lag_8_net_eur",
    "rolling_2_mean_eur",
    "rolling_4_mean_eur",
    "rolling_8_mean_eur",
    "rolling_8_std_eur",
    "credit_sum_2_eur",
    "credit_sum_4_eur",
    "debit_sum_2_eur",
    "debit_sum_4_eur",
    "active_day_count_2w",
    "active_week_count_8w",
    "origin_week_of_year",
    "origin_month",
    "target_week_of_year",
    "target_month",
)
FORBIDDEN_PREDICTORS = (
    "client_id",
    "split",
    "stratum",
    "monetary_tier",
    "frequency_tier",
    "total_monetary_volume_eur",
    "transactions_per_observed_week",
    TARGET,
    "target_credit_eur",
    "target_debit_eur",
)
SPLITS = ("train", "validation", "test")
SPLIT_CUSTOMER_COUNTS = {"train": 3_500, "validation": 750, "test": 750}
SPLIT_ROW_COUNTS = {
    "train": 328_369,
    "validation": 70_609,
    "test": 70_877,
}
TOTAL_ROWS = 469_855
TOTAL_CUSTOMERS = 5_000
SEED = 202401
THREADS = 8

EXPECTED_HASHES = {
    FEATURES_PATH: (
        "bffa3941fcf54fe3688d5d9016c612f56d0da36fe46fbc9c38832031d63bddc7"
    ),
    SPLIT_PATH: (
        "428c94f3e560723fccc8f8d4a36f86ee9a0ce5ef0120bfcf7e97851b5b64f7d4"
    ),
    PANEL_PATH: (
        "f91c25fc7a3a34ffba0fe22e51f0f50a386dd8591d2eb49b4f772d5f89b4a9bc"
    ),
    COMPLETION_PATH: (
        "396fa0b8d9392696021ee4d563b9744a4a7a2f4777173b46e1a7de21deac6dce"
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class LoadedData:
    all_rows: pd.DataFrame
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    strata: pd.DataFrame
    profiles: pd.DataFrame
    input_hashes: dict[str, str]


def verify_frozen_inputs() -> dict[str, str]:
    actual = {}
    for path, expected in EXPECTED_HASHES.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = sha256_file(path)
        if digest != expected:
            raise ValueError(
                f"Frozen input hash mismatch for {path.name}: "
                f"expected {expected}, got {digest}"
            )
        actual[path.name] = digest
    return actual


def load_modeling_data(include_test: bool = True) -> LoadedData:
    """Load projected model columns and enforce the frozen contract.

    Test rows are returned only when explicitly requested.
    """

    hashes = verify_frozen_inputs()
    required = IDENTITY_COLUMNS + PREDICTORS + TARGET_DIAGNOSTICS + (TARGET,)
    schema = pq.ParquetFile(FEATURES_PATH).schema_arrow
    missing = set(required) - set(schema.names)
    if missing:
        raise ValueError(f"Feature file lacks required columns: {sorted(missing)}")
    frame = pq.read_table(FEATURES_PATH, columns=list(required)).to_pandas()
    if len(frame) != TOTAL_ROWS:
        raise ValueError(f"Feature row count is {len(frame)}, expected {TOTAL_ROWS}")
    if set(PREDICTORS) & set(FORBIDDEN_PREDICTORS):
        raise ValueError("Predictor allowlist contains forbidden fields")
    customer_counts = frame.groupby("split")["client_id"].nunique().to_dict()
    row_counts = frame.groupby("split").size().to_dict()
    if customer_counts != SPLIT_CUSTOMER_COUNTS:
        raise ValueError(f"Split customer counts differ: {customer_counts}")
    if row_counts != SPLIT_ROW_COUNTS:
        raise ValueError(f"Split row counts differ: {row_counts}")
    split_sets = {
        split: set(frame.loc[frame["split"] == split, "client_id"])
        for split in SPLITS
    }
    if any(
        split_sets[left] & split_sets[right]
        for left, right in (
            ("train", "validation"),
            ("train", "test"),
            ("validation", "test"),
        )
    ):
        raise ValueError("Customer-disjoint split contains overlap")
    predictor_values = frame.loc[:, PREDICTORS].to_numpy(dtype="float64")
    target_values = frame[TARGET].to_numpy(dtype="float64")
    if not (
        pd.notna(predictor_values).all()
        and pd.notna(target_values).all()
        and pd.Series(predictor_values.ravel()).map(
            lambda value: pd.notna(value) and abs(value) < float("inf")
        ).all()
    ):
        raise ValueError("Feature or target values contain nulls/non-finite values")

    strata = pq.read_table(
        SAMPLE_PATH,
        columns=["client_id", "monetary_tier", "frequency_tier", "stratum"],
    ).to_pandas()
    profiles = pq.read_table(
        PROFILE_PATH,
        columns=[
            "client_id",
            "active_week_count",
            "transactions_per_observed_week",
            "total_monetary_volume_eur",
        ],
    ).to_pandas()
    grouped = {
        split: frame.loc[frame["split"] == split].reset_index(drop=True)
        for split in SPLITS
    }
    visible = (
        frame.reset_index(drop=True)
        if include_test
        else frame.loc[frame["split"] != "test"].reset_index(drop=True)
    )
    return LoadedData(
        all_rows=visible,
        train=grouped["train"],
        validation=grouped["validation"],
        test=grouped["test"] if include_test else pd.DataFrame(),
        strata=strata,
        profiles=profiles,
        input_hashes=hashes,
    )


def experiment_contract() -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "seed": SEED,
        "primary_metric": "MAE",
        "secondary_metric": "RMSE",
        "error_unit": "EUR",
        "target": TARGET,
        "row_identity": [
            "client_id",
            "origin_week_index",
            "target_week_index",
        ],
        "predictors": list(PREDICTORS),
        "forbidden_predictors": list(FORBIDDEN_PREDICTORS),
        "splits": {
            split: {
                "customers": SPLIT_CUSTOMER_COUNTS[split],
                "rows": SPLIT_ROW_COUNTS[split],
            }
            for split in SPLITS
        },
        "input_hashes": {
            path.name: expected for path, expected in EXPECTED_HASHES.items()
        },
        "baselines": {
            "zero": "Predict 0 EUR.",
            "persistence": "Use lag_1_net_eur.",
            "rolling_4": "Use rolling_4_mean_eur.",
            "rolling_2": "Optimized baseline using rolling_2_mean_eur.",
            "rolling_8": "Optimized baseline using rolling_8_mean_eur.",
        },
        "grouped_cv": {
            "folds": 5,
            "groups": "client_id",
            "training_customers_only": True,
            "selection_metric": "mean fold MAE",
        },
        "optuna": {
            "trials": 64,
            "objectives": [
                "regression",
                "regression_l1",
                "huber",
                "fair",
            ],
            "broad_search_folds": 2,
            "full_cv_candidates_per_objective": 1,
            "timeout_seconds": 7200,
            "sampler_seed": SEED,
            "pruner": "MedianPruner",
        },
        "model_selection": {
            "primary": "lowest validation MAE",
            "secondary": "lowest validation RMSE",
            "tie_breaker": "simpler candidate, then lower runtime",
            "test_sealed_until_decision_frozen": True,
        },
        "final_fit": "Original training split only; validation used for early stopping.",
        "test_protocol": "Evaluate all frozen candidates once on identical test rows.",
        "uncertainty": "Customer-cluster bootstrap with fixed seed.",
        "resource_limits": {
            "cpu_threads": THREADS,
            "max_optuna_seconds": 7200,
        },
    }


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
