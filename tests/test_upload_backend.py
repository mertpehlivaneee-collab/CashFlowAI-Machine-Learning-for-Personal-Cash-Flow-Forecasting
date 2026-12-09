"""Tests for CSV validation, upload feature construction, and experiment inference."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import upload_backend


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = ROOT / "cashflowai_sample_transactions.csv"


def _sample() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_PATH)


def test_sample_csv_supports_customer_level_catboost_inference() -> None:
    sample = _sample()
    results, clean, skipped = upload_backend.predict_uploaded_transactions(sample)

    assert len(clean) == len(sample)
    assert len(results) == 3
    assert skipped.empty
    assert set(results["customer_id"]) == {"SAMPLE001", "SAMPLE002", "SAMPLE003"}
    assert set(results["last_complete_week"]) == {"2024-02-19"}
    assert set(results["forecast_week_start"]) == {"2024-02-26"}
    assert np.isfinite(results["predicted_net_cash_flow_eur"]).all()


def test_upload_features_use_training_population_standard_deviation() -> None:
    clean = upload_backend.validate_transactions(_sample())
    features, skipped = upload_backend.build_customer_features(clean)
    row = features.loc[features["customer_id"] == "SAMPLE001"].iloc[0]

    weekly = clean.loc[
        clean["customer_id"] == "SAMPLE001"
    ].copy()
    weekly["week_start"] = weekly["book_date"].dt.to_period("W-SUN").dt.start_time
    weekly["net"] = np.where(
        weekly["dc_indicator"] == "C",
        weekly["amount_eur"],
        -weekly["amount_eur"],
    )
    complete = (
        weekly.groupby("week_start")["net"]
        .sum()
        .reindex(
            pd.date_range("2024-01-01", "2024-02-19", freq="7D"),
            fill_value=0.0,
        )
    )

    assert skipped.empty
    assert row["rolling_8_std_eur"] == pytest.approx(
        float(np.std(complete.to_numpy(), ddof=0))
    )


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("amount_eur", np.nan, "blank values"),
        ("amount_eur", np.inf, "finite positive"),
        ("amount_eur", 0.0, "finite positive"),
        ("amount_eur", -1.0, "finite positive"),
        ("dc_indicator", "X", "only C"),
    ],
)
def test_transaction_validation_rejects_invalid_values(
    column: str, value: object, message: str
) -> None:
    frame = _sample().head(2).copy()
    frame.loc[0, column] = value
    with pytest.raises(ValueError, match=message):
        upload_backend.validate_transactions(frame)


def test_transaction_validation_requires_columns_and_valid_dates() -> None:
    with pytest.raises(ValueError, match="Missing required columns"):
        upload_backend.validate_transactions(pd.DataFrame({"customer_id": ["A"]}))

    frame = _sample().head(2).copy()
    frame.loc[0, "book_date"] = "not-a-date"
    with pytest.raises(ValueError, match="invalid dates"):
        upload_backend.validate_transactions(frame)


def test_customer_history_requires_eight_complete_weeks() -> None:
    frame = _sample().loc[_sample()["customer_id"] == "SAMPLE001"].head(10)
    clean = upload_backend.validate_transactions(frame)
    with pytest.raises(ValueError, match="at least 8 complete weeks"):
        upload_backend.build_customer_features(clean)
