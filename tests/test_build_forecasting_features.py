"""Tests for leakage-safe weekly feature generation."""

from __future__ import annotations

import json
import math
from datetime import date, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts import build_forecasting_features as features
from tests.test_build_weekly_cashflow import build_panel, write_fixture


def _replace_panel_value(
    table: pa.Table,
    column_name: str,
    row_index: int,
    value: object,
) -> pa.Table:
    index = table.schema.names.index(column_name)
    field = table.schema.field(index)
    values = table.column(column_name).to_pylist()
    values[row_index] = value
    return table.set_column(
        index,
        field,
        pa.array(values, type=field.type),
    )


def test_lag_rolling_std_and_target_alignment() -> None:
    rows = []
    start = date(2024, 1, 1)
    for week in range(104):
        rows.append(
            {
                "client_id": "C1",
                "split": "train",
                "week_index": week,
                "week_start": start + timedelta(days=week * 7),
                "week_end": start + timedelta(days=week * 7 + 6),
                "weekly_credit_eur": float(week + 1),
                "weekly_debit_eur": 0.0,
                "weekly_net_eur": float(week + 1),
                "transaction_count": 1,
                "active_day_count": 1,
            }
        )
    result = features.build_feature_records({"C1": rows})
    first = result[0]

    assert len(result) == 96
    assert first["origin_week_index"] == 7
    assert first["lag_1_net_eur"] == 8.0
    assert first["lag_2_net_eur"] == 7.0
    assert first["lag_4_net_eur"] == 5.0
    assert first["lag_8_net_eur"] == 1.0
    assert first["rolling_2_mean_eur"] == 7.5
    assert first["rolling_4_mean_eur"] == 6.5
    assert first["rolling_8_mean_eur"] == 4.5
    assert first["rolling_8_std_eur"] == pytest.approx(math.sqrt(5.25))
    assert first["target_week_index"] == 8
    assert first["target_net_eur"] == 9.0


def test_feature_output_counts_splits_and_repeatability(tmp_path: Path) -> None:
    paths = write_fixture(tmp_path)
    panel, _ = build_panel(paths, tmp_path)
    output_path = tmp_path / "features.parquet"
    runtime_path = tmp_path / "feature_runtime.json"
    json_path = tmp_path / "features.json"
    markdown_path = tmp_path / "features.md"
    summary = features.build_forecasting_features(
        panel_path=tmp_path / "panel.parquet",
        build_metadata_path=tmp_path / "panel.parquet.json",
        features_path=output_path,
        runtime_path=runtime_path,
        json_report=json_path,
        markdown_report=markdown_path,
        expected_customers=2,
        expected_feature_rows=191,
        expected_split_rows={"train": 96, "validation": 0, "test": 95},
    )
    first_table = pq.read_table(output_path)
    first_hash = features._sha256_file(output_path)

    assert first_table.num_rows == 191
    assert summary["features"]["split_row_counts"] == {
        "train": 96,
        "validation": 0,
        "test": 95,
    }
    assert summary["validation"]["split_row_counts"] == {
        "train": 96,
        "validation": 0,
        "test": 95,
    }
    assert summary["validation"]["split_customer_counts"] == {
        "train": 1,
        "validation": 0,
        "test": 1,
    }
    assert summary["runtime"]["elapsed_measurement_start"].startswith(
        "build_forecasting_features entry"
    )
    assert "Process-lifetime" in summary["runtime"][
        "process_lifetime_memory_scope"
    ]
    assert set(features.ALLOWED_MODEL_PREDICTORS).isdisjoint(
        {
            "client_id",
            "split",
            "target_credit_eur",
            "target_debit_eur",
            "target_net_eur",
        }
    )
    assert "target_net_eur" not in features.ALLOWED_MODEL_PREDICTORS

    features.build_forecasting_features(
        panel_path=tmp_path / "panel.parquet",
        build_metadata_path=tmp_path / "panel.parquet.json",
        features_path=output_path,
        runtime_path=runtime_path,
        json_report=json_path,
        markdown_report=markdown_path,
        expected_customers=2,
        expected_feature_rows=191,
        expected_split_rows={"train": 96, "validation": 0, "test": 95},
    )

    assert first_table.equals(pq.read_table(output_path))
    assert first_hash == features._sha256_file(output_path)


def test_feature_fingerprint_failure_aborts(tmp_path: Path) -> None:
    paths = write_fixture(tmp_path)
    build_panel(paths, tmp_path)
    metadata_path = tmp_path / "panel.parquet.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["panel"]["sha256"] = "0" * 64
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="fingerprint differs"):
        features.build_forecasting_features(
            panel_path=tmp_path / "panel.parquet",
            build_metadata_path=metadata_path,
            features_path=tmp_path / "features.parquet",
            runtime_path=tmp_path / "runtime.json",
            json_report=tmp_path / "summary.json",
            markdown_report=tmp_path / "summary.md",
            expected_customers=2,
            expected_feature_rows=191,
            expected_split_rows={"train": 96, "validation": 0, "test": 95},
        )


@pytest.mark.parametrize(
    ("column_name", "row_index", "value", "message"),
    [
        (
            "week_index",
            0,
            104,
            "week_index outside",
        ),
        (
            "week_start",
            0,
            date(2024, 1, 2),
            "week_start does not agree",
        ),
        (
            "week_end",
            0,
            date(2024, 1, 8),
            "week_end does not agree",
        ),
    ],
)
def test_panel_validation_rejects_bad_calendar_fields(
    tmp_path: Path,
    column_name: str,
    row_index: int,
    value: object,
    message: str,
) -> None:
    paths = write_fixture(tmp_path)
    panel, _ = build_panel(paths, tmp_path)
    invalid = _replace_panel_value(panel, column_name, row_index, value)

    with pytest.raises(ValueError, match=message):
        features._validate_panel(invalid, expected_customers=2)


def test_panel_validation_rejects_duplicate_customer_week(tmp_path: Path) -> None:
    paths = write_fixture(tmp_path)
    panel, _ = build_panel(paths, tmp_path)
    duplicate = pa.concat_tables([panel, panel.slice(0, 1)])

    with pytest.raises(ValueError, match="duplicate keys"):
        features._validate_panel(duplicate, expected_customers=2)


def test_panel_validation_rejects_conflicting_splits(tmp_path: Path) -> None:
    paths = write_fixture(tmp_path)
    panel, _ = build_panel(paths, tmp_path)
    invalid = _replace_panel_value(panel, "split", 0, "test")

    with pytest.raises(ValueError, match="conflicting split"):
        features._validate_panel(invalid, expected_customers=2)


def test_panel_validation_rejects_noncontiguous_history(tmp_path: Path) -> None:
    paths = write_fixture(tmp_path)
    panel, _ = build_panel(paths, tmp_path)
    missing = panel.take(pa.array([index for index in range(panel.num_rows) if index != 1]))

    with pytest.raises(ValueError, match="not a contiguous"):
        features._validate_panel(missing, expected_customers=2)


def test_updated_panel_hash_does_not_bypass_calendar_validation(
    tmp_path: Path,
) -> None:
    paths = write_fixture(tmp_path)
    panel, _ = build_panel(paths, tmp_path)
    invalid = _replace_panel_value(panel, "week_start", 0, date(2024, 1, 2))
    panel_path = tmp_path / "panel.parquet"
    metadata_path = tmp_path / "panel.parquet.json"
    pq.write_table(invalid, panel_path)

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["panel"]["sha256"] = features._sha256_file(panel_path)
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    output_path = tmp_path / "features.parquet"

    with pytest.raises(ValueError, match="week_start does not agree"):
        features.build_forecasting_features(
            panel_path=panel_path,
            build_metadata_path=metadata_path,
            features_path=output_path,
            runtime_path=tmp_path / "runtime.json",
            json_report=tmp_path / "summary.json",
            markdown_report=tmp_path / "summary.md",
            expected_customers=2,
            expected_feature_rows=191,
            expected_split_rows={"train": 96, "validation": 0, "test": 95},
        )

    assert not output_path.exists()
