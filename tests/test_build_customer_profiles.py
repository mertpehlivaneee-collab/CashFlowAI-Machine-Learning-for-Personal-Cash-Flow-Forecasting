"""Tests for deterministic customer-profile generation and stratification."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts import build_customer_profiles as profiles


def _write_customers(path: Path, rows: list[tuple[str, str]]) -> None:
    pq.write_table(
        pa.table(
            {
                "client_id": [row[0] for row in rows],
                "segment": [row[1] for row in rows],
            }
        ),
        path,
    )


def _write_transactions(path: Path, rows: list[tuple[str, datetime, float, str]]) -> None:
    pq.write_table(
        pa.table(
            {
                "client_id_fk": [row[0] for row in rows],
                "book_date": pa.array(
                    [row[1] for row in rows], type=pa.timestamp("ns")
                ),
                "amount_eur": [row[2] for row in rows],
                "dc_indicator": [row[3] for row in rows],
            }
        ),
        path,
        row_group_size=7,
    )


def _metadata(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "inspection_mode": "metadata_only",
                "files": [
                    {
                        "table_name": "customers",
                        "columns": [
                            {
                                "name": "client_id",
                                "dictionary_description": "Unique customer identifier.",
                            },
                            {
                                "name": "segment",
                                "dictionary_description": "Customer segment.",
                            },
                        ],
                    },
                    {
                        "table_name": "transactions",
                        "columns": [
                            {
                                "name": "txn_id",
                                "dictionary_description": "Unique transaction identifier.",
                            },
                            {
                                "name": "client_id_fk",
                                "dictionary_description": "Joins to customers.client_id.",
                            },
                            {
                                "name": "book_date",
                                "dictionary_description": "Date the transaction was booked.",
                            },
                            {
                                "name": "amount_eur",
                                "dictionary_description": "Amount converted to EUR.",
                            },
                            {
                                "name": "dc_indicator",
                                "dictionary_description": "Direction. C credit and D debit.",
                            },
                        ],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )


def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    dataset = tmp_path / "student_export"
    dataset.mkdir()
    metadata = tmp_path / "metadata.json"
    _metadata(metadata)
    _write_customers(
        dataset / "customers.parquet",
        [
            ("C1", "Private"),
            ("C2", "Private"),
            ("C3", "Private"),
            ("C4", "Private"),
            ("C5", "Private"),
            ("C6", "Corporate"),
        ],
    )
    rows = []
    start = datetime(2024, 1, 1)
    for week in range(26):
        rows.append(("C1", start + timedelta(weeks=week), 10.0, "C"))
        rows.append(("C1", start + timedelta(weeks=week, days=1), 2.0, "D"))
    rows.append(("C1", datetime(2025, 1, 2), 5.0, "C"))
    rows.append(("C1", datetime(2025, 12, 29), 999.0, "C"))
    rows.append(("C2", datetime(2024, 1, 1), 1.0, "C"))
    for week in range(25):
        rows.append(("C3", start + timedelta(weeks=week), 2.0, "D"))
    rows.append(("C6", datetime(2024, 1, 1), 3.0, "C"))
    rows.append(("C6", datetime(2025, 1, 1), 3.0, "C"))
    rows.append(("C9", datetime(2024, 1, 1), 4.0, "D"))
    _write_transactions(dataset / "transactions.parquet", rows)
    return dataset, metadata


def test_window_active_weeks_schema_and_no_transaction_customer(tmp_path: Path) -> None:
    dataset, metadata = _fixture(tmp_path)
    output = tmp_path / "profiles.parquet"
    summary = profiles.build_customer_profiles(
        dataset,
        metadata,
        output,
        tmp_path / "summary.json",
        tmp_path / "summary.md",
        tmp_path / "runtime.json",
        batch_size=7,
    )
    table = pq.read_table(output)
    rows = {row["client_id"]: row for row in table.to_pylist()}

    assert table.schema == profiles.PROFILE_SCHEMA
    assert len(table) == 6
    assert rows["C1"]["transaction_count"] == 53
    assert rows["C1"]["active_complete_weeks"] == 27
    assert rows["C1"]["observed_history_days"] == 368
    assert rows["C1"]["active_2024"] is True
    assert rows["C1"]["active_2025"] is True
    assert rows["C1"]["eligible"] is True
    assert rows["C5"]["transaction_count"] == 0
    assert rows["C5"]["first_transaction_date"] is None
    assert rows["C5"]["observed_history_days"] is None
    assert rows["C5"]["eligible"] is False
    assert summary["validation"]["rows_after_window"] == 1
    assert summary["validation"]["orphan_customer_reference_rows"] == 1
    assert [row["client_id"] for row in table.to_pylist()] == sorted(
        [row["client_id"] for row in table.to_pylist()],
        key=lambda value: value.encode("utf-8"),
    )


def test_eligibility_threshold_boundaries(tmp_path: Path) -> None:
    dataset, metadata = _fixture(tmp_path)
    output = tmp_path / "profiles.parquet"
    profiles.build_customer_profiles(
        dataset,
        metadata,
        output,
        tmp_path / "summary.json",
        tmp_path / "summary.md",
        tmp_path / "runtime.json",
        batch_size=7,
    )
    rows = {row["client_id"]: row for row in pq.read_table(output).to_pylist()}

    assert rows["C2"]["transaction_count"] == 1
    assert rows["C2"]["eligible"] is False
    assert rows["C3"]["active_complete_weeks"] == 25
    assert rows["C3"]["eligible"] is False
    assert rows["C6"]["eligible"] is False
    assert "C9" not in rows


def test_duplicate_customer_ids_are_rejected(tmp_path: Path) -> None:
    dataset, metadata = _fixture(tmp_path)
    _write_customers(
        dataset / "customers.parquet",
        [("C1", "Private"), ("C1", "Private")],
    )

    with pytest.raises(ValueError, match="duplicate customer"):
        profiles.build_customer_profiles(
            dataset,
            metadata,
            tmp_path / "profiles.parquet",
            tmp_path / "summary.json",
            tmp_path / "summary.md",
            tmp_path / "runtime.json",
            batch_size=7,
        )


def test_idempotent_profile_and_summary_outputs(tmp_path: Path) -> None:
    dataset, metadata = _fixture(tmp_path)
    first_output = tmp_path / "first.parquet"
    first_json = tmp_path / "first.json"
    first_md = tmp_path / "first.md"
    profiles.build_customer_profiles(
        dataset,
        metadata,
        first_output,
        first_json,
        first_md,
        tmp_path / "first-runtime.json",
        batch_size=7,
    )
    first_table = pq.read_table(first_output)
    first_json_text = first_json.read_text(encoding="utf-8")
    first_md_text = first_md.read_text(encoding="utf-8")

    profiles.build_customer_profiles(
        dataset,
        metadata,
        first_output,
        first_json,
        first_md,
        tmp_path / "first-runtime.json",
        batch_size=7,
    )

    assert first_table.equals(pq.read_table(first_output))
    assert json.loads(first_json_text)["profile"] == json.loads(
        first_json.read_text(encoding="utf-8")
    )["profile"]
    assert first_md_text == first_md.read_text(encoding="utf-8")


def test_tertile_hash_ties_and_strata() -> None:
    records = [
        {
            "client_id": f"C{index:03d}",
            "transaction_count": 100,
            "active_complete_weeks": 104 if index < 6 else 100,
            "eligible": True,
        }
        for index in range(9)
    ]
    assigned, ties = profiles.assign_transaction_tiers(records)

    assert [sum(item["transaction_tier"] == tier for item in assigned) for tier in ("low", "medium", "high")] == [3, 3, 3]
    assert len(ties) == 2
    assert all(tie["transaction_count"] == 100 for tie in ties)
    assert len({item["client_id"] for item in assigned}) == 9


def test_exact_stratum_counts_and_largest_remainder() -> None:
    records = []
    for index in range(180):
        tier_count = 10 + index
        records.append(
            {
                "client_id": f"C{index:04d}",
                "transaction_count": tier_count,
                "active_complete_weeks": (104, 100, 50)[index % 3],
                "eligible": True,
            }
        )
    result = profiles.build_stratification(records, sample_size=180)

    assert sum(result["stratum_counts"].values()) == 180
    assert (
        sum(result["proposed_5000_allocation"].values())
        == result["sampling_target"]
        == 180
    )
    assert all(result["stratum_counts"][key] > 0 for key in result["stratum_counts"])
