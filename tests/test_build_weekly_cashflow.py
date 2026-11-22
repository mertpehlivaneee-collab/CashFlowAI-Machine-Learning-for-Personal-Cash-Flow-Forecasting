"""Tests for weekly cash-flow panel construction."""

from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts import build_customer_profiles as profiles
from scripts import build_weekly_cashflow as weekly
from scripts import extract_sampled_transactions as extraction


def _hash(path: Path) -> str:
    return weekly._sha256_file(path)


def _replace_value(
    table: pa.Table,
    column_name: str,
    value: object,
) -> pa.Table:
    index = table.schema.names.index(column_name)
    field = table.schema.field(index)
    values = table.column(column_name).to_pylist()
    values[0] = value
    return table.set_column(
        index,
        field,
        pa.array(values, type=field.type),
    )


def write_fixture(tmp_path: Path, reverse_transactions: bool = False) -> dict[str, object]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    customers = pa.Table.from_pylist(
        [
            {"client_id": "C1", "segment": "Private"},
            {"client_id": "C2", "segment": "Private"},
        ],
        schema=extraction.CUSTOMER_OUTPUT_SCHEMA,
    )
    customers_path = tmp_path / "sampled_customers.parquet"
    pq.write_table(customers, customers_path)

    sample = pa.Table.from_pylist(
        [
            {
                "client_id": "C1",
                "transaction_tier": "low",
                "activity_band": "full",
                "stratum": "low|full",
                "sampling_rank": 1,
            },
            {
                "client_id": "C2",
                "transaction_tier": "low",
                "activity_band": "full",
                "stratum": "low|full",
                "sampling_rank": 2,
            },
        ],
        schema=extraction.SAMPLE_SCHEMA,
    )
    sample_path = tmp_path / "sample_manifest.parquet"
    pq.write_table(sample, sample_path)
    split = pa.Table.from_pylist(
        [
            {"client_id": "C1", "stratum": "low|full", "split": "train"},
            {"client_id": "C2", "stratum": "low|full", "split": "test"},
        ],
        schema=extraction.SPLIT_SCHEMA,
    )
    split_path = tmp_path / "split_manifest.parquet"
    pq.write_table(split, split_path)

    profile = pa.Table.from_pylist(
        [
            {
                "client_id": "C1",
                "segment": "Private",
                "transaction_count": 5,
                "active_complete_weeks": 2,
                "first_transaction_date": date(2024, 1, 1),
                "last_transaction_date": date(2024, 1, 9),
                "observed_history_days": 9,
                "active_2024": True,
                "active_2025": True,
                "eligible": True,
            },
            {
                "client_id": "C2",
                "segment": "Private",
                "transaction_count": 3,
                "active_complete_weeks": 2,
                "first_transaction_date": date(2024, 1, 10),
                "last_transaction_date": date(2024, 1, 17),
                "observed_history_days": 8,
                "active_2024": True,
                "active_2025": True,
                "eligible": True,
            },
        ],
        schema=profiles.PROFILE_SCHEMA,
    )
    profile_path = tmp_path / "profiles.parquet"
    pq.write_table(profile, profile_path)

    transactions = pa.table(
        {
            "txn_id": ["T1", "T2", "T3", "T4", "T3", "T5", "T6", "T7"],
            "client_id_fk": ["C1", "C1", "C1", "C1", "C1", "C2", "C2", "C2"],
            "book_date": pa.array(
                [
                    datetime(2024, 1, 1),
                    datetime(2024, 1, 2),
                    datetime(2024, 1, 8),
                    datetime(2024, 1, 8),
                    datetime(2024, 1, 8),
                    datetime(2024, 1, 10),
                    datetime(2024, 1, 16),
                    datetime(2024, 1, 17),
                ],
                type=pa.timestamp("ns"),
            ),
            "amount_eur": [10.0, 2.0, 0.1, 1.0, 0.2, 20.0, 5.0, 7.0],
            "dc_indicator": ["C", "D", "C", "D", "C", "C", "D", "C"],
            "txn_type": ["salary", "bill", "salary", "bill", "salary", "salary", "bill", "salary"],
            "channel": ["online", "card", "online", "card", "online", "online", "card", "online"],
            "purpose_code": ["SALA", "ELEC", "SALA", "ELEC", "SALA", "SALA", "ELEC", "SALA"],
        }
    )
    if reverse_transactions:
        transactions = transactions.take(pa.array(list(reversed(range(transactions.num_rows)))))
    transactions_path = tmp_path / "sampled_transactions.parquet"
    pq.write_table(transactions, transactions_path, row_group_size=2)
    return {
        "transactions": transactions_path,
        "customers": customers_path,
        "sample": sample_path,
        "split": split_path,
        "profile": profile_path,
        "hashes": {
            "transactions": _hash(transactions_path),
            "customers": _hash(customers_path),
            "sample": _hash(sample_path),
            "split": _hash(split_path),
            "profile": _hash(profile_path),
        },
    }


def panel_build_kwargs(
    paths: dict[str, object],
    tmp_path: Path,
    name: str = "panel.parquet",
) -> dict[str, object]:
    return {
        "transactions_path": paths["transactions"],
        "customers_path": paths["customers"],
        "sample_manifest_path": paths["sample"],
        "split_manifest_path": paths["split"],
        "profile_path": paths["profile"],
        "panel_path": tmp_path / name,
        "metadata_path": tmp_path / f"{name}.json",
        "expected_hashes": paths["hashes"],
        "expected_sample_size": 2,
        "expected_profile_rows": 2,
        "expected_split_counts": {"train": 1, "validation": 0, "test": 1},
        "expected_transaction_count": 8,
        "expected_panel_rows": 207,
        "expected_panel_rows_by_split": {
            "train": 104,
            "validation": 0,
            "test": 103,
        },
        "expected_repeated_ids": 1,
        "expected_repeated_rows": 2,
        "expected_sample_schema": weekly.SAMPLE_SCHEMA,
    }


def build_panel(
    paths: dict[str, object],
    tmp_path: Path,
    name: str = "panel.parquet",
) -> tuple[pa.Table, dict[str, object]]:
    metadata = weekly.build_weekly_panel(
        **panel_build_kwargs(paths, tmp_path, name)
    )
    return pq.read_table(tmp_path / name), metadata


def test_weekly_panel_boundaries_zeros_and_precision(tmp_path: Path) -> None:
    paths = write_fixture(tmp_path)
    panel, metadata = build_panel(paths, tmp_path)
    rows = {(r["client_id"], r["week_index"]): r for r in panel.to_pylist()}

    assert panel.num_rows == 207
    assert metadata["panel_rows_by_split"] == {
        "train": 104,
        "validation": 0,
        "test": 103,
    }
    assert metadata["zero_activity_week_count"] == 203
    assert rows[("C1", 0)]["weekly_credit_eur"] == 10.0
    assert rows[("C1", 0)]["weekly_debit_eur"] == 2.0
    assert rows[("C1", 1)]["weekly_credit_eur"] == pytest.approx(0.3, abs=1e-15)
    assert rows[("C1", 1)]["duplicate_txn_id_row_count"] == 2
    assert rows[("C1", 1)]["duplicate_txn_id_group_count"] == 1
    assert ("C2", 0) not in rows
    assert rows[("C2", 1)]["activity_status"] == "active"
    assert rows[("C2", 2)]["weekly_net_eur"] == 2.0
    assert metadata["monetary_reconciliation"]["credit_difference_eur"] <= 1e-8
    assert metadata["monetary_reconciliation"]["debit_difference_eur"] <= 1e-8


def test_panel_is_independent_of_input_row_order(tmp_path: Path) -> None:
    paths_a = write_fixture(tmp_path / "a")
    paths_b = write_fixture(tmp_path / "b", reverse_transactions=True)
    panel_a, _ = build_panel(paths_a, tmp_path / "a", "a.parquet")
    panel_b, _ = build_panel(paths_b, tmp_path / "b", "b.parquet")

    assert panel_a.equals(panel_b)


def test_identical_full_rows_fail_duplicate_policy(tmp_path: Path) -> None:
    paths = write_fixture(tmp_path)
    table = pq.read_table(paths["transactions"])
    duplicate = pa.concat_tables([table, table.slice(0, 1)])

    with pytest.raises(ValueError, match="identical full rows"):
        weekly._duplicate_diagnostics(duplicate, expected_repeated_ids=2, expected_repeated_rows=4)


def test_fingerprint_failure_aborts(tmp_path: Path) -> None:
    paths = write_fixture(tmp_path)
    hashes = dict(paths["hashes"])
    hashes["transactions"] = "0" * 64

    with pytest.raises(ValueError, match="fingerprint mismatch"):
        weekly.build_weekly_panel(
            transactions_path=paths["transactions"],
            customers_path=paths["customers"],
            sample_manifest_path=paths["sample"],
            split_manifest_path=paths["split"],
            profile_path=paths["profile"],
            panel_path=tmp_path / "panel.parquet",
            metadata_path=tmp_path / "panel.json",
            expected_hashes=hashes,
            expected_sample_size=2,
            expected_profile_rows=2,
            expected_split_counts={"train": 1, "validation": 0, "test": 1},
            expected_transaction_count=8,
            expected_panel_rows=207,
            expected_panel_rows_by_split={"train": 104, "validation": 0, "test": 103},
            expected_repeated_ids=1,
            expected_repeated_rows=2,
            expected_sample_schema=weekly.SAMPLE_SCHEMA,
        )


def test_identical_duplicate_split_rows_fail(tmp_path: Path) -> None:
    paths = write_fixture(tmp_path)
    split = pq.read_table(paths["split"])
    pq.write_table(
        pa.concat_tables([split, split.slice(0, 1)]),
        paths["split"],
    )
    paths["hashes"]["split"] = _hash(paths["split"])

    with pytest.raises(ValueError, match="duplicate customer rows"):
        weekly.build_weekly_panel(**panel_build_kwargs(paths, tmp_path))


def test_conflicting_split_rows_fail(tmp_path: Path) -> None:
    paths = write_fixture(tmp_path)
    split = pq.read_table(paths["split"])
    conflicting = pa.Table.from_pylist(
        [
            {
                "client_id": "C1",
                "stratum": "low|full",
                "split": "test",
            }
        ],
        schema=extraction.SPLIT_SCHEMA,
    )
    pq.write_table(
        pa.concat_tables([split, conflicting]),
        paths["split"],
    )
    paths["hashes"]["split"] = _hash(paths["split"])

    with pytest.raises(ValueError, match="conflicting customer assignments"):
        weekly.build_weekly_panel(**panel_build_kwargs(paths, tmp_path))


def test_missing_split_customer_fails(tmp_path: Path) -> None:
    paths = write_fixture(tmp_path)
    split = pq.read_table(paths["split"])
    pq.write_table(split.slice(0, 1), paths["split"])
    paths["hashes"]["split"] = _hash(paths["split"])

    with pytest.raises(ValueError, match="row count mismatch"):
        weekly.build_weekly_panel(**panel_build_kwargs(paths, tmp_path))


@pytest.mark.parametrize(
    ("column_name", "value", "message"),
    [
        ("txn_id", None, "transaction IDs contain nulls"),
        ("txn_id", "", "transaction IDs contain blank"),
        ("client_id_fk", None, "customer IDs contain nulls"),
        ("client_id_fk", "", "customer IDs contain blank"),
        ("book_date", None, "booking dates contain nulls"),
        ("amount_eur", None, "amounts contain nulls"),
        ("amount_eur", 0.0, "finite and strictly positive"),
        ("amount_eur", -1.0, "finite and strictly positive"),
        ("amount_eur", float("nan"), "finite and strictly positive"),
        ("amount_eur", math.inf, "finite and strictly positive"),
        ("amount_eur", -math.inf, "finite and strictly positive"),
        ("dc_indicator", "X", "must be C or D"),
        ("client_id_fk", "UNKNOWN", "unknown customers"),
        ("book_date", datetime(2023, 12, 31), "outside the study window"),
        ("book_date", datetime(2025, 12, 29), "outside the study window"),
    ],
)
def test_transaction_validation_rejects_invalid_values(
    tmp_path: Path,
    column_name: str,
    value: object,
    message: str,
) -> None:
    paths = write_fixture(tmp_path)
    transactions = pq.read_table(paths["transactions"])
    invalid = _replace_value(transactions, column_name, value)

    with pytest.raises(ValueError, match=message):
        weekly._validate_transactions(invalid, ("C1", "C2"))


def test_invalid_transaction_aborts_before_panel_publication(
    tmp_path: Path,
) -> None:
    paths = write_fixture(tmp_path)
    transactions = pq.read_table(paths["transactions"])
    invalid = _replace_value(transactions, "amount_eur", float("nan"))
    pq.write_table(invalid, paths["transactions"])
    paths["hashes"]["transactions"] = _hash(paths["transactions"])
    kwargs = panel_build_kwargs(paths, tmp_path)

    with pytest.raises(ValueError, match="finite and strictly positive"):
        weekly.build_weekly_panel(**kwargs)

    assert not kwargs["panel_path"].exists()
    assert not kwargs["metadata_path"].exists()


@pytest.mark.parametrize("file_name", ["panel.json", "summary.md"])
def test_atomic_metadata_and_report_publication_preserve_existing_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    file_name: str,
) -> None:
    target = tmp_path / file_name
    target.write_text("original\n", encoding="utf-8")

    def fail_replace(source: Path, destination: Path) -> None:
        raise OSError("simulated publication failure")

    monkeypatch.setattr(weekly.os, "replace", fail_replace)
    with pytest.raises(OSError, match="publication failure"):
        weekly._write_text_atomic(target, "replacement\n")

    assert target.read_text(encoding="utf-8") == "original\n"
    assert not list(tmp_path.glob(f".{file_name}.*.tmp"))
