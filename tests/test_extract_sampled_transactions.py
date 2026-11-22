"""Tests for sampled transaction extraction."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from scripts import extract_sampled_transactions as extraction
from scripts import sample_customers
from scripts import build_resampling_v2_downstream as downstream


def _hash(path: Path) -> str:
    return extraction._sha256_file(path)


def _fixture(tmp_path: Path) -> dict[str, object]:
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    customers = pa.table(
        {
            "client_id": ["C1", "C2", "C3"],
            "segment": ["Private", "Private", "Private"],
        }
    )
    customers_path = dataset / "customers.parquet"
    pq.write_table(customers, customers_path)
    transactions = pa.table(
        {
            "txn_id": ["T1", "T2", "T3", "T4", "T5", "T6"],
            "client_id_fk": ["C1", "C2", "C1", "C3", "C1", "C2"],
            "book_date": pa.array(
                [
                    datetime(2024, 1, 1),
                    datetime(2024, 1, 2),
                    datetime(2024, 1, 9),
                    datetime(2024, 1, 10),
                    datetime(2025, 12, 29),
                    datetime(2024, 1, 11),
                ],
                type=pa.timestamp("ns"),
            ),
            "amount_eur": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "dc_indicator": ["C", "D", "C", "D", "C", "D"],
            "txn_type": ["salary", "card_purchase", "salary", "utility", "salary", "utility"],
            "channel": ["online", "card", "online", "branch", "online", "branch"],
            "purpose_code": ["SALA", "GDDS", "SALA", "ELEC", "SALA", "ELEC"],
        }
    )
    transactions_path = dataset / "transactions.parquet"
    pq.write_table(transactions, transactions_path, row_group_size=2)
    profile_path = tmp_path / "profiles.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "client_id": "C1",
                    "segment": "Private",
                    "transaction_count": 2,
                    "active_complete_weeks": 104,
                    "first_transaction_date": None,
                    "last_transaction_date": None,
                    "observed_history_days": 200,
                    "active_2024": True,
                    "active_2025": True,
                    "eligible": True,
                },
                {
                    "client_id": "C2",
                    "segment": "Private",
                    "transaction_count": 2,
                    "active_complete_weeks": 104,
                    "first_transaction_date": None,
                    "last_transaction_date": None,
                    "observed_history_days": 200,
                    "active_2024": True,
                    "active_2025": True,
                    "eligible": True,
                },
            ],
            schema=extraction.PROFILE_SCHEMA,
        ),
        profile_path,
    )
    sample_path = tmp_path / "sample.parquet"
    pq.write_table(
        pa.Table.from_pylist(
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
        ),
        sample_path,
    )
    split_path = tmp_path / "split.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"client_id": "C1", "stratum": "low|full", "split": "train"},
                {"client_id": "C2", "stratum": "low|full", "split": "test"},
            ],
            schema=extraction.SPLIT_SCHEMA,
        ),
        split_path,
    )
    return {
        "dataset": dataset,
        "customers": customers_path,
        "transactions": transactions_path,
        "profile": profile_path,
        "sample": sample_path,
        "split": split_path,
    }


def _hashes(paths: dict[str, object]) -> dict[str, str]:
    return {
        "sample": _hash(paths["sample"]),
        "split": _hash(paths["split"]),
        "customers": _hash(paths["customers"]),
        "transactions": _hash(paths["transactions"]),
        "profile": _hash(paths["profile"]),
    }


def _extract(paths: dict[str, object], tmp_path: Path) -> dict[str, object]:
    return extraction.extract_sample(
        dataset_dir=paths["dataset"],
        profile_path=paths["profile"],
        sample_manifest_path=paths["sample"],
        split_manifest_path=paths["split"],
        transaction_output=tmp_path / "sampled_transactions.parquet",
        customer_output=tmp_path / "sampled_customers.parquet",
        runtime_report=tmp_path / "runtime.json",
        json_report=tmp_path / "summary.json",
        markdown_report=tmp_path / "summary.md",
        batch_size=2,
        expected_hashes=_hashes(paths),
        expected_sample_size=2,
        expected_split_counts={"train": 1, "validation": 0, "test": 1},
    )


def test_membership_window_preservation_and_count_reconciliation(
    tmp_path: Path,
) -> None:
    paths = _fixture(tmp_path)
    summary = _extract(paths, tmp_path)
    table = pq.read_table(tmp_path / "sampled_transactions.parquet")

    assert table.num_rows == 4
    assert table.column("txn_id").to_pylist() == ["T1", "T2", "T3", "T6"]
    assert table.column("client_id_fk").to_pylist() == [
        "C1",
        "C2",
        "C1",
        "C2",
    ]
    assert summary["validation"]["selected_customer_rows_outside_window"] == 1
    assert summary["validation"]["extracted_total_matches_profile_total"]
    assert summary["transactions_by_split"] == {
        "train": 2,
        "validation": 0,
        "test": 2,
    }


def test_duplicate_ids_and_rows_are_preserved(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    table = pq.read_table(paths["transactions"])
    duplicated = pa.concat_tables([table, table.slice(0, 2)])
    pq.write_table(duplicated, paths["transactions"], row_group_size=2)
    # The expected counts must reflect the duplicate source rows.
    profile = pq.read_table(paths["profile"]).to_pylist()
    for row in profile:
        row["transaction_count"] += 1
    pq.write_table(pa.Table.from_pylist(profile, schema=extraction.PROFILE_SCHEMA), paths["profile"])
    summary = _extract(paths, tmp_path)
    output = pq.read_table(tmp_path / "sampled_transactions.parquet")

    assert output.num_rows == 6
    assert summary["validation"]["duplicate_transaction_id_extra_rows"] == 2
    assert summary["validation"]["distinct_duplicate_transaction_ids"] == 2


def test_missing_optional_fields_are_reported(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    table = pq.read_table(paths["transactions"]).drop_columns(
        ["txn_type", "channel", "purpose_code"]
    )
    pq.write_table(table, paths["transactions"], row_group_size=2)
    summary = _extract(paths, tmp_path)
    output = pq.read_table(tmp_path / "sampled_transactions.parquet")

    assert summary["missing_optional_transaction_fields"] == [
        "txn_type",
        "channel",
        "purpose_code",
    ]
    assert output.schema.names == [
        "txn_id",
        "client_id_fk",
        "book_date",
        "amount_eur",
        "dc_indicator",
    ]


def test_missing_selected_customer_count_fails(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    profile = pq.read_table(paths["profile"]).to_pylist()
    profile[1]["transaction_count"] = 3
    pq.write_table(
        pa.Table.from_pylist(profile, schema=extraction.PROFILE_SCHEMA),
        paths["profile"],
    )

    with pytest.raises(ValueError, match="do not match profile counts"):
        _extract(paths, tmp_path)
    assert not (tmp_path / "sampled_transactions.parquet").exists()


def test_fingerprint_failure_does_not_write_outputs(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    bad_hashes = _hashes(paths)
    bad_hashes["transactions"] = "0" * 64

    with pytest.raises(ValueError, match="fingerprint mismatch"):
        extraction.extract_sample(
            dataset_dir=paths["dataset"],
            profile_path=paths["profile"],
            sample_manifest_path=paths["sample"],
            split_manifest_path=paths["split"],
            transaction_output=tmp_path / "sampled_transactions.parquet",
            customer_output=tmp_path / "sampled_customers.parquet",
            runtime_report=tmp_path / "runtime.json",
            json_report=tmp_path / "summary.json",
            markdown_report=tmp_path / "summary.md",
            batch_size=2,
            expected_hashes=bad_hashes,
            expected_sample_size=2,
            expected_split_counts={"train": 1, "validation": 0, "test": 1},
        )
    assert not (tmp_path / "sampled_transactions.parquet").exists()


def test_idempotent_extraction(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    extraction.extract_sample(
        dataset_dir=paths["dataset"],
        profile_path=paths["profile"],
        sample_manifest_path=paths["sample"],
        split_manifest_path=paths["split"],
        transaction_output=tmp_path / "sampled_transactions.parquet",
        customer_output=tmp_path / "sampled_customers.parquet",
        runtime_report=tmp_path / "runtime.json",
        json_report=tmp_path / "summary.json",
        markdown_report=tmp_path / "summary.md",
        batch_size=2,
        expected_hashes=_hashes(paths),
        expected_sample_size=2,
        expected_split_counts={"train": 1, "validation": 0, "test": 1},
    )
    first = pq.read_table(tmp_path / "sampled_transactions.parquet")
    first_hash = _hash(tmp_path / "sampled_transactions.parquet")
    extraction.extract_sample(
        dataset_dir=paths["dataset"],
        profile_path=paths["profile"],
        sample_manifest_path=paths["sample"],
        split_manifest_path=paths["split"],
        transaction_output=tmp_path / "sampled_transactions.parquet",
        customer_output=tmp_path / "sampled_customers.parquet",
        runtime_report=tmp_path / "runtime.json",
        json_report=tmp_path / "summary.json",
        markdown_report=tmp_path / "summary.md",
        batch_size=2,
        expected_hashes=_hashes(paths),
        expected_sample_size=2,
        expected_split_counts={"train": 1, "validation": 0, "test": 1},
    )

    assert first.equals(pq.read_table(tmp_path / "sampled_transactions.parquet"))
    assert first_hash == _hash(tmp_path / "sampled_transactions.parquet")


def test_full_schema_mode_preserves_all_source_columns_types_and_values(
    tmp_path: Path,
) -> None:
    paths = _fixture(tmp_path)
    source = pq.read_table(paths["transactions"])
    extended = source.append_column(
        "amount_orig", pa.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    ).append_column(
        "trx_ccy", pa.array(["EUR"] * len(source))
    ).append_column(
        "merchant_country",
        pa.array(["DE", None, "DE", "AT", "DE", "AT"]),
    )
    pq.write_table(extended, paths["transactions"], row_group_size=2)
    summary = extraction.extract_sample(
        dataset_dir=paths["dataset"],
        profile_path=paths["profile"],
        sample_manifest_path=paths["sample"],
        split_manifest_path=paths["split"],
        transaction_output=tmp_path / "sampled_transactions.parquet",
        customer_output=tmp_path / "sampled_customers.parquet",
        runtime_report=tmp_path / "runtime.json",
        json_report=tmp_path / "summary.json",
        markdown_report=tmp_path / "summary.md",
        batch_size=2,
        expected_hashes=_hashes(paths),
        expected_sample_size=2,
        expected_split_counts={"train": 1, "validation": 0, "test": 1},
        preserve_full_schema=True,
    )
    output = pq.read_table(tmp_path / "sampled_transactions.parquet")
    source_schema = pq.ParquetFile(paths["transactions"]).schema_arrow
    members = pc.is_in(
        extended.column("client_id_fk"),
        value_set=pa.array(["C1", "C2"]),
    )
    dates = extended.column("book_date")
    in_window = pc.and_(
        pc.greater_equal(dates, pa.scalar(datetime(2024, 1, 1), pa.timestamp("ns"))),
        pc.less(dates, pa.scalar(datetime(2025, 12, 29), pa.timestamp("ns"))),
    )
    expected = extended.filter(pc.and_(members, in_window))

    assert output.schema == source_schema
    assert output.schema.names == source_schema.names
    assert output.schema.names == extended.schema.names
    assert output.equals(expected)
    assert output.column("merchant_country").null_count == 1
    assert summary["outputs"]["transactions"]["schema"] == [
        {"name": field.name, "type": str(field.type)}
        for field in source_schema
    ]
    validation = downstream._validate_full_source_artifact(
        paths["transactions"],
        tmp_path / "sampled_transactions.parquet",
        paths["sample"],
    )
    assert validation["schema_exact"] is True
    assert validation["column_names_and_order_exact"] is True
    assert validation["logical_types_and_nullability_exact"] is True
    assert validation["physical_and_parquet_logical_metadata_exact"] is True
    assert validation["all_20_column_values_and_row_order_exact"] is True


def test_parquet_schema_metadata_correction_preserves_raw_types(
    tmp_path: Path,
) -> None:
    source_path = Path("synthetic_banking/student_export/transactions.parquet")
    source = pq.ParquetFile(source_path)
    batch = next(
        source.iter_batches(
            batch_size=10, columns=source.schema_arrow.names
        )
    )
    target = pa.Table.from_batches([batch], schema=source.schema_arrow)
    target_path = tmp_path / "target.parquet"
    pq.write_table(target, target_path)

    assert extraction._parquet_schema_signature(
        target_path
    ) != extraction._parquet_schema_signature(source_path)

    extraction._preserve_parquet_schema_metadata(source_path, target_path)

    assert extraction._parquet_schema_signature(
        target_path
    ) == extraction._parquet_schema_signature(source_path)
    assert pq.read_table(target_path).equals(target)
