"""Tests for versioned resampling V2 downstream integration."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts import build_resampling_v2_downstream as downstream
from scripts import build_weekly_cashflow as weekly
from scripts import extract_sampled_transactions as extraction
from scripts import resample_v2
from tests.test_build_weekly_cashflow import panel_build_kwargs, write_fixture
from tests.test_extract_sampled_transactions import _fixture


def _sha256(path: Path) -> str:
    return extraction._sha256_file(path)


def _v2_profile_rows() -> list[dict[str, object]]:
    return [
        {
            "client_id": "C1",
            "segment": "Private",
            "source_profile_transaction_count": 2,
            "transaction_count": 2,
            "active_week_count": 2,
            "first_observed_week_index": 0,
            "first_transaction_date": date(2024, 1, 1),
            "observed_week_count": 104,
            "transactions_per_observed_week": 2 / 104,
            "total_credit_eur": 40.0,
            "total_debit_eur": 0.0,
            "total_monetary_volume_eur": 40.0,
            "monetary_tier": "low",
            "frequency_tier": "low",
            "stratum": "low|low",
            "eligible": True,
        },
        {
            "client_id": "C2",
            "segment": "Private",
            "source_profile_transaction_count": 2,
            "transaction_count": 2,
            "active_week_count": 2,
            "first_observed_week_index": 0,
            "first_transaction_date": date(2024, 1, 2),
            "observed_week_count": 104,
            "transactions_per_observed_week": 2 / 104,
            "total_credit_eur": 0.0,
            "total_debit_eur": 80.0,
            "total_monetary_volume_eur": 80.0,
            "monetary_tier": "low",
            "frequency_tier": "low",
            "stratum": "low|low",
            "eligible": True,
        },
    ]


def _v2_sample_rows() -> list[dict[str, object]]:
    return [
        {
            "client_id": "C1",
            "monetary_tier": "low",
            "frequency_tier": "low",
            "stratum": "low|low",
            "sampling_rank": 1,
        },
        {
            "client_id": "C2",
            "monetary_tier": "low",
            "frequency_tier": "low",
            "stratum": "low|low",
            "sampling_rank": 2,
        },
    ]


def _prepare_v2_extraction_fixture(
    tmp_path: Path,
) -> tuple[dict[str, object], dict[str, str]]:
    paths = _fixture(tmp_path)
    pq.write_table(
        pa.Table.from_pylist(
            _v2_profile_rows(), schema=resample_v2.V2_PROFILE_SCHEMA
        ),
        paths["profile"],
    )
    pq.write_table(
        pa.Table.from_pylist(
            _v2_sample_rows(), schema=resample_v2.SAMPLE_SCHEMA
        ),
        paths["sample"],
    )
    hashes = {
        "sample": _sha256(paths["sample"]),
        "split": _sha256(paths["split"]),
        "customers": _sha256(paths["customers"]),
        "transactions": _sha256(paths["transactions"]),
        "profile": _sha256(paths["profile"]),
    }
    return paths, hashes


def test_v2_extraction_reconciles_profile_monetary_totals(
    tmp_path: Path,
) -> None:
    paths, hashes = _prepare_v2_extraction_fixture(tmp_path)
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
        expected_hashes=hashes,
        expected_sample_size=2,
        expected_split_counts={"train": 1, "validation": 0, "test": 1},
        expected_sample_schema=resample_v2.SAMPLE_SCHEMA,
    )

    assert summary["financial_reconciliation"] == {
        "profile_totals_available": True,
        "mismatched_customer_count": 0,
        "extracted_credit_total_eur": 40.0,
        "extracted_debit_total_eur": 80.0,
        "profile_credit_total_eur": 40.0,
        "profile_debit_total_eur": 80.0,
    }


def test_v2_profile_monetary_mismatch_blocks_extraction(tmp_path: Path) -> None:
    paths, hashes = _prepare_v2_extraction_fixture(tmp_path)
    profile_rows = _v2_profile_rows()
    profile_rows[0]["total_credit_eur"] = 41.0
    pq.write_table(
        pa.Table.from_pylist(
            profile_rows, schema=resample_v2.V2_PROFILE_SCHEMA
        ),
        paths["profile"],
    )
    hashes["profile"] = _sha256(paths["profile"])

    with pytest.raises(ValueError, match="monetary totals"):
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
            expected_hashes=hashes,
            expected_sample_size=2,
            expected_split_counts={"train": 1, "validation": 0, "test": 1},
            expected_sample_schema=resample_v2.SAMPLE_SCHEMA,
        )


def test_weekly_builder_accepts_v2_sample_schema(tmp_path: Path) -> None:
    paths = write_fixture(tmp_path)
    sample = pq.read_table(paths["sample"]).to_pylist()
    v2_rows = [
        {
            "client_id": row["client_id"],
            "monetary_tier": "low",
            "frequency_tier": "low",
            "stratum": row["stratum"],
            "sampling_rank": row["sampling_rank"],
        }
        for row in sample
    ]
    pq.write_table(
        pa.Table.from_pylist(v2_rows, schema=resample_v2.SAMPLE_SCHEMA),
        paths["sample"],
    )
    paths["hashes"]["sample"] = _sha256(paths["sample"])
    kwargs = panel_build_kwargs(paths, tmp_path)
    kwargs["expected_sample_schema"] = resample_v2.SAMPLE_SCHEMA

    metadata = weekly.build_weekly_panel(**kwargs)

    assert metadata["panel"]["row_count"] == 207
    assert metadata["split_customer_counts"] == {"train": 1, "test": 1}


def test_panel_expectations_are_derived_from_v2_extraction(
    tmp_path: Path,
) -> None:
    paths, hashes = _prepare_v2_extraction_fixture(tmp_path)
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
        expected_hashes=hashes,
        expected_sample_size=2,
        expected_split_counts={"train": 1, "validation": 0, "test": 1},
        expected_sample_schema=resample_v2.SAMPLE_SCHEMA,
    )
    derived = downstream._derive_panel_expectations(
        tmp_path / "sampled_transactions.parquet",
        paths["split"],
    )

    assert derived["transaction_count"] == 4
    assert derived["panel_rows"] == 208
    assert derived["panel_rows_by_split"] == {
        "train": 104,
        "validation": 0,
        "test": 104,
    }
    feature_rows, feature_splits = downstream._feature_expected_counts(
        derived["panel_rows_by_customer"],
        {"C1": "train", "C2": "test"},
    )
    assert feature_rows == 192
    assert feature_splits == {"train": 96, "validation": 0, "test": 96}
