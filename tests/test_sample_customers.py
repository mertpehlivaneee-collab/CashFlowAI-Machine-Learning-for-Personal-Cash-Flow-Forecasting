"""Tests for deterministic stratified customer sampling."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts import build_customer_profiles as profiles
from scripts import sample_customers as sampling


def make_profile_table(count: int = 90) -> pa.Table:
    rows = []
    for index in range(count):
        transaction_count = 60 + index
        active_weeks = (104, 100, 50)[index % 3]
        rows.append(
            {
                "client_id": f"C{index:05d}",
                "segment": "Private",
                "transaction_count": transaction_count,
                "active_complete_weeks": active_weeks,
                "first_transaction_date": None,
                "last_transaction_date": None,
                "observed_history_days": 180,
                "active_2024": True,
                "active_2025": True,
                "eligible": True,
            }
        )
    return pa.Table.from_pylist(rows, schema=profiles.PROFILE_SCHEMA)


def test_proportional_allocation_and_constrained_split() -> None:
    population_counts = {
        "low|full": 3836,
        "low|near_full": 29688,
        "low|partial": 29679,
        "medium|full": 24444,
        "medium|near_full": 33987,
        "medium|partial": 4772,
        "high|full": 44877,
        "high|near_full": 16949,
        "high|partial": 1376,
    }
    quotas = profiles.propose_allocations(population_counts, 5000)
    split_quota = sampling.allocate_partition_quotas(quotas)

    assert sum(quotas.values()) == 5000
    assert quotas == sampling.REVIEWED_ALLOCATIONS
    assert all(
        sum(split_quota[stratum].values()) == quotas[stratum]
        for stratum in sampling.STRATUM_ORDER
    )
    assert {
        split: sum(
            split_quota[stratum][split]
            for stratum in sampling.STRATUM_ORDER
        )
        for split in sampling.SPLITS
    } == {"train": 3500, "validation": 750, "test": 750}


def test_selection_is_stable_under_input_order_changes() -> None:
    table = make_profile_table()
    records = table.to_pylist()
    assigned, _, _ = _assigned(records)
    quotas = {
        stratum: sum(record["stratum"] == stratum for record in assigned)
        for stratum in sampling.STRATUM_ORDER
    }
    first = sampling.select_customers(assigned, quotas)
    second = sampling.select_customers(list(reversed(assigned)), quotas)

    assert [row["client_id"] for row in first] == [
        row["client_id"] for row in second
    ]
    assert len({row["client_id"] for row in first}) == len(first)


def test_tied_transaction_counts_use_hash_then_id() -> None:
    records = [
        {
            "client_id": f"C{index:03d}",
            "transaction_count": 100,
            "active_complete_weeks": 104,
            "eligible": True,
        }
        for index in range(9)
    ]
    assigned, _ = profiles.assign_transaction_tiers(records)
    tiers = {
        tier: sorted(
            row["client_id"]
            for row in assigned
            if row["transaction_tier"] == tier
        )
        for tier in ("low", "medium", "high")
    }

    assert sorted(sum(tiers.values(), [])) == [
        f"C{index:03d}" for index in range(9)
    ]
    assert all(len(values) == 3 for values in tiers.values())


def test_manifest_validation_rejects_overlap() -> None:
    records = [
        {"client_id": "C1", "eligible": True, "stratum": "low|full"},
        {"client_id": "C2", "eligible": True, "stratum": "low|full"},
    ]
    selected = [
        {**records[0], "transaction_tier": "low", "activity_band": "full", "sampling_rank": 1},
        {**records[1], "transaction_tier": "low", "activity_band": "full", "sampling_rank": 2},
    ]
    split_rows = [
        {"client_id": "C1", "stratum": "low|full", "split": "train"},
        {"client_id": "C1", "stratum": "low|full", "split": "validation"},
    ]
    result = sampling.validate_manifests(
        records,
        selected,
        split_rows,
        {"low|full": 2, "low|near_full": 0, "low|partial": 0,
         "medium|full": 0, "medium|near_full": 0, "medium|partial": 0,
         "high|full": 0, "high|near_full": 0, "high|partial": 0},
    )

    assert result["passed"] is False
    assert result["checks"]["no_duplicate_partition_ids"] is False
    assert set(result["overlap_counts"]) == {
        "train-validation",
        "train-test",
        "validation-test",
    }


def test_profile_fingerprint_failure(tmp_path: Path) -> None:
    table = make_profile_table()
    path = tmp_path / "profiles.parquet"
    pq.write_table(table, path)

    with pytest.raises(ValueError, match="fingerprint mismatch"):
        sampling.verify_profile(path, "0" * 64, 90)


def test_duplicate_profile_ids_are_rejected(tmp_path: Path) -> None:
    table = make_profile_table(2)
    duplicated = pa.concat_tables([table.slice(0, 1), table.slice(0, 1)])
    path = tmp_path / "profiles.parquet"
    pq.write_table(duplicated, path)
    digest = sampling._sha256_file(path)

    with pytest.raises(ValueError, match="duplicate customer"):
        sampling.verify_profile(path, digest, 2)


def test_empty_stratum_is_reported_not_fabricated() -> None:
    records = [
        {
            "client_id": f"C{index:03d}",
            "transaction_count": 100 + index,
            "active_complete_weeks": 104,
            "eligible": True,
        }
        for index in range(9)
    ]
    assigned, _ = profiles.assign_transaction_tiers(records)
    for record in assigned:
        record["activity_band"] = profiles.activity_band(
            record["active_complete_weeks"]
        )
    counts = {
        f"{tier}|{band}": sum(
            record["transaction_tier"] == tier
            and record["activity_band"] == band
            for record in assigned
        )
        for tier in ("low", "medium", "high")
        for band in ("full", "near_full", "partial")
    }

    assert counts["low|near_full"] == 0
    assert counts["low|partial"] == 0


def _assigned(
    records: list[dict[str, object]],
) -> tuple[list[dict[str, object]], dict[str, int], list[dict[str, object]]]:
    assigned, ties = profiles.assign_transaction_tiers(records)
    for record in assigned:
        record["activity_band"] = profiles.activity_band(
            int(record["active_complete_weeks"])
        )
        record["stratum"] = (
            f"{record['transaction_tier']}|{record['activity_band']}"
        )
    quotas = {
        stratum: sum(record["stratum"] == stratum for record in assigned)
        for stratum in sampling.STRATUM_ORDER
    }
    return assigned, quotas, ties
