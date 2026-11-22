"""Tests for monetary-volume by transaction-frequency resampling."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts import build_customer_profiles as profiles
from scripts import resample_v2


def _profile_row(
    client_id: str,
    transaction_count: int,
    active_weeks: int,
    first_date: date,
    eligible: bool = True,
) -> dict[str, object]:
    return {
        "client_id": client_id,
        "segment": "Private",
        "transaction_count": transaction_count,
        "active_complete_weeks": active_weeks,
        "first_transaction_date": first_date,
        "last_transaction_date": date(2025, 12, 28),
        "observed_history_days": 728,
        "active_2024": True,
        "active_2025": True,
        "eligible": eligible,
    }


def _transaction_fixture(
    tmp_path: Path,
) -> tuple[Path, list[dict[str, object]]]:
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    transactions = pa.table(
        {
            "client_id_fk": ["C1", "C1", "C1", "C2", "C2", "C3", "C1"],
            "book_date": pa.array(
                [
                    datetime(2024, 1, 1),
                    datetime(2024, 1, 2),
                    datetime(2024, 5, 20),
                    datetime(2024, 3, 11),
                    datetime(2024, 3, 18),
                    datetime(2024, 1, 1),
                    datetime(2025, 12, 29),
                ],
                type=pa.timestamp("ns"),
            ),
            "amount_eur": [10.0, 2.5, 5.0, 100.0, 40.0, 1_000.0, 999.0],
            "dc_indicator": ["C", "D", "C", "C", "D", "C", "C"],
        }
    )
    transaction_path = dataset / "transactions.parquet"
    pq.write_table(transactions, transaction_path, row_group_size=2)
    profile_records = [
        _profile_row("C1", 3, 2, date(2024, 1, 1)),
        _profile_row("C2", 2, 2, date(2024, 3, 11)),
        _profile_row("C3", 1, 1, date(2024, 1, 1), eligible=False),
    ]
    return transaction_path, profile_records


def test_monetary_arithmetic_frequency_and_zero_week_denominator(
    tmp_path: Path,
) -> None:
    transaction_path, profile_records = _transaction_fixture(tmp_path)
    scan = resample_v2.scan_transactions_v2(
        transaction_path,
        profile_records,
        expected_source_rows=7,
        batch_size=2,
        progress_every=0,
    )
    population, reconciliation = resample_v2.build_monetary_profiles(scan)
    by_id = {record["client_id"]: record for record in population}

    assert scan["validation"]["rows_after_complete_window"] == 1
    assert scan["validation"]["eligible_in_window_rows"] == 5
    assert by_id["C1"]["transaction_count"] == 3
    assert by_id["C1"]["active_week_count"] == 2
    assert by_id["C1"]["first_observed_week_index"] == 0
    assert by_id["C1"]["observed_week_count"] == 104
    assert by_id["C1"]["transactions_per_observed_week"] == pytest.approx(
        3 / 104
    )
    assert by_id["C1"]["total_credit_eur"] == 15.0
    assert by_id["C1"]["total_debit_eur"] == 2.5
    assert by_id["C1"]["total_monetary_volume_eur"] == 17.5

    assert by_id["C2"]["first_observed_week_index"] == 10
    assert by_id["C2"]["observed_week_count"] == 94
    assert by_id["C2"]["transactions_per_observed_week"] == pytest.approx(
        2 / 94
    )
    assert by_id["C2"]["total_monetary_volume_eur"] == 140.0
    assert reconciliation["transaction_count"] == 5
    assert reconciliation["total_monetary_volume_eur"] == 157.5


def test_late_start_and_observed_zero_weeks_are_not_active_weeks(
    tmp_path: Path,
) -> None:
    transaction_path, profile_records = _transaction_fixture(tmp_path)
    scan = resample_v2.scan_transactions_v2(
        transaction_path,
        profile_records,
        expected_source_rows=7,
        batch_size=3,
        progress_every=0,
    )
    population, _ = resample_v2.build_monetary_profiles(scan)
    by_id = {record["client_id"]: record for record in population}

    assert by_id["C2"]["observed_week_count"] == 94
    assert by_id["C2"]["active_week_count"] == 2
    assert by_id["C1"]["observed_week_count"] == 104
    assert by_id["C1"]["active_week_count"] == 2


def test_population_count_mismatch_blocks_profiling(tmp_path: Path) -> None:
    transaction_path, profile_records = _transaction_fixture(tmp_path)
    profile_records[0] = {
        **profile_records[0],
        "transaction_count": int(profile_records[0]["transaction_count"]) + 1,
    }
    scan = resample_v2.scan_transactions_v2(
        transaction_path,
        profile_records,
        expected_source_rows=7,
        batch_size=2,
        progress_every=0,
    )

    with pytest.raises(ValueError, match="reconciliation failed"):
        resample_v2.build_monetary_profiles(scan)


def test_tertile_boundaries_keep_equal_values_together() -> None:
    values = [1.0, 1.0, 1.0, 2.0, 3.0, 3.0, 3.0, 4.0, 5.0]
    records = [
        {
            "client_id": f"C{index:03d}",
            "measure": value,
        }
        for index, value in enumerate(values)
    ]
    metadata = resample_v2.assign_tertiles(records, "measure", "tier")

    assert metadata["thresholds"]["low_upper_inclusive"] == 1.0
    assert metadata["thresholds"]["medium_upper_inclusive"] == 3.0
    assert metadata["tier_counts"] == {
        "low": 3,
        "medium": 4,
        "high": 2,
    }
    tiers_at_one = {record["tier"] for record in records if record["measure"] == 1.0}
    tiers_at_three = {record["tier"] for record in records if record["measure"] == 3.0}
    assert tiers_at_one == {"low"}
    assert tiers_at_three == {"medium"}


def test_hamilton_allocation_is_deterministic_and_exact() -> None:
    counts = {
        stratum: 1_000 + index * 100
        for index, stratum in enumerate(resample_v2.STRATUM_ORDER)
    }
    first = resample_v2.propose_allocations(counts, 5_000)
    second = resample_v2.propose_allocations(
        dict(reversed(list(counts.items()))), 5_000
    )

    assert first == second
    assert sum(first.values()) == 5_000
    assert all(first[stratum] > 0 for stratum in resample_v2.STRATUM_ORDER)


def test_small_and_empty_strata_are_rejected_with_adjustment() -> None:
    small_population = [
        {"stratum": stratum}
        for stratum in resample_v2.STRATUM_ORDER
    ]
    with pytest.raises(resample_v2.DesignValidationError, match="merge"):
        resample_v2.validate_strata(
            small_population, minimum_stratum_population=2
        )

    empty_population = [
        {"stratum": stratum}
        for stratum in resample_v2.STRATUM_ORDER[:-1]
    ]
    with pytest.raises(resample_v2.DesignValidationError, match="Empty"):
        resample_v2.validate_strata(
            empty_population, minimum_stratum_population=1
        )


def _balanced_population() -> list[dict[str, object]]:
    records = []
    values = {
        "low": 1.0,
        "medium": 100.0,
        "high": 10_000.0,
    }
    frequency_values = {
        "low": 1.0,
        "medium": 10.0,
        "high": 100.0,
    }
    for monetary_tier in resample_v2.TIERS:
        for frequency_tier in resample_v2.TIERS:
            for index in range(10):
                records.append(
                    {
                        "client_id": (
                            f"{monetary_tier[0]}{frequency_tier[0]}{index:03d}"
                        ),
                        "total_monetary_volume_eur": values[monetary_tier],
                        "transactions_per_observed_week": frequency_values[
                            frequency_tier
                        ],
                        "eligible": True,
                    }
                )
    return records


def test_selection_and_splits_are_unique_disjoint_and_repeatable() -> None:
    population = _balanced_population()
    kwargs = {
        "sample_size": 18,
        "split_totals": {"train": 12, "validation": 3, "test": 3},
        "minimum_stratum_population": 1,
    }
    first = resample_v2._prepare_design(population, **kwargs)
    second = resample_v2._prepare_design(
        list(reversed(population)),
        **kwargs,
    )

    first_sample = first[4]
    second_sample = second[4]
    first_splits = first[5]
    second_splits = second[5]
    assert first_sample == second_sample
    assert first_splits == second_splits
    sample_ids = {record["client_id"] for record in first_sample}
    split_ids = [record["client_id"] for record in first_splits]
    assert len(sample_ids) == 18
    assert len(split_ids) == len(set(split_ids)) == 18
    assert set(split_ids) == sample_ids
    assert first[7]["passed"] is True


def test_source_fingerprint_validation_fails_closed(tmp_path: Path) -> None:
    source = tmp_path / "source.parquet"
    pq.write_table(pa.table({"value": [1]}), source)

    with pytest.raises(ValueError, match="fingerprint mismatch"):
        resample_v2._verify_fingerprint(source, "0" * 64, "Test source")


def test_profile_schema_loader_rejects_wrong_fingerprint(tmp_path: Path) -> None:
    profile = tmp_path / "profile.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [_profile_row("C1", 60, 50, date(2024, 1, 1))],
            schema=profiles.PROFILE_SCHEMA,
        ),
        profile,
    )

    with pytest.raises(ValueError, match="fingerprint mismatch"):
        resample_v2.load_profile_population(
            profile,
            "0" * 64,
            expected_rows=1,
            expected_eligible_count=1,
        )
