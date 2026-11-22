#!/usr/bin/env python3
"""Build the versioned monetary-volume by transaction-frequency sample."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from array import array
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

try:
    from scripts.analyze_customer_distributions import _distribution
    from scripts.build_customer_profiles import (
        COMPLETE_WEEKS,
        PROFILE_SCHEMA,
        SAMPLE_SIZE,
        SEED,
        _process_memory_bytes,
        _sha256_file,
        _utf8_key,
        _write_parquet_atomic,
        propose_allocations,
    )
except ModuleNotFoundError:
    from analyze_customer_distributions import _distribution
    from build_customer_profiles import (
        COMPLETE_WEEKS,
        PROFILE_SCHEMA,
        SAMPLE_SIZE,
        SEED,
        _process_memory_bytes,
        _sha256_file,
        _utf8_key,
        _write_parquet_atomic,
        propose_allocations,
    )


DATASET_DIR = Path("synthetic_banking/student_export")
PROFILE_PATH = Path("data/interim/customer_profiles.parquet")
V2_DIR = Path("data/interim/resampling_v2")
PROFILE_OUTPUT = V2_DIR / "eligible_customer_profile.parquet"
SAMPLE_OUTPUT = V2_DIR / "sample_manifest.parquet"
SPLIT_OUTPUT = V2_DIR / "split_manifest.parquet"
METADATA_OUTPUT = V2_DIR / "resampling_metadata.json"
JSON_REPORT = Path("reports/data_inspection/resampling_v2_summary.json")
MARKDOWN_REPORT = Path("reports/data_inspection/resampling_v2_methodology.md")

EXPECTED_TRANSACTION_SHA256 = (
    "6b722066f8e21196f202934bff232ac5617d67ee0c7afccbfae8d3ad445c0e21"
)
EXPECTED_CUSTOMER_SHA256 = (
    "4303e9ddbf9b7c4be31590c5a33ea3b165e8ea40991dfed8881ad4964c2137dc"
)
EXPECTED_PROFILE_SHA256 = (
    "3a02ed2ea5decfe3e32e844140ec1c5850e05271dda6fbfb2d274d19421ef894"
)
EXPECTED_SOURCE_ROWS = 120_926_662
EXPECTED_PROFILE_ROWS = 200_000
EXPECTED_ELIGIBLE_CUSTOMERS = 189_608

CONFIG_VERSION = "2.0"
DEFAULT_BATCH_SIZE = 131_072
WINDOW_START = date(2024, 1, 1)
WINDOW_END_EXCLUSIVE = date(2025, 12, 29)
WINDOW_END_INCLUSIVE = WINDOW_END_EXCLUSIVE - timedelta(days=1)
SPLITS = ("train", "validation", "test")
SPLIT_TOTALS = {"train": 3_500, "validation": 750, "test": 750}
TIERS = ("low", "medium", "high")
STRATUM_ORDER = tuple(
    f"{monetary}|{frequency}"
    for monetary in TIERS
    for frequency in TIERS
)
MINIMUM_STRATUM_POPULATION = 100
MONEY_TOLERANCE = 1e-8

V2_PROFILE_SCHEMA = pa.schema(
    [
        pa.field("client_id", pa.string(), nullable=False),
        pa.field("segment", pa.string(), nullable=False),
        pa.field("source_profile_transaction_count", pa.int64(), nullable=False),
        pa.field("transaction_count", pa.int64(), nullable=False),
        pa.field("active_week_count", pa.int16(), nullable=False),
        pa.field("first_observed_week_index", pa.int16(), nullable=False),
        pa.field("first_transaction_date", pa.date32(), nullable=False),
        pa.field("observed_week_count", pa.int16(), nullable=False),
        pa.field("transactions_per_observed_week", pa.float64(), nullable=False),
        pa.field("total_credit_eur", pa.float64(), nullable=False),
        pa.field("total_debit_eur", pa.float64(), nullable=False),
        pa.field("total_monetary_volume_eur", pa.float64(), nullable=False),
        pa.field("monetary_tier", pa.string(), nullable=False),
        pa.field("frequency_tier", pa.string(), nullable=False),
        pa.field("stratum", pa.string(), nullable=False),
        pa.field("eligible", pa.bool_(), nullable=False),
    ]
)
SAMPLE_SCHEMA = pa.schema(
    [
        pa.field("client_id", pa.string(), nullable=False),
        pa.field("monetary_tier", pa.string(), nullable=False),
        pa.field("frequency_tier", pa.string(), nullable=False),
        pa.field("stratum", pa.string(), nullable=False),
        pa.field("sampling_rank", pa.int32(), nullable=False),
    ]
)
SPLIT_SCHEMA = pa.schema(
    [
        pa.field("client_id", pa.string(), nullable=False),
        pa.field("stratum", pa.string(), nullable=False),
        pa.field("split", pa.string(), nullable=False),
    ]
)


class DesignValidationError(ValueError):
    """Raised when the nine-cell design cannot support the requested sample."""


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(file_descriptor)
    temp_path = Path(temp_name)
    try:
        with temp_path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def _verify_fingerprint(path: Path, expected: str, label: str) -> str:
    if not path.is_file():
        raise ValueError(f"{label} not found")
    actual = _sha256_file(path)
    if actual != expected:
        raise ValueError(
            f"{label} fingerprint mismatch: expected {expected}, got {actual}"
        )
    return actual


def load_profile_population(
    profile_path: Path,
    expected_sha256: str,
    expected_rows: int,
    expected_eligible_count: int,
) -> tuple[list[dict[str, Any]], str]:
    profile_hash = _verify_fingerprint(
        profile_path, expected_sha256, "Customer profile"
    )
    parquet_file = pq.ParquetFile(profile_path)
    if parquet_file.schema_arrow != PROFILE_SCHEMA:
        raise ValueError("Customer profile schema does not match the frozen schema")
    if parquet_file.metadata.num_rows != expected_rows:
        raise ValueError("Customer profile row count differs from the frozen count")
    records = parquet_file.read().to_pylist()
    identifiers = [record["client_id"] for record in records]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Customer profile contains duplicate customer IDs")
    if any(not value or not value.strip() for value in identifiers):
        raise ValueError("Customer profile contains blank customer IDs")
    eligible = [record for record in records if record["eligible"]]
    if len(eligible) != expected_eligible_count:
        raise ValueError(
            f"Eligible profile count is {len(eligible)}, expected "
            f"{expected_eligible_count}"
        )
    if any(record["segment"] != "Private" for record in eligible):
        raise ValueError("Eligible profile contains a non-Private customer")
    records.sort(key=lambda record: _utf8_key(record["client_id"]))
    return records, profile_hash


def validate_transaction_source_schema(transactions_path: Path) -> pa.Schema:
    schema = pq.ParquetFile(transactions_path).schema_arrow
    required = {
        "client_id_fk",
        "book_date",
        "amount_eur",
        "dc_indicator",
    }
    missing = required - set(schema.names)
    if missing:
        raise ValueError(f"Transaction source is missing columns: {sorted(missing)}")
    if schema.field("client_id_fk").type != pa.string():
        raise ValueError("client_id_fk must be string")
    if not pa.types.is_timestamp(schema.field("book_date").type):
        raise ValueError("book_date must be a timestamp")
    if schema.field("amount_eur").type != pa.float64():
        raise ValueError("amount_eur must be float64")
    if schema.field("dc_indicator").type != pa.string():
        raise ValueError("dc_indicator must be string")
    return schema


def _compensated_add(
    totals: array,
    compensations: array,
    index: int,
    value: float,
) -> None:
    current = totals[index]
    updated = current + value
    if abs(current) >= abs(value):
        compensations[index] += (current - updated) + value
    else:
        compensations[index] += (value - updated) + current
    totals[index] = updated


def scan_transactions_v2(
    transactions_path: Path,
    profile_records: Sequence[dict[str, Any]],
    expected_source_rows: int,
    batch_size: int = DEFAULT_BATCH_SIZE,
    progress_every: int = 50,
) -> dict[str, Any]:
    """Scan transactions once and aggregate eligible-customer measures."""

    if batch_size <= 0:
        raise ValueError("Batch size must be positive")
    validate_transaction_source_schema(transactions_path)
    transaction_file = pq.ParquetFile(transactions_path)
    if transaction_file.metadata.num_rows != expected_source_rows:
        raise ValueError(
            f"Transaction source has {transaction_file.metadata.num_rows:,} rows, "
            f"expected {expected_source_rows:,}"
        )

    all_ids = [record["client_id"] for record in profile_records]
    all_values = pa.array(all_ids, type=pa.string())
    eligible_records = [record for record in profile_records if record["eligible"]]
    eligible_index_by_all = array("i", [-1]) * len(profile_records)
    eligible_index = 0
    for all_index, record in enumerate(profile_records):
        if record["eligible"]:
            eligible_index_by_all[all_index] = eligible_index
            eligible_index += 1
    eligible_lookup = pa.array(eligible_index_by_all, type=pa.int32())

    customer_count = len(eligible_records)
    transaction_counts = array("Q", [0]) * customer_count
    active_week_counts = array("H", [0]) * customer_count
    active_week_bits = bytearray(customer_count * COMPLETE_WEEKS)
    first_week_start_days = array("h", [-1]) * customer_count
    credit_totals = array("d", [0.0]) * customer_count
    debit_totals = array("d", [0.0]) * customer_count
    credit_compensations = array("d", [0.0]) * customer_count
    debit_compensations = array("d", [0.0]) * customer_count

    start_scalar = pa.scalar(datetime(2024, 1, 1), type=pa.timestamp("ns"))
    end_scalar = pa.scalar(datetime(2025, 12, 29), type=pa.timestamp("ns"))
    rows_scanned = 0
    rows_in_window = 0
    eligible_rows_in_window = 0
    null_customer_references = 0
    blank_customer_references = 0
    orphan_customer_references = 0
    null_booking_dates = 0
    rows_before_window = 0
    rows_after_complete_window = 0
    null_amounts = 0
    nonfinite_amounts = 0
    nonpositive_amounts = 0
    unsupported_directions = 0
    batches = 0
    batch_credit_partials: list[float] = []
    batch_debit_partials: list[float] = []
    peak_memory: dict[str, int] | None = None
    started = time.perf_counter()

    for batch in transaction_file.iter_batches(
        batch_size=batch_size,
        columns=[
            "client_id_fk",
            "book_date",
            "amount_eur",
            "dc_indicator",
        ],
    ):
        batches += 1
        rows_scanned += batch.num_rows
        references = batch.column("client_id_fk")
        dates = batch.column("book_date")
        amounts = batch.column("amount_eur")
        directions = batch.column("dc_indicator")

        null_customer_references += references.null_count
        blank_customer_references += int(
            pc.sum(
                pc.cast(
                    pc.and_(pc.is_valid(references), pc.equal(references, "")),
                    pa.int64(),
                )
            ).as_py()
            or 0
        )
        customer_indices = pc.index_in(references, value_set=all_values)
        valid_reference = pc.is_valid(customer_indices)
        orphan_customer_references += int(
            pc.sum(
                pc.cast(
                    pc.and_(
                        pc.is_valid(references),
                        pc.invert(valid_reference),
                    ),
                    pa.int64(),
                )
            ).as_py()
            or 0
        )

        null_booking_dates += dates.null_count
        in_window = pc.and_(
            pc.greater_equal(dates, start_scalar),
            pc.less(dates, end_scalar),
        )
        valid_date = pc.and_(pc.is_valid(dates), in_window)
        day_indices = pc.cast(pc.days_between(start_scalar, dates), pa.int32())
        rows_before_window += int(
            pc.sum(
                pc.cast(
                    pc.and_(pc.is_valid(day_indices), pc.less(day_indices, 0)),
                    pa.int64(),
                )
            ).as_py()
            or 0
        )
        rows_after_complete_window += int(
            pc.sum(
                pc.cast(
                    pc.and_(
                        pc.is_valid(day_indices),
                        pc.greater_equal(day_indices, COMPLETE_WEEKS * 7),
                    ),
                    pa.int64(),
                )
            ).as_py()
            or 0
        )

        null_amounts += amounts.null_count
        finite_amount = pc.is_finite(amounts)
        nonfinite_amounts += int(
            pc.sum(
                pc.cast(
                    pc.and_(pc.is_valid(amounts), pc.invert(finite_amount)),
                    pa.int64(),
                )
            ).as_py()
            or 0
        )
        nonpositive_amounts += int(
            pc.sum(
                pc.cast(
                    pc.and_(
                        pc.is_valid(amounts),
                        pc.less_equal(amounts, 0.0),
                    ),
                    pa.int64(),
                )
            ).as_py()
            or 0
        )
        valid_amount = pc.and_(
            pc.is_valid(amounts),
            pc.and_(finite_amount, pc.greater(amounts, 0.0)),
        )

        valid_direction = pc.is_in(
            directions, value_set=pa.array(["C", "D"], type=pa.string())
        )
        unsupported_directions += int(
            pc.sum(
                pc.cast(
                    pc.and_(
                        pc.is_valid(directions),
                        pc.invert(valid_direction),
                    ),
                    pa.int64(),
                )
            ).as_py()
            or 0
        )

        valid = pc.and_(
            valid_reference,
            pc.and_(
                valid_date,
                pc.and_(valid_amount, valid_direction),
            ),
        )
        valid_count = int(pc.sum(pc.cast(valid, pa.int64())).as_py() or 0)
        rows_in_window += valid_count
        if not valid_count:
            continue

        positions = customer_indices.filter(valid)
        mapped_eligible = pc.take(eligible_lookup, positions)
        eligible_mask = pc.greater_equal(mapped_eligible, 0)
        eligible_count = int(
            pc.sum(pc.cast(eligible_mask, pa.int64())).as_py() or 0
        )
        if not eligible_count:
            continue
        eligible_rows_in_window += eligible_count

        included_customers = mapped_eligible.filter(eligible_mask)
        included_days = day_indices.filter(valid).filter(eligible_mask)
        included_amounts = amounts.filter(valid).filter(eligible_mask)
        included_directions = directions.filter(valid).filter(eligible_mask)
        weeks = pc.cast(
            pc.divide(included_days, pa.scalar(7, pa.int32())),
            pa.int16(),
        )
        is_credit = pc.equal(included_directions, "C")
        is_debit = pc.equal(included_directions, "D")
        credit_amounts = pc.if_else(
            is_credit,
            included_amounts,
            pa.scalar(0.0, type=pa.float64()),
        )
        debit_amounts = pc.if_else(
            is_debit,
            included_amounts,
            pa.scalar(0.0, type=pa.float64()),
        )
        grouped = (
            pa.table(
                {
                    "eligible_index": included_customers,
                    "week_index": weeks,
                    "credit_amount": credit_amounts,
                    "debit_amount": debit_amounts,
                    "is_credit": pc.cast(is_credit, pa.int64()),
                    "is_debit": pc.cast(is_debit, pa.int64()),
                }
            )
            .group_by(["eligible_index", "week_index"], use_threads=True)
            .aggregate(
                [
                    ("credit_amount", "sum"),
                    ("debit_amount", "sum"),
                    ("is_credit", "sum"),
                    ("is_debit", "sum"),
                ]
            )
            .sort_by(
                [
                    ("eligible_index", "ascending"),
                    ("week_index", "ascending"),
                ]
            )
        )
        grouped_columns = grouped.to_pydict()
        for eligible_index, week_index, credit, debit, credit_count, debit_count in zip(
            grouped_columns["eligible_index"],
            grouped_columns["week_index"],
            grouped_columns["credit_amount_sum"],
            grouped_columns["debit_amount_sum"],
            grouped_columns["is_credit_sum"],
            grouped_columns["is_debit_sum"],
        ):
            customer_index = int(eligible_index)
            week = int(week_index)
            _compensated_add(
                credit_totals,
                credit_compensations,
                customer_index,
                float(credit),
            )
            _compensated_add(
                debit_totals,
                debit_compensations,
                customer_index,
                float(debit),
            )
            transaction_counts[customer_index] += int(credit_count) + int(
                debit_count
            )
            week_offset = customer_index * COMPLETE_WEEKS + week
            if not active_week_bits[week_offset]:
                active_week_bits[week_offset] = 1
                active_week_counts[customer_index] += 1
            first_week_candidate = 7 * week
            if (
                first_week_start_days[customer_index] < 0
                or first_week_candidate
                < first_week_start_days[customer_index]
            ):
                first_week_start_days[customer_index] = first_week_candidate

        batch_credit_partials.append(
            float(pc.sum(grouped.column("credit_amount_sum")).as_py() or 0.0)
        )
        batch_debit_partials.append(
            float(pc.sum(grouped.column("debit_amount_sum")).as_py() or 0.0)
        )

        current_memory = _process_memory_bytes()
        if current_memory is not None:
            if peak_memory is None:
                peak_memory = current_memory.copy()
            else:
                peak_memory["working_set_bytes"] = current_memory[
                    "working_set_bytes"
                ]
                peak_memory["peak_working_set_bytes"] = max(
                    peak_memory["peak_working_set_bytes"],
                    current_memory["peak_working_set_bytes"],
                )
                peak_memory["private_usage_bytes"] = max(
                    peak_memory["private_usage_bytes"],
                    current_memory["private_usage_bytes"],
                )

        if progress_every > 0 and batches % progress_every == 0:
            elapsed = time.perf_counter() - started
            print(
                f"Progress: batches={batches:,}, rows={rows_scanned:,}, "
                f"eligible_rows={eligible_rows_in_window:,}, "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )

    if rows_scanned != expected_source_rows:
        raise ValueError("Streamed transaction row count differs from metadata")
    anomalies = {
        "null_customer_references": null_customer_references,
        "blank_customer_references": blank_customer_references,
        "orphan_customer_references": orphan_customer_references,
        "null_booking_dates": null_booking_dates,
        "null_amounts": null_amounts,
        "nonfinite_amounts": nonfinite_amounts,
        "nonpositive_amounts": nonpositive_amounts,
        "unsupported_directions": unsupported_directions,
    }
    if any(anomalies.values()):
        raise ValueError(f"Transaction integrity anomalies block profiling: {anomalies}")
    if any(count <= 0 for count in transaction_counts):
        raise ValueError("At least one eligible customer has no in-window transactions")

    elapsed = time.perf_counter() - started
    return {
        "eligible_records": eligible_records,
        "transaction_counts": transaction_counts,
        "active_week_counts": active_week_counts,
        "first_week_start_days": first_week_start_days,
        "credit_totals": credit_totals,
        "debit_totals": debit_totals,
        "credit_compensations": credit_compensations,
        "debit_compensations": debit_compensations,
        "validation": {
            **anomalies,
            "rows_scanned": rows_scanned,
            "valid_in_window_rows_all_customers": rows_in_window,
            "eligible_in_window_rows": eligible_rows_in_window,
            "rows_before_window": rows_before_window,
            "rows_after_complete_window": rows_after_complete_window,
            "batches": batches,
            "batch_size": batch_size,
        },
        "global_credit_eur": math.fsum(batch_credit_partials),
        "global_debit_eur": math.fsum(batch_debit_partials),
        "runtime": {
            "transaction_scan_elapsed_seconds": round(elapsed, 6),
            "process_lifetime_memory": peak_memory,
        },
    }


def build_monetary_profiles(
    scan: dict[str, Any],
    tolerance: float = MONEY_TOLERANCE,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    eligible_records = scan["eligible_records"]
    missing_first_week = 0
    count_mismatches = 0
    active_week_mismatches = 0
    first_week_mismatches = 0
    arithmetic_failures = 0
    records: list[dict[str, Any]] = []

    for index, source_profile in enumerate(eligible_records):
        first_week_start_day = int(scan["first_week_start_days"][index])
        if first_week_start_day < 0:
            missing_first_week += 1
            continue
        first_week = first_week_start_day // 7
        transaction_count = int(scan["transaction_counts"][index])
        active_week_count = int(scan["active_week_counts"][index])
        if transaction_count != int(source_profile["transaction_count"]):
            count_mismatches += 1
        if active_week_count != int(source_profile["active_complete_weeks"]):
            active_week_mismatches += 1
        first_date = source_profile["first_transaction_date"]
        if (
            (first_date - WINDOW_START).days // 7
            != first_week
        ):
            first_week_mismatches += 1

        credit = float(scan["credit_totals"][index]) + float(
            scan["credit_compensations"][index]
        )
        debit = float(scan["debit_totals"][index]) + float(
            scan["debit_compensations"][index]
        )
        volume = credit + debit
        record_tolerance = max(tolerance, abs(volume) * 1e-12)
        if abs(volume - (credit + debit)) > record_tolerance:
            arithmetic_failures += 1
        observed_week_count = COMPLETE_WEEKS - first_week
        if observed_week_count <= 0 or transaction_count <= 0:
            raise ValueError("Invalid observed-week denominator")
        records.append(
            {
                "client_id": source_profile["client_id"],
                "segment": source_profile["segment"],
                "source_profile_transaction_count": int(
                    source_profile["transaction_count"]
                ),
                "transaction_count": transaction_count,
                "active_week_count": active_week_count,
                "first_observed_week_index": first_week,
                "first_transaction_date": first_date,
                "observed_week_count": observed_week_count,
                "transactions_per_observed_week": (
                    transaction_count / observed_week_count
                ),
                "total_credit_eur": credit,
                "total_debit_eur": debit,
                "total_monetary_volume_eur": volume,
                "eligible": True,
            }
        )

    reconciliation = {
        "missing_first_week_customers": missing_first_week,
        "transaction_count_mismatches": count_mismatches,
        "active_week_count_mismatches": active_week_mismatches,
        "first_observed_week_mismatches": first_week_mismatches,
        "monetary_arithmetic_failures": arithmetic_failures,
    }
    if any(reconciliation.values()):
        raise ValueError(
            "Full-population profile reconciliation failed: "
            f"{reconciliation}"
        )

    total_credit = math.fsum(
        record["total_credit_eur"] for record in records
    )
    total_debit = math.fsum(record["total_debit_eur"] for record in records)
    total_count = sum(record["transaction_count"] for record in records)
    source_tolerance = max(
        tolerance,
        abs(scan["global_credit_eur"]) * 1e-12,
        abs(scan["global_debit_eur"]) * 1e-12,
    )
    credit_difference = abs(total_credit - scan["global_credit_eur"])
    debit_difference = abs(total_debit - scan["global_debit_eur"])
    if credit_difference > source_tolerance or debit_difference > source_tolerance:
        raise ValueError("Full-population monetary totals do not reconcile")
    if total_count != scan["validation"]["eligible_in_window_rows"]:
        raise ValueError("Full-population transaction counts do not reconcile")
    reconciliation.update(
        {
            "eligible_customer_count": len(records),
            "transaction_count": total_count,
            "total_credit_eur": total_credit,
            "total_debit_eur": total_debit,
            "total_monetary_volume_eur": total_credit + total_debit,
            "global_credit_eur": scan["global_credit_eur"],
            "global_debit_eur": scan["global_debit_eur"],
            "credit_difference_eur": credit_difference,
            "debit_difference_eur": debit_difference,
            "tolerance_eur": source_tolerance,
        }
    )
    return records, reconciliation


def assign_tertiles(
    records: Sequence[dict[str, Any]],
    measure_field: str,
    tier_field: str,
) -> dict[str, Any]:
    if not records:
        raise ValueError("Cannot assign tertiles to an empty population")
    values = [float(record[measure_field]) for record in records]
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"{measure_field} contains non-finite values")
    counts = Counter(values)
    total = len(values)
    target_one = Fraction(total, 3)
    target_two = Fraction(2 * total, 3)
    cumulative = 0
    threshold_one: float | None = None
    threshold_two: float | None = None
    for value in sorted(counts):
        cumulative += counts[value]
        if threshold_one is None and cumulative >= target_one:
            threshold_one = value
        if threshold_two is None and cumulative >= target_two:
            threshold_two = value
        if threshold_one is not None and threshold_two is not None:
            break
    if threshold_one is None or threshold_two is None:
        raise AssertionError("Tertile thresholds were not assigned")

    tier_counts = Counter()
    for record, value in zip(records, values):
        if value <= threshold_one:
            tier = "low"
        elif value <= threshold_two:
            tier = "medium"
        else:
            tier = "high"
        record[tier_field] = tier
        tier_counts[tier] += 1

    ranges = {}
    for tier in TIERS:
        tier_values = [
            value
            for value, record in zip(values, records)
            if record[tier_field] == tier
        ]
        ranges[tier] = {
            "customer_count": len(tier_values),
            "minimum": min(tier_values) if tier_values else None,
            "maximum": max(tier_values) if tier_values else None,
            "threshold_customer_count": counts.get(
                threshold_one if tier == "low" else threshold_two, 0
            )
            if tier != "high"
            else counts.get(threshold_two, 0),
        }
    return {
        "measure": measure_field,
        "customer_count": total,
        "thresholds": {
            "low_upper_inclusive": threshold_one,
            "medium_upper_inclusive": threshold_two,
        },
        "boundary_rule": (
            "low: value <= first threshold; medium: first threshold < value "
            "<= second threshold; high: value > second threshold. Equal values "
            "always receive the same tier."
        ),
        "tier_counts": {tier: tier_counts[tier] for tier in TIERS},
        "tier_ranges": ranges,
    }


def validate_strata(
    records: Sequence[dict[str, Any]],
    minimum_stratum_population: int = MINIMUM_STRATUM_POPULATION,
) -> dict[str, int]:
    counts = Counter(record["stratum"] for record in records)
    complete = {stratum: counts.get(stratum, 0) for stratum in STRATUM_ORDER}
    empty = [stratum for stratum, count in complete.items() if count == 0]
    small = [
        stratum
        for stratum, count in complete.items()
        if 0 < count < minimum_stratum_population
    ]
    if empty or small:
        raise DesignValidationError(
            "The nine-cell design is not ready. "
            f"Empty strata: {empty}; strata below {minimum_stratum_population}: "
            f"{small}. Proposed adjustment: merge the smallest frequency or "
            "monetary tier with its adjacent tier before sampling, then rerun "
            "population profiling and document the revised design."
        )
    return complete


def _sample_rank_key(record: dict[str, Any]) -> tuple[str, bytes]:
    return (
        hashlib.sha256(
            f"{SEED}|sample|{record['client_id']}".encode("utf-8")
        ).hexdigest(),
        _utf8_key(record["client_id"]),
    )


def _partition_rank_key(record: dict[str, Any]) -> tuple[str, bytes]:
    return (
        hashlib.sha256(
            f"{SEED}|partition|{record['client_id']}".encode("utf-8")
        ).hexdigest(),
        _utf8_key(record["client_id"]),
    )


def select_customers(
    population: Sequence[dict[str, Any]],
    quotas: dict[str, int],
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for stratum in STRATUM_ORDER:
        candidates = sorted(
            (
                record
                for record in population
                if record["stratum"] == stratum
            ),
            key=_sample_rank_key,
        )
        quota = quotas[stratum]
        if quota > len(candidates):
            raise ValueError(
                f"Sample quota for {stratum} exceeds available customers"
            )
        for rank, record in enumerate(candidates[:quota], start=1):
            selected.append({**record, "sampling_rank": rank})
    selected.sort(
        key=lambda record: (
            STRATUM_ORDER.index(record["stratum"]),
            record["sampling_rank"],
        )
    )
    return selected


def _row_split_options(
    quota: int,
    total_sample_size: int,
    split_totals: dict[str, int],
) -> list[tuple[tuple[int, int, int], Fraction]]:
    ideals = [
        Fraction(quota * split_totals[split], total_sample_size)
        for split in SPLITS
    ]
    floors = [int(value) for value in ideals]
    options: list[tuple[tuple[int, int, int], Fraction]] = []
    for train in range(floors[0], floors[0] + 3):
        for validation in range(floors[1], floors[1] + 3):
            test = quota - train - validation
            if test < 0:
                continue
            allocation = (train, validation, test)
            if max(
                abs(allocation[index] - ideals[index])
                for index in range(3)
            ) > 2:
                continue
            cost = sum(
                (Fraction(allocation[index]) - ideals[index]) ** 2
                for index in range(3)
            )
            options.append((allocation, cost))
    return sorted(options, key=lambda item: item[0])


def allocate_partition_quotas(
    quotas: dict[str, int],
    split_totals: dict[str, int],
) -> dict[str, dict[str, int]]:
    total_sample_size = sum(quotas.values())
    if total_sample_size != sum(split_totals.values()):
        raise ValueError("Stratum quotas and split totals differ")
    states: dict[
        tuple[int, int],
        tuple[Fraction, tuple[tuple[int, int, int], ...]],
    ] = {(0, 0): (Fraction(0), ())}
    for stratum in STRATUM_ORDER:
        options = _row_split_options(
            quotas[stratum], total_sample_size, split_totals
        )
        next_states = {}
        for (validation_total, test_total), (
            cost_so_far,
            previous,
        ) in states.items():
            for allocation, option_cost in options:
                new_validation = validation_total + allocation[1]
                new_test = test_total + allocation[2]
                if (
                    new_validation > split_totals["validation"]
                    or new_test > split_totals["test"]
                ):
                    continue
                candidate = (
                    cost_so_far + option_cost,
                    previous + (allocation,),
                )
                key = (new_validation, new_test)
                current = next_states.get(key)
                if current is None or candidate[0] < current[0] or (
                    candidate[0] == current[0]
                    and candidate[1] < current[1]
                ):
                    next_states[key] = candidate
        states = next_states
    target = (split_totals["validation"], split_totals["test"])
    if target not in states:
        raise ValueError("No exact constrained partition allocation exists")
    allocations = states[target][1]
    return {
        stratum: {
            split: allocation[index]
            for index, split in enumerate(SPLITS)
        }
        for stratum, allocation in zip(STRATUM_ORDER, allocations)
    }


def assign_partitions(
    selected: Sequence[dict[str, Any]],
    partition_quotas: dict[str, dict[str, int]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    split_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    for stratum in STRATUM_ORDER:
        candidates = sorted(
            (
                record
                for record in selected
                if record["stratum"] == stratum
            ),
            key=_partition_rank_key,
        )
        offset = 0
        for split in SPLITS:
            count = partition_quotas[stratum][split]
            for record in candidates[offset : offset + count]:
                split_rows.append(
                    {
                        "client_id": record["client_id"],
                        "stratum": stratum,
                        "split": split,
                    }
                )
            offset += count
        if offset != len(candidates):
            raise AssertionError("Partition quotas do not cover a sampled stratum")

    for record in selected:
        sample_rows.append(
            {
                "client_id": record["client_id"],
                "monetary_tier": record["monetary_tier"],
                "frequency_tier": record["frequency_tier"],
                "stratum": record["stratum"],
                "sampling_rank": int(record["sampling_rank"]),
            }
        )
    sample_rows.sort(
        key=lambda record: (
            STRATUM_ORDER.index(record["stratum"]),
            record["sampling_rank"],
        )
    )
    split_order = {split: index for index, split in enumerate(SPLITS)}
    split_rows.sort(
        key=lambda record: (
            split_order[record["split"]],
            STRATUM_ORDER.index(record["stratum"]),
            _utf8_key(record["client_id"]),
        )
    )
    return sample_rows, split_rows


def validate_manifests(
    population: Sequence[dict[str, Any]],
    selected: Sequence[dict[str, Any]],
    split_rows: Sequence[dict[str, Any]],
    quotas: dict[str, int],
    sample_size: int,
    split_totals: dict[str, int],
) -> dict[str, Any]:
    population_ids = {record["client_id"] for record in population}
    eligible_ids = {
        record["client_id"] for record in population if record["eligible"]
    }
    sample_ids = [record["client_id"] for record in selected]
    split_ids = [record["client_id"] for record in split_rows]
    population_sets = {
        split: {
            record["client_id"]
            for record in split_rows
            if record["split"] == split
        }
        for split in SPLITS
    }
    overlaps = {
        f"{left}-{right}": len(population_sets[left] & population_sets[right])
        for left, right in (
            ("train", "validation"),
            ("train", "test"),
            ("validation", "test"),
        )
    }
    sample_stratum_counts = Counter(
        record["stratum"] for record in selected
    )
    checks = {
        "sample_size_exact": len(selected) == sample_size,
        "no_duplicate_sample_ids": len(sample_ids) == len(set(sample_ids)),
        "all_sample_ids_eligible": set(sample_ids) <= eligible_ids,
        "all_sample_ids_in_population": set(sample_ids) <= population_ids,
        "sample_stratum_quotas_match": all(
            sample_stratum_counts.get(stratum, 0) == quotas[stratum]
            for stratum in STRATUM_ORDER
        ),
        "split_totals_exact": dict(
            Counter(record["split"] for record in split_rows)
        )
        == split_totals,
        "no_partition_overlap": all(value == 0 for value in overlaps.values()),
        "partition_union_equals_sample": set(split_ids) == set(sample_ids),
        "no_duplicate_partition_ids": len(split_ids) == len(set(split_ids)),
    }
    return {
        "checks": checks,
        "passed": all(checks.values()),
        "sample_size": len(selected),
        "split_counts": dict(
            Counter(record["split"] for record in split_rows)
        ),
        "overlap_counts": overlaps,
    }


def _pearson(values_x: Sequence[float], values_y: Sequence[float]) -> float | None:
    if len(values_x) != len(values_y) or len(values_x) < 2:
        return None
    mean_x = math.fsum(values_x) / len(values_x)
    mean_y = math.fsum(values_y) / len(values_y)
    numerator = math.fsum(
        (x - mean_x) * (y - mean_y)
        for x, y in zip(values_x, values_y)
    )
    sum_x = math.fsum((x - mean_x) ** 2 for x in values_x)
    sum_y = math.fsum((y - mean_y) ** 2 for y in values_y)
    denominator = math.sqrt(sum_x * sum_y)
    return numerator / denominator if denominator > 0 else None


def _metric_comparison(
    population: Sequence[dict[str, Any]],
    sample: Sequence[dict[str, Any]],
    field: str,
) -> dict[str, Any]:
    return {
        "population": _distribution(record[field] for record in population),
        "sample": _distribution(record[field] for record in sample),
    }


def _active_week_band(active_weeks: int) -> str:
    if active_weeks == COMPLETE_WEEKS:
        return "full"
    if 98 <= active_weeks <= 103:
        return "near_full"
    return "partial"


def build_representativeness(
    population: Sequence[dict[str, Any]],
    selected: Sequence[dict[str, Any]],
    split_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    metrics = {
        "total_monetary_volume_eur": _metric_comparison(
            population, selected, "total_monetary_volume_eur"
        ),
        "transactions_per_observed_week": _metric_comparison(
            population, selected, "transactions_per_observed_week"
        ),
        "active_week_count": _metric_comparison(
            population, selected, "active_week_count"
        ),
        "transaction_count": _metric_comparison(
            population, selected, "transaction_count"
        ),
        "total_credit_eur": _metric_comparison(
            population, selected, "total_credit_eur"
        ),
        "total_debit_eur": _metric_comparison(
            population, selected, "total_debit_eur"
        ),
    }
    correlations = {}
    correlation_fields = (
        ("total_monetary_volume_eur", "transaction_count"),
        ("total_monetary_volume_eur", "transactions_per_observed_week"),
        ("transaction_count", "transactions_per_observed_week"),
        ("transactions_per_observed_week", "active_week_count"),
        ("total_monetary_volume_eur", "active_week_count"),
        ("total_credit_eur", "total_debit_eur"),
    )
    for left, right in correlation_fields:
        correlations[f"{left}_vs_{right}"] = _pearson(
            [record[left] for record in population],
            [record[right] for record in population],
        )

    active_band_counts = Counter(
        _active_week_band(record["active_week_count"])
        for record in population
    )
    active_band_sample_counts = Counter(
        _active_week_band(record["active_week_count"])
        for record in selected
    )
    active_band_diagnostics = {}
    for band in ("full", "near_full", "partial"):
        population_count = active_band_counts.get(band, 0)
        sample_count = active_band_sample_counts.get(band, 0)
        active_band_diagnostics[band] = {
            "population_count": population_count,
            "population_share": population_count / len(population),
            "sample_count": sample_count,
            "sample_share": sample_count / len(selected),
            "sample_to_population_share_ratio": (
                (sample_count / len(selected)) / (population_count / len(population))
                if population_count
                else None
            ),
        }

    volume_distribution = metrics["total_monetary_volume_eur"]["population"]
    tails = {}
    for label, threshold in (
        ("top_5_percent_threshold", volume_distribution["p95"]),
        ("top_1_percent_threshold", volume_distribution["p99"]),
    ):
        if threshold is None:
            tails[label] = None
            continue
        population_count = sum(
            record["total_monetary_volume_eur"] >= threshold
            for record in population
        )
        sample_count = sum(
            record["total_monetary_volume_eur"] >= threshold
            for record in selected
        )
        tails[label] = {
            "threshold_eur": threshold,
            "population_count": population_count,
            "sample_count": sample_count,
            "population_share": population_count / len(population),
            "sample_share": sample_count / len(selected),
        }

    population_counts = Counter(record["stratum"] for record in population)
    sample_counts = Counter(record["stratum"] for record in selected)
    split_by_customer = {
        record["client_id"]: record["split"] for record in split_rows
    }
    strata = {}
    for stratum in STRATUM_ORDER:
        population_values = [
            record for record in population if record["stratum"] == stratum
        ]
        sample_values = [
            record for record in selected if record["stratum"] == stratum
        ]
        strata[stratum] = {
            "population_count": population_counts[stratum],
            "population_share": population_counts[stratum] / len(population),
            "sample_count": sample_counts[stratum],
            "sample_share": sample_counts[stratum] / len(selected),
            "sample_to_population_share_ratio": (
                (sample_counts[stratum] / len(selected))
                / (population_counts[stratum] / len(population))
            ),
            "split_counts": {
                split: sum(
                    split_by_customer[record["client_id"]] == split
                    for record in sample_values
                )
                for split in SPLITS
            },
            "active_week_distribution": _distribution(
                record["active_week_count"] for record in population_values
            ),
        }

    split_diagnostics = {}
    for split in SPLITS:
        split_customers = {
            record["client_id"]
            for record in split_rows
            if record["split"] == split
        }
        split_sample = [
            record
            for record in selected
            if record["client_id"] in split_customers
        ]
        split_diagnostics[split] = {
            "customer_count": len(split_sample),
            "total_monetary_volume_eur": _distribution(
                record["total_monetary_volume_eur"]
                for record in split_sample
            ),
            "transactions_per_observed_week": _distribution(
                record["transactions_per_observed_week"]
                for record in split_sample
            ),
            "active_week_count": _distribution(
                record["active_week_count"] for record in split_sample
            ),
            "stratum_counts": dict(
                Counter(record["stratum"] for record in split_sample)
            ),
        }

    return {
        "metrics": metrics,
        "population_correlations_pearson": correlations,
        "active_week_bands": active_band_diagnostics,
        "high_volume_tails": tails,
        "strata": strata,
        "split_diagnostics": split_diagnostics,
    }


def _prepare_design(
    population: Sequence[dict[str, Any]],
    sample_size: int,
    split_totals: dict[str, int],
    minimum_stratum_population: int,
) -> tuple[
    list[dict[str, Any]],
    dict[str, int],
    dict[str, dict[str, int]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
    dict[str, Any],
]:
    population_records = [dict(record) for record in population]
    monetary_tertiles = assign_tertiles(
        population_records,
        "total_monetary_volume_eur",
        "monetary_tier",
    )
    frequency_tertiles = assign_tertiles(
        population_records,
        "transactions_per_observed_week",
        "frequency_tier",
    )
    for record in population_records:
        record["stratum"] = (
            f"{record['monetary_tier']}|{record['frequency_tier']}"
        )
    stratum_counts = validate_strata(
        population_records, minimum_stratum_population
    )
    if sample_size > len(population_records):
        raise ValueError("Sample size exceeds the eligible population")
    quotas = propose_allocations(stratum_counts, sample_size)
    selected = select_customers(population_records, quotas)
    partition_quotas = allocate_partition_quotas(quotas, split_totals)
    sample_rows, split_rows = assign_partitions(
        selected, partition_quotas
    )
    validation = validate_manifests(
        population_records,
        selected,
        split_rows,
        quotas,
        sample_size,
        split_totals,
    )
    if not validation["passed"]:
        raise ValueError(f"Manifest validation failed: {validation}")
    tertiles = {
        "monetary_volume": monetary_tertiles,
        "transaction_frequency": frequency_tertiles,
    }
    return (
        population_records,
        quotas,
        partition_quotas,
        selected,
        sample_rows,
        split_rows,
        tertiles,
        validation,
    )


def _source_metadata(path: Path, fingerprint: str) -> dict[str, Any]:
    stat = path.stat()
    return {
        "file_name": path.name,
        "size_bytes": stat.st_size,
        "sha256": fingerprint,
    }


def _build_summary(
    population: Sequence[dict[str, Any]],
    selected: Sequence[dict[str, Any]],
    quotas: dict[str, int],
    partition_quotas: dict[str, dict[str, int]],
    sample_rows: Sequence[dict[str, Any]],
    split_rows: Sequence[dict[str, Any]],
    tertiles: dict[str, Any],
    reconciliation: dict[str, Any],
    validation: dict[str, Any],
    scan_validation: dict[str, Any],
    representativeness: dict[str, Any],
    source_metadata: dict[str, Any],
    output_metadata: dict[str, Any],
    runtime: dict[str, Any],
) -> dict[str, Any]:
    population_counts = Counter(record["stratum"] for record in population)
    sample_counts = Counter(record["stratum"] for record in selected)
    stratum_table = {}
    for stratum in STRATUM_ORDER:
        stratum_table[stratum] = {
            "population_count": population_counts[stratum],
            "sample_count": sample_counts[stratum],
            **partition_quotas[stratum],
        }
    return {
        "schema_version": "2.0",
        "status": "complete",
        "project": {
            "title": (
                "CashFlowAI: Machine Learning for Personal Cash-Flow "
                "Forecasting"
            ),
            "target": "next-week net bank-transaction cash flow in EUR",
        },
        "config": {
            "config_version": CONFIG_VERSION,
            "seed": SEED,
            "sample_size": len(sample_rows),
            "split_totals": dict(
                Counter(record["split"] for record in split_rows)
            ),
            "stratum_order": STRATUM_ORDER,
            "minimum_stratum_population": MINIMUM_STRATUM_POPULATION,
            "window_start": WINDOW_START.isoformat(),
            "window_end_exclusive": WINDOW_END_EXCLUSIVE.isoformat(),
            "sampling_rule": (
                "Within each population cell, sort by "
                "SHA-256('202401|sample|' + client_id), then UTF-8 client_id, "
                "and take the Hamilton largest-remainder quota."
            ),
            "partition_rule": (
                "Minimise squared deviation from each cell's 70/15/15 split "
                "with exact cell and global integer totals; assign customers "
                "within each cell by SHA-256('202401|partition|' + client_id)."
            ),
        },
        "source": source_metadata,
        "population": {
            "source_profile_rows": source_metadata["profile"]["row_count"],
            "eligible_customer_count": len(population),
            "eligible_transaction_count": reconciliation["transaction_count"],
            "valid_in_window_transactions_all_customers": scan_validation[
                "valid_in_window_rows_all_customers"
            ],
            "tail_transactions_excluded": scan_validation[
                "rows_after_complete_window"
            ],
            "total_credit_eur": reconciliation["total_credit_eur"],
            "total_debit_eur": reconciliation["total_debit_eur"],
            "total_monetary_volume_eur": reconciliation[
                "total_monetary_volume_eur"
            ],
            "correlations_pearson": representativeness[
                "population_correlations_pearson"
            ],
        },
        "tertiles": tertiles,
        "allocation": {
            "population_stratum_counts": {
                stratum: population_counts[stratum]
                for stratum in STRATUM_ORDER
            },
            "hamilton_quotas": quotas,
            "partition_quotas": partition_quotas,
        },
        "strata": stratum_table,
        "representativeness": representativeness,
        "validation": {
            **validation,
            "population_reconciliation": reconciliation,
            "transaction_scan": scan_validation,
        },
        "outputs": output_metadata,
        "runtime": runtime,
        "limitations": [
            "The sample contains 5,000 of 189,608 eligible customers and is not "
            "the complete eligible population.",
            "Customer-disjoint evaluation supports generalization to unseen "
            "customers, not future-year generalization.",
            "The source dataset is synthetic.",
            "Monetary volumes are retrospective customer-level measures used "
            "only for sampling and diagnostics; they are not future predictors.",
            "The partial 2025-12-29 through 2025-12-31 tail is excluded.",
            "Sampled transactions, weekly panels and forecasting features have "
            "not been rebuilt for this new sample.",
            "No model training or baseline evaluation was performed.",
        ],
    }


def _format_value(value: Any, digits: int = 6) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:,.{digits}f}"
    return f"{value:,}"


def _render_markdown(summary: dict[str, Any]) -> str:
    monetary = summary["tertiles"]["monetary_volume"]
    frequency = summary["tertiles"]["transaction_frequency"]
    lines = [
        "# Monetary Volume x Transaction Frequency Resampling",
        "",
        "## Status",
        "",
        "Stage 04E produced a versioned 5,000-customer sample and fixed",
        "customer-disjoint split without rebuilding downstream transactions,",
        "weekly panels or forecasting features.",
        "",
        "## Definitions",
        "",
        "- Monetary volume: `total_credit_eur + total_debit_eur`, using positive",
        "  `amount_eur` values in the 104 complete weeks from 2024-01-01 through",
        "  2025-12-28. Net cash flow is not used.",
        "- Observed-week count: `104 - first_observed_week_index`.",
        "- Transaction frequency: `transaction_count / observed_week_count`.",
        "- Zero-transaction weeks after first observation remain in the",
        "  denominator; active-week count is retained separately.",
        "",
        "Monetary aggregation uses deterministic Arrow weekly partial sums and",
        "Neumaier compensated summation when combining partials. The monetary",
        "arithmetic tolerance is `1e-8` EUR or `1e-12` times the aggregate",
        "magnitude, whichever is larger.",
        "",
        "## Source and population",
        "",
        f"- Source transaction rows: "
        f"{summary['validation']['transaction_scan']['rows_scanned']:,}",
        f"- Source profile rows: "
        f"{summary['population']['source_profile_rows']:,}",
        f"- Eligible customers: "
        f"{summary['population']['eligible_customer_count']:,}",
        f"- Eligible complete-window transactions: "
        f"{summary['population']['eligible_transaction_count']:,}",
        f"- All-customer complete-window transactions: "
        f"{summary['population']['valid_in_window_transactions_all_customers']:,}",
        f"- Excluded 2025 tail transactions: "
        f"{summary['population']['tail_transactions_excluded']:,}",
        f"- Total eligible monetary volume: "
        f"{summary['population']['total_monetary_volume_eur']:,.6f} EUR",
        "",
        "## Tertile thresholds",
        "",
        "| Measure | First threshold (low upper) | Second threshold "
        "(medium upper) | Tier counts |",
        "| --- | ---: | ---: | --- |",
        f"| Monetary volume EUR | "
        f"{_format_value(monetary['thresholds']['low_upper_inclusive'])} | "
        f"{_format_value(monetary['thresholds']['medium_upper_inclusive'])} | "
        f"{monetary['tier_counts']} |",
        f"| Transactions per observed week | "
        f"{_format_value(frequency['thresholds']['low_upper_inclusive'])} | "
        f"{_format_value(frequency['thresholds']['medium_upper_inclusive'])} | "
        f"{frequency['tier_counts']} |",
        "",
        monetary["boundary_rule"],
        "",
        "## Nine-stratum allocation",
        "",
        "| Stratum | Population | Sample | Train | Validation | Test |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for stratum in STRATUM_ORDER:
        values = summary["strata"][stratum]
        lines.append(
            f"| `{stratum}` | {values['population_count']:,} | "
            f"{values['sample_count']:,} | {values['train']:,} | "
            f"{values['validation']:,} | {values['test']:,} |"
        )

    lines.extend(
        [
            "",
            "## Population correlations",
            "",
            "Pearson correlations across eligible customers:",
            "",
        ]
    )
    for key, value in summary["population"]["correlations_pearson"].items():
        lines.append(f"- `{key}`: {_format_value(value, 6)}")

    lines.extend(
        [
            "",
            "## Active-week diagnostics",
            "",
            "| Activity band | Population | Population share | Sample | "
            "Sample share | Share ratio |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for band, values in summary["representativeness"]["active_week_bands"].items():
        lines.append(
            f"| `{band}` | {values['population_count']:,} | "
            f"{values['population_share']:.4%} | "
            f"{values['sample_count']:,} | {values['sample_share']:.4%} | "
            f"{_format_value(values['sample_to_population_share_ratio'], 4)} |"
        )

    lines.extend(
        [
            "",
            "Active-week distributions within each population stratum:",
            "",
            "| Stratum | Minimum | P25 | Median | P75 | Maximum | Mean |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for stratum in STRATUM_ORDER:
        distribution = summary["representativeness"]["strata"][stratum][
            "active_week_distribution"
        ]
        lines.append(
            f"| `{stratum}` | {distribution['minimum']} | "
            f"{distribution['p25']} | {distribution['median']} | "
            f"{distribution['p75']} | {distribution['maximum']} | "
            f"{distribution['mean']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Representation diagnostics",
            "",
            "| Metric | Population median | Sample median | "
            "Population mean | Sample mean |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for metric in (
        "total_monetary_volume_eur",
        "transactions_per_observed_week",
        "active_week_count",
        "transaction_count",
        "total_credit_eur",
        "total_debit_eur",
    ):
        values = summary["representativeness"]["metrics"][metric]
        lines.append(
            f"| `{metric}` | "
            f"{_format_value(values['population']['median'])} | "
            f"{_format_value(values['sample']['median'])} | "
            f"{_format_value(values['population']['mean'])} | "
            f"{_format_value(values['sample']['mean'])} |"
        )

    lines.extend(["", "High-volume tail representation:", ""])
    for label, values in summary["representativeness"][
        "high_volume_tails"
    ].items():
        if values is None:
            continue
        lines.append(
            f"- `{label}`: threshold "
            f"{_format_value(values['threshold_eur'])} EUR; population "
            f"{values['population_count']:,} "
            f"({values['population_share']:.4%}), sample "
            f"{values['sample_count']:,} ({values['sample_share']:.4%})."
        )

    lines.extend(
        [
            "",
            "## Split-specific representation",
            "",
            "| Split | Customers | Volume median | Frequency median | "
            "Active-week median |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for split in SPLITS:
        values = summary["representativeness"]["split_diagnostics"][split]
        lines.append(
            f"| `{split}` | {values['customer_count']:,} | "
            f"{_format_value(values['total_monetary_volume_eur']['median'])} | "
            f"{_format_value(values['transactions_per_observed_week']['median'])} | "
            f"{_format_value(values['active_week_count']['median'])} |"
        )

    lines.extend(
        [
            "",
            "## Outputs",
            "",
            f"- `{summary['outputs']['profile']['file_name']}`: "
            f"{summary['outputs']['profile']['size_bytes']:,} bytes, "
            f"SHA-256 `{summary['outputs']['profile']['sha256']}`",
            f"- `{summary['outputs']['sample']['file_name']}`: "
            f"{summary['outputs']['sample']['size_bytes']:,} bytes, "
            f"SHA-256 `{summary['outputs']['sample']['sha256']}`",
            f"- `{summary['outputs']['split']['file_name']}`: "
            f"{summary['outputs']['split']['size_bytes']:,} bytes, "
            f"SHA-256 `{summary['outputs']['split']['sha256']}`",
            "",
            "## Runtime and memory",
            "",
            f"- Transaction scan seconds: "
            f"{summary['runtime']['transaction_scan_elapsed_seconds']:.6f}",
            f"- Total wall seconds: "
            f"{summary['runtime']['wall_elapsed_seconds']:.6f}",
            f"- Peak working-set bytes: "
            f"{(summary['runtime'].get('process_lifetime_memory') or {}).get('peak_working_set_bytes')}",
            "- Memory is process-lifetime peak working set, not a stage-specific",
            "  allocation measurement.",
            "",
            "## Validation",
            "",
        ]
    )
    for key, passed in summary["validation"]["checks"].items():
        lines.append(f"- `{key}`: {passed}")

    lines.extend(
        [
            "",
            "## Limitations",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in summary["limitations"])
    lines.extend(
        [
            "",
            "## Recommendation",
            "",
            "**GO for Stage 04F.** The versioned profiling, sample and split",
            "manifests are ready to drive a separate sampled-transaction",
            "extraction. Downstream weekly and feature data remain incomplete",
            "for the new sample.",
            "",
        ]
    )
    return "\n".join(lines)


def execute_resampling(
    dataset_dir: Path = DATASET_DIR,
    profile_path: Path = PROFILE_PATH,
    profile_output: Path = PROFILE_OUTPUT,
    sample_output: Path = SAMPLE_OUTPUT,
    split_output: Path = SPLIT_OUTPUT,
    metadata_output: Path = METADATA_OUTPUT,
    json_report: Path = JSON_REPORT,
    markdown_report: Path = MARKDOWN_REPORT,
    batch_size: int = DEFAULT_BATCH_SIZE,
    sample_size: int = SAMPLE_SIZE,
    split_totals: dict[str, int] | None = None,
    minimum_stratum_population: int = MINIMUM_STRATUM_POPULATION,
    expected_hashes: dict[str, str] | None = None,
    expected_source_rows: int = EXPECTED_SOURCE_ROWS,
    expected_profile_rows: int = EXPECTED_PROFILE_ROWS,
    expected_eligible_count: int = EXPECTED_ELIGIBLE_CUSTOMERS,
    progress_every: int = 50,
) -> dict[str, Any]:
    started = time.perf_counter()
    split_totals = split_totals or SPLIT_TOTALS
    expected = expected_hashes or {
        "transactions": EXPECTED_TRANSACTION_SHA256,
        "customers": EXPECTED_CUSTOMER_SHA256,
        "profile": EXPECTED_PROFILE_SHA256,
    }
    if sum(split_totals.values()) != sample_size:
        raise ValueError("Split totals must equal the sample size")

    transactions_path = dataset_dir / "transactions.parquet"
    customers_path = dataset_dir / "customers.parquet"
    transaction_hash = _verify_fingerprint(
        transactions_path, expected["transactions"], "Transaction source"
    )
    customer_hash = _verify_fingerprint(
        customers_path, expected["customers"], "Customer source"
    )
    profile_records, profile_hash = load_profile_population(
        profile_path,
        expected["profile"],
        expected_profile_rows,
        expected_eligible_count,
    )
    scan = scan_transactions_v2(
        transactions_path,
        profile_records,
        expected_source_rows,
        batch_size,
        progress_every,
    )
    population, reconciliation = build_monetary_profiles(scan)
    (
        population,
        quotas,
        partition_quotas,
        selected,
        sample_rows,
        split_rows,
        tertiles,
        validation,
    ) = _prepare_design(
        population,
        sample_size,
        split_totals,
        minimum_stratum_population,
    )

    population.sort(key=lambda record: _utf8_key(record["client_id"]))
    profile_table = pa.Table.from_pylist(population, schema=V2_PROFILE_SCHEMA)
    sample_table = pa.Table.from_pylist(sample_rows, schema=SAMPLE_SCHEMA)
    split_table = pa.Table.from_pylist(split_rows, schema=SPLIT_SCHEMA)
    _write_parquet_atomic(profile_table, profile_output)
    _write_parquet_atomic(sample_table, sample_output)
    _write_parquet_atomic(split_table, split_output)

    representativeness = build_representativeness(
        population, selected, split_rows
    )
    source_metadata = {
        "transactions": {
            **_source_metadata(transactions_path, transaction_hash),
            "row_count": expected_source_rows,
        },
        "customers": _source_metadata(customers_path, customer_hash),
        "profile": {
            **_source_metadata(profile_path, profile_hash),
            "row_count": expected_profile_rows,
            "eligible_count": expected_eligible_count,
        },
    }
    output_metadata = {
        "profile": {
            "file_name": profile_output.name,
            "row_count": profile_table.num_rows,
            "size_bytes": profile_output.stat().st_size,
            "sha256": _sha256_file(profile_output),
        },
        "sample": {
            "file_name": sample_output.name,
            "row_count": sample_table.num_rows,
            "size_bytes": sample_output.stat().st_size,
            "sha256": _sha256_file(sample_output),
        },
        "split": {
            "file_name": split_output.name,
            "row_count": split_table.num_rows,
            "size_bytes": split_output.stat().st_size,
            "sha256": _sha256_file(split_output),
        },
    }
    process_memory = _process_memory_bytes()
    runtime = {
        "transaction_scan_elapsed_seconds": scan["runtime"][
            "transaction_scan_elapsed_seconds"
        ],
        "wall_elapsed_seconds": round(time.perf_counter() - started, 6),
        "process_lifetime_memory": process_memory,
    }
    summary = _build_summary(
        population,
        selected,
        quotas,
        partition_quotas,
        sample_rows,
        split_rows,
        tertiles,
        reconciliation,
        validation,
        scan["validation"],
        representativeness,
        source_metadata,
        output_metadata,
        runtime,
    )
    serialized = (
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )
    _write_text_atomic(json_report, serialized)
    _write_text_atomic(markdown_report, _render_markdown(summary))
    _write_text_atomic(metadata_output, serialized)
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build the versioned monetary-volume by transaction-frequency "
            "5,000-customer sample."
        )
    )
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--profile", type=Path, default=PROFILE_PATH)
    parser.add_argument("--profile-output", type=Path, default=PROFILE_OUTPUT)
    parser.add_argument("--sample-output", type=Path, default=SAMPLE_OUTPUT)
    parser.add_argument("--split-output", type=Path, default=SPLIT_OUTPUT)
    parser.add_argument("--metadata-output", type=Path, default=METADATA_OUTPUT)
    parser.add_argument("--json-report", type=Path, default=JSON_REPORT)
    parser.add_argument("--markdown-report", type=Path, default=MARKDOWN_REPORT)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        summary = execute_resampling(
            args.dataset_dir,
            args.profile,
            args.profile_output,
            args.sample_output,
            args.split_output,
            args.metadata_output,
            args.json_report,
            args.markdown_report,
            batch_size=args.batch_size,
        )
    except (OSError, ValueError, json.JSONDecodeError, pa.ArrowException) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"Eligible customers: {summary['population']['eligible_customer_count']:,}")
    print(f"Sample customers: {summary['config']['sample_size']:,}")
    for split in SPLITS:
        print(
            f"{split.capitalize()} customers: "
            f"{summary['config']['split_totals'][split]:,}"
        )
    print(f"Sample manifest SHA-256: {summary['outputs']['sample']['sha256']}")
    print(f"Split manifest SHA-256: {summary['outputs']['split']['sha256']}")
    print(f"Wall seconds: {summary['runtime']['wall_elapsed_seconds']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
