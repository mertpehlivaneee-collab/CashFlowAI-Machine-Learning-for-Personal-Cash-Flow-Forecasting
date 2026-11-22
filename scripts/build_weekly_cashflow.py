#!/usr/bin/env python3
"""Build a complete observed customer-week cash-flow panel."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterator, Sequence

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

try:
    from scripts.build_customer_profiles import (
        PROFILE_SCHEMA,
        _process_memory_bytes,
        _sha256_file,
        _utf8_key,
        _write_parquet_atomic,
    )
    from scripts.extract_sampled_transactions import (
        CUSTOMER_OUTPUT_SCHEMA,
        SAMPLE_SCHEMA,
        SPLIT_SCHEMA,
    )
    from scripts.resample_v2 import SAMPLE_SCHEMA as V2_SAMPLE_SCHEMA
except ModuleNotFoundError:
    from build_customer_profiles import (
        PROFILE_SCHEMA,
        _process_memory_bytes,
        _sha256_file,
        _utf8_key,
        _write_parquet_atomic,
    )
    from extract_sampled_transactions import (
        CUSTOMER_OUTPUT_SCHEMA,
        SAMPLE_SCHEMA,
        SPLIT_SCHEMA,
    )
    from resample_v2 import SAMPLE_SCHEMA as V2_SAMPLE_SCHEMA


V2_DIR = Path("data/interim/resampling_v2")
TRANSACTIONS_PATH = V2_DIR / "sampled_transactions.parquet"
CUSTOMERS_PATH = V2_DIR / "sampled_customers.parquet"
SAMPLE_MANIFEST_PATH = V2_DIR / "sample_manifest.parquet"
SPLIT_MANIFEST_PATH = V2_DIR / "split_manifest.parquet"
PROFILE_PATH = V2_DIR / "eligible_customer_profile.parquet"
PANEL_PATH = V2_DIR / "customer_week_panel.parquet"
BUILD_METADATA_PATH = V2_DIR / "weekly_panel_build_metadata.json"
EXPECTED_TRANSACTION_SHA256 = (
    "af57ff6293ebeccd8a176d939e5ecab7a637f069fa6da199d73fe4b181d7a40a"
)
EXPECTED_CUSTOMER_SHA256 = (
    "915dac605617ed7fdb8415419ef24bc39d68df2bf95df543fe2ca0765345a774"
)
EXPECTED_SAMPLE_SHA256 = (
    "5a3ed2e58a1bf5803d552268cc99b420c1ac0e11604c1b4181f0b132d2762b3f"
)
EXPECTED_SPLIT_SHA256 = (
    "428c94f3e560723fccc8f8d4a36f86ee9a0ce5ef0120bfcf7e97851b5b64f7d4"
)
PROFILE_SHA256 = (
    "85576c972b01648ffea1455e6260634a3cc12b2fc3beae09e0a443cb83142d5e"
)

STUDY_START = date(2024, 1, 1)
STUDY_END = date(2025, 12, 28)
WEEK_COUNT = 104
EXPECTED_SAMPLE_SIZE = 5_000
EXPECTED_TRANSACTION_COUNT = 3_122_607
EXPECTED_PANEL_ROWS = 509_855
EXPECTED_PANEL_ROWS_BY_SPLIT = {
    "train": 356_369,
    "validation": 76_609,
    "test": 76_877,
}
EXPECTED_REPEATED_IDS = 19
EXPECTED_REPEATED_ROWS = 49
MONEY_TOLERANCE = 1e-8

TRANSACTION_COLUMNS = (
    "txn_id",
    "client_id_fk",
    "book_date",
    "amount_eur",
    "dc_indicator",
    "txn_type",
    "channel",
    "purpose_code",
)
CANONICAL_SORT_KEYS = (
    "client_id_fk",
    "book_date",
    "txn_id",
    "amount_eur",
    "dc_indicator",
    "txn_type",
    "channel",
    "purpose_code",
)
PANEL_SCHEMA = pa.schema(
    [
        pa.field("client_id", pa.string(), nullable=False),
        pa.field("split", pa.string(), nullable=False),
        pa.field("week_index", pa.int16(), nullable=False),
        pa.field("week_start", pa.date32(), nullable=False),
        pa.field("week_end", pa.date32(), nullable=False),
        pa.field("weekly_credit_eur", pa.float64(), nullable=False),
        pa.field("weekly_debit_eur", pa.float64(), nullable=False),
        pa.field("weekly_net_eur", pa.float64(), nullable=False),
        pa.field("transaction_count", pa.int32(), nullable=False),
        pa.field("credit_transaction_count", pa.int32(), nullable=False),
        pa.field("debit_transaction_count", pa.int32(), nullable=False),
        pa.field("active_day_count", pa.uint8(), nullable=False),
        pa.field("activity_status", pa.string(), nullable=False),
        pa.field("duplicate_txn_id_row_count", pa.int32(), nullable=False),
        pa.field("duplicate_txn_id_group_count", pa.int32(), nullable=False),
        pa.field("has_duplicate_txn_id", pa.bool_(), nullable=False),
    ]
)


def _verify(path: Path, expected: str, label: str) -> str:
    if not path.is_file():
        raise ValueError(f"{label} input not found: {path}")
    actual = _sha256_file(path)
    if actual != expected:
        raise ValueError(
            f"{label} fingerprint mismatch: expected {expected}, got {actual}"
        )
    return actual


def _write_text_atomic(path: Path, text: str) -> None:
    """Publish one UTF-8 text file atomically.

    This protects each file individually. It does not make publication across
    multiple metadata or report files transactional.
    """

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


def _read_context(
    customers_path: Path,
    sample_manifest_path: Path,
    split_manifest_path: Path,
    profile_path: Path,
    expected_sample_size: int,
    expected_profile_rows: int,
    expected_split_counts: dict[str, int],
    expected_sample_schema: pa.Schema = SAMPLE_SCHEMA,
) -> tuple[
    list[str],
    dict[str, str],
    dict[str, Any],
    dict[str, str],
    dict[str, Any],
]:
    sample_file = pq.ParquetFile(sample_manifest_path)
    split_file = pq.ParquetFile(split_manifest_path)
    profile_file = pq.ParquetFile(profile_path)
    customer_file = pq.ParquetFile(customers_path)
    if sample_file.schema_arrow != expected_sample_schema:
        raise ValueError("Sample manifest schema mismatch")
    if split_file.schema_arrow != SPLIT_SCHEMA:
        raise ValueError("Split manifest schema mismatch")
    if customer_file.schema_arrow != CUSTOMER_OUTPUT_SCHEMA:
        raise ValueError("Sampled customer schema mismatch")
    if not {"client_id", "segment", "first_transaction_date", "eligible"} <= set(
        profile_file.schema_arrow.names
    ):
        raise ValueError("Customer profile lacks required fields")

    sample_rows = sample_file.read().to_pylist()
    split_rows = split_file.read().to_pylist()
    customer_rows = customer_file.read().to_pylist()
    sample_ids = [row["client_id"] for row in sample_rows]
    sample_id_set = set(sample_ids)
    split_ids = [row["client_id"] for row in split_rows]
    if len(set(split_ids)) != len(split_ids):
        assignments: dict[str, set[str]] = defaultdict(set)
        for row in split_rows:
            assignments[row["client_id"]].add(row["split"])
        if any(len(values) > 1 for values in assignments.values()):
            raise ValueError(
                "Split manifest contains conflicting customer assignments"
            )
        raise ValueError("Split manifest contains duplicate customer rows")
    if len(split_rows) != expected_sample_size:
        raise ValueError("Split manifest row count mismatch")
    split_by_customer = {row["client_id"]: row["split"] for row in split_rows}
    split_counts = Counter(split_by_customer.values())
    if len(sample_ids) != expected_sample_size:
        raise ValueError("Sample manifest row count mismatch")
    if len(sample_id_set) != expected_sample_size:
        raise ValueError("Sample manifest has duplicate customers")
    if set(split_by_customer) != sample_id_set:
        raise ValueError("Sample and split manifests differ")
    if (
        set(split_counts) - set(expected_split_counts)
        or any(
            split_counts.get(split, 0) != expected
            for split, expected in expected_split_counts.items()
        )
    ):
        raise ValueError(f"Unexpected split totals: {dict(split_counts)}")
    if {row["client_id"] for row in customer_rows} != sample_id_set:
        raise ValueError("Sampled customer table does not match sample manifest")

    profile_table = profile_file.read()
    profile_ids = profile_table.column("client_id").to_pylist()
    if (
        len(profile_ids) != expected_profile_rows
        or len(set(profile_ids)) != expected_profile_rows
    ):
        raise ValueError(
            f"Customer profile must contain {expected_profile_rows:,} unique "
            "customers"
        )
    profile_by_id = {
        row["client_id"]: row
        for row in profile_table.to_pylist()
        if row["client_id"] in sample_id_set
    }
    if len(profile_by_id) != expected_sample_size:
        raise ValueError("Not every sampled customer exists in the profile")
    if any(not row["eligible"] for row in profile_by_id.values()):
        raise ValueError("Sample contains an ineligible customer")
    ordered_ids = sorted(sample_ids, key=_utf8_key)
    return ordered_ids, split_by_customer, profile_by_id, {}, {
        row["client_id"]: row for row in customer_rows
    }


def _validate_transactions(
    transactions: pa.Table,
    known_customer_ids: Sequence[str],
) -> None:
    """Validate all transactions before aggregation."""

    transaction_ids = transactions.column("txn_id")
    customer_ids = transactions.column("client_id_fk")
    booking_dates = transactions.column("book_date")
    amounts = transactions.column("amount_eur")
    directions = transactions.column("dc_indicator")

    for column, label in (
        (transaction_ids, "transaction IDs"),
        (customer_ids, "customer IDs"),
    ):
        if column.null_count:
            raise ValueError(f"Transaction {label} contain nulls")
        if pc.any(pc.equal(column, "")).as_py():
            raise ValueError(f"Transaction {label} contain blank values")

    if booking_dates.null_count:
        raise ValueError("Transaction booking dates contain nulls")
    if amounts.null_count:
        raise ValueError("Transaction amounts contain nulls")
    if directions.null_count:
        raise ValueError("Transaction directions contain nulls")

    invalid_amounts = pc.or_(
        pc.less_equal(amounts, 0.0),
        pc.invert(pc.is_finite(amounts)),
    )
    if pc.any(invalid_amounts).as_py():
        raise ValueError(
            "Transaction amounts must be finite and strictly positive"
        )

    valid_directions = pc.is_in(
        directions, value_set=pa.array(["C", "D"], type=pa.string())
    )
    if pc.any(pc.invert(valid_directions)).as_py():
        raise ValueError("Transaction directions must be C or D")

    known_values = pa.array(
        sorted(known_customer_ids, key=_utf8_key), type=pa.string()
    )
    if pc.any(pc.invert(pc.is_in(customer_ids, value_set=known_values))).as_py():
        raise ValueError("Transactions reference unknown customers")

    booking_date_values = pc.cast(booking_dates, pa.date32())
    outside_window = pc.or_(
        pc.less(
            booking_date_values,
            pa.scalar(STUDY_START, type=pa.date32()),
        ),
        pc.greater(
            booking_date_values,
            pa.scalar(STUDY_END, type=pa.date32()),
        ),
    )
    if pc.any(outside_window).as_py():
        raise ValueError("Transactions contain booking dates outside the study window")


def _duplicate_diagnostics(
    transactions: pa.Table,
    expected_repeated_ids: int,
    expected_repeated_rows: int,
) -> tuple[set[str], dict[str, int]]:
    transaction_ids = transactions.column("txn_id")
    if transaction_ids.null_count:
        raise ValueError("Transaction IDs contain nulls")
    value_counts = pc.value_counts(transaction_ids)
    repeated = value_counts.filter(pc.greater(value_counts.field("counts"), 1))
    repeated_ids = set(repeated.field("values").to_pylist())
    repeated_rows = int(
        pc.sum(
            pc.cast(pc.is_in(transaction_ids, value_set=pa.array(sorted(repeated_ids))), pa.int64())
        ).as_py()
        or 0
    )
    if (
        len(repeated_ids) != expected_repeated_ids
        or repeated_rows != expected_repeated_rows
    ):
        raise ValueError(
            "Repeated-ID diagnostics differ from the reviewed contract: "
            f"ids={len(repeated_ids)}, rows={repeated_rows}"
        )

    repeated_table = transactions.filter(
        pc.is_in(transaction_ids, value_set=pa.array(sorted(repeated_ids)))
    )
    exact_counts = repeated_table.group_by(
        list(TRANSACTION_COLUMNS), use_threads=True
    ).aggregate([("txn_id", "count")])
    duplicate_full_rows = int(
        pc.sum(
            pc.cast(
                pc.greater(exact_counts.column("txn_id_count"), 1),
                pa.int64(),
            )
        ).as_py()
        or 0
    )
    if duplicate_full_rows:
        raise ValueError(
            "Repeated transaction IDs include identical full rows; "
            "manual duplicate-policy approval is required"
        )
    occurrence_counts = Counter(repeated.field("counts").to_pylist())
    return repeated_ids, {str(size): count for size, count in sorted(occurrence_counts.items())}


def _iter_transaction_rows(batches: Iterator[pa.RecordBatch]) -> Iterator[dict[str, Any]]:
    for batch in batches:
        columns = batch.to_pydict()
        for values in zip(*(columns[name] for name in TRANSACTION_COLUMNS)):
            yield dict(zip(TRANSACTION_COLUMNS, values))


def build_weekly_panel(
    transactions_path: Path = TRANSACTIONS_PATH,
    customers_path: Path = CUSTOMERS_PATH,
    sample_manifest_path: Path = SAMPLE_MANIFEST_PATH,
    split_manifest_path: Path = SPLIT_MANIFEST_PATH,
    profile_path: Path = PROFILE_PATH,
    panel_path: Path = PANEL_PATH,
    metadata_path: Path = BUILD_METADATA_PATH,
    expected_hashes: dict[str, str] | None = None,
    expected_sample_size: int = EXPECTED_SAMPLE_SIZE,
    expected_profile_rows: int = 189_608,
    expected_split_counts: dict[str, int] | None = None,
    expected_transaction_count: int = EXPECTED_TRANSACTION_COUNT,
    expected_panel_rows: int = EXPECTED_PANEL_ROWS,
    expected_panel_rows_by_split: dict[str, int] | None = None,
    expected_repeated_ids: int = EXPECTED_REPEATED_IDS,
    expected_repeated_rows: int = EXPECTED_REPEATED_ROWS,
    expected_sample_schema: pa.Schema = V2_SAMPLE_SCHEMA,
) -> dict[str, Any]:
    started = time.perf_counter()
    expected = expected_hashes or {
        "transactions": EXPECTED_TRANSACTION_SHA256,
        "customers": EXPECTED_CUSTOMER_SHA256,
        "sample": EXPECTED_SAMPLE_SHA256,
        "split": EXPECTED_SPLIT_SHA256,
        "profile": PROFILE_SHA256,
    }
    expected_paths = {
        transactions_path: expected["transactions"],
        customers_path: expected["customers"],
        sample_manifest_path: expected["sample"],
        split_manifest_path: expected["split"],
        profile_path: expected["profile"],
    }
    fingerprints = {
        path.name: _verify(path, expected, path.name)
        for path, expected in expected_paths.items()
    }
    split_counts = expected_split_counts or {
        "train": 3_500,
        "validation": 750,
        "test": 750,
    }
    panel_split_expectations = expected_panel_rows_by_split or EXPECTED_PANEL_ROWS_BY_SPLIT
    customer_ids, split_by_customer, profile_by_id, _, _ = _read_context(
        customers_path,
        sample_manifest_path,
        split_manifest_path,
        profile_path,
        expected_sample_size,
        expected_profile_rows,
        split_counts,
        expected_sample_schema,
    )

    columns = list(TRANSACTION_COLUMNS)
    transactions = pq.read_table(transactions_path, columns=columns)
    if transactions.num_rows != expected_transaction_count:
        raise ValueError(
            f"Sampled transaction count is {transactions.num_rows}, expected "
            f"{expected_transaction_count}"
        )
    if transactions.schema.names != columns:
        raise ValueError("Sampled transaction schema or field order changed")
    _validate_transactions(transactions, customer_ids)
    repeated_ids, repeated_size_counts = _duplicate_diagnostics(
        transactions, expected_repeated_ids, expected_repeated_rows
    )

    canonical = transactions.sort_by(
        [(name, "ascending") for name in CANONICAL_SORT_KEYS]
    )
    aggregates: dict[tuple[str, int], dict[str, Any]] = {}
    credit_values: list[float] = []
    debit_values: list[float] = []
    duplicate_rows_by_week: Counter[tuple[str, int]] = Counter()
    duplicate_ids_by_week: dict[tuple[str, int], set[str]] = defaultdict(set)
    current_key: tuple[str, int] | None = None
    current_credits: list[float] = []
    current_debits: list[float] = []
    current_days: set[int] = set()
    current_credit_count = 0
    current_debit_count = 0
    current_duplicate_rows = 0
    current_duplicate_ids: set[str] = set()

    def finish_current() -> None:
        nonlocal current_key
        nonlocal current_credits, current_debits, current_days
        nonlocal current_credit_count, current_debit_count
        nonlocal current_duplicate_rows, current_duplicate_ids
        if current_key is None:
            return
        credit = math.fsum(current_credits)
        debit = math.fsum(current_debits)
        aggregates[current_key] = {
            "weekly_credit_eur": credit,
            "weekly_debit_eur": debit,
            "weekly_net_eur": credit - debit,
            "transaction_count": current_credit_count + current_debit_count,
            "credit_transaction_count": current_credit_count,
            "debit_transaction_count": current_debit_count,
            "active_day_count": len(current_days),
            "duplicate_txn_id_row_count": current_duplicate_rows,
            "duplicate_txn_id_group_count": len(current_duplicate_ids),
        }
        duplicate_rows_by_week[current_key] = current_duplicate_rows
        duplicate_ids_by_week[current_key] = set(current_duplicate_ids)
        current_credits = []
        current_debits = []
        current_days = set()
        current_credit_count = 0
        current_debit_count = 0
        current_duplicate_rows = 0
        current_duplicate_ids = set()

    for row in _iter_transaction_rows(canonical.to_batches(max_chunksize=DEFAULT_BATCH_SIZE)):
        booked_date = row["book_date"].date()
        if booked_date < STUDY_START or booked_date > STUDY_END:
            raise ValueError("Sampled input contains a date outside the frozen window")
        week_index = (booked_date - STUDY_START).days // 7
        key = (row["client_id_fk"], week_index)
        if key != current_key:
            finish_current()
            current_key = key
        amount = float(row["amount_eur"])
        direction = row["dc_indicator"]
        if direction == "C":
            current_credits.append(amount)
            credit_values.append(amount)
            current_credit_count += 1
        elif direction == "D":
            current_debits.append(amount)
            debit_values.append(amount)
            current_debit_count += 1
        else:
            raise ValueError("Sampled transaction has an unsupported direction")
        current_days.add(booked_date.toordinal())
        if row["txn_id"] in repeated_ids:
            current_duplicate_rows += 1
            current_duplicate_ids.add(row["txn_id"])
    finish_current()

    panel_records: list[dict[str, Any]] = []
    for client_id in customer_ids:
        first_date = profile_by_id[client_id]["first_transaction_date"]
        if first_date is None:
            raise ValueError("Sampled customer has no first transaction date")
        first_week = (first_date - STUDY_START).days // 7
        for week_index in range(first_week, WEEK_COUNT):
            week_start = STUDY_START + timedelta(days=7 * week_index)
            week_end = week_start + timedelta(days=6)
            aggregate = aggregates.get((client_id, week_index))
            if aggregate is None:
                record = {
                    "client_id": client_id,
                    "split": split_by_customer[client_id],
                    "week_index": week_index,
                    "week_start": week_start,
                    "week_end": week_end,
                    "weekly_credit_eur": 0.0,
                    "weekly_debit_eur": 0.0,
                    "weekly_net_eur": 0.0,
                    "transaction_count": 0,
                    "credit_transaction_count": 0,
                    "debit_transaction_count": 0,
                    "active_day_count": 0,
                    "activity_status": "observed_zero",
                    "duplicate_txn_id_row_count": 0,
                    "duplicate_txn_id_group_count": 0,
                    "has_duplicate_txn_id": False,
                }
            else:
                record = {
                    "client_id": client_id,
                    "split": split_by_customer[client_id],
                    "week_index": week_index,
                    "week_start": week_start,
                    "week_end": week_end,
                    **aggregate,
                    "activity_status": "active",
                    "has_duplicate_txn_id": (
                        aggregate["duplicate_txn_id_row_count"] > 0
                    ),
                }
            panel_records.append(record)

    panel = pa.Table.from_pylist(panel_records, schema=PANEL_SCHEMA)
    if panel.num_rows != expected_panel_rows:
        raise ValueError(
            f"Panel row count is {panel.num_rows}, expected {expected_panel_rows}"
        )
    panel_split_counts = Counter(panel.column("split").to_pylist())
    if (
        set(panel_split_counts) - set(panel_split_expectations)
        or any(
            panel_split_counts.get(split, 0) != expected
            for split, expected in panel_split_expectations.items()
        )
    ):
        raise ValueError(
            f"Panel split row counts differ: {dict(panel_split_counts)}"
        )
    panel_transaction_count = int(
        pc.sum(panel.column("transaction_count")).as_py()
    )
    if panel_transaction_count != expected_transaction_count:
        raise ValueError("Panel transaction count does not reconcile")
    panel_credit_total = math.fsum(panel.column("weekly_credit_eur").to_pylist())
    panel_debit_total = math.fsum(panel.column("weekly_debit_eur").to_pylist())
    source_credit_total = math.fsum(credit_values)
    source_debit_total = math.fsum(debit_values)
    credit_difference = abs(panel_credit_total - source_credit_total)
    debit_difference = abs(panel_debit_total - source_debit_total)
    tolerance = max(
        MONEY_TOLERANCE,
        abs(source_credit_total) * 1e-12,
        abs(source_debit_total) * 1e-12,
    )
    if credit_difference > tolerance or debit_difference > tolerance:
        raise ValueError(
            "Monetary reconciliation failed: "
            f"credit_diff={credit_difference}, debit_diff={debit_difference}, "
            f"tolerance={tolerance}"
        )
    if int(pc.sum(panel.column("duplicate_txn_id_row_count")).as_py()) != expected_repeated_rows:
        raise ValueError("Panel does not preserve all repeated-ID rows")

    _write_parquet_atomic(panel, panel_path)
    elapsed = time.perf_counter() - started
    zero_rows = int(
        pc.sum(
            pc.cast(
                pc.equal(panel.column("activity_status"), "observed_zero"),
                pa.int64(),
            )
        ).as_py()
    )
    metadata = {
        "schema_version": "1.0",
        "input_fingerprints": fingerprints,
        "panel": {
            "file_name": panel_path.name,
            "size_bytes": panel_path.stat().st_size,
            "sha256": _sha256_file(panel_path),
            "row_count": panel.num_rows,
            "schema": [
                {
                    "name": field.name,
                    "type": str(field.type),
                    "nullable": field.nullable,
                }
                for field in PANEL_SCHEMA
            ],
        },
        "split_customer_counts": dict(Counter(split_by_customer.values())),
        "panel_rows_by_split": {
            split: panel_split_counts.get(split, 0)
            for split in ("train", "validation", "test")
        },
        "transaction_count": panel_transaction_count,
        "zero_activity_week_count": zero_rows,
        "active_week_count": panel.num_rows - zero_rows,
        "weekly_credit_total_eur": panel_credit_total,
        "weekly_debit_total_eur": panel_debit_total,
        "weekly_net_total_eur": panel_credit_total - panel_debit_total,
        "monetary_reconciliation": {
            "source_credit_total_eur": source_credit_total,
            "source_debit_total_eur": source_debit_total,
            "credit_difference_eur": credit_difference,
            "debit_difference_eur": debit_difference,
            "tolerance_eur": tolerance,
        },
        "duplicate_id_diagnostics": {
            "repeated_transaction_ids": len(repeated_ids),
            "rows_in_repeated_id_groups": expected_repeated_rows,
            "extra_id_occurrences": expected_repeated_rows - len(repeated_ids),
            "group_size_distribution": repeated_size_counts,
            "exact_duplicate_full_row_groups": 0,
            "rows_preserved": True,
        },
        "runtime": {
            "elapsed_seconds": round(elapsed, 6),
            "elapsed_measurement_start": (
                "build_weekly_panel entry, before input fingerprinting and "
                "reference-context validation"
            ),
            "elapsed_measurement_end": (
                "after panel Parquet publication and output fingerprint "
                "calculation; excludes metadata JSON publication"
            ),
            "process_lifetime_memory": _process_memory_bytes(),
            "process_lifetime_memory_scope": (
                "Process-lifetime memory counters, including "
                "PeakWorkingSetSize; these are not stage-specific measurements."
            ),
        },
    }
    _write_text_atomic(
        metadata_path,
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
    )
    return metadata


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the frozen sampled customer-week cash-flow panel."
    )
    parser.add_argument("--transactions", type=Path, default=TRANSACTIONS_PATH)
    parser.add_argument("--customers", type=Path, default=CUSTOMERS_PATH)
    parser.add_argument("--sample-manifest", type=Path, default=SAMPLE_MANIFEST_PATH)
    parser.add_argument("--split-manifest", type=Path, default=SPLIT_MANIFEST_PATH)
    parser.add_argument("--profile", type=Path, default=PROFILE_PATH)
    parser.add_argument("--panel", type=Path, default=PANEL_PATH)
    parser.add_argument("--metadata", type=Path, default=BUILD_METADATA_PATH)
    return parser


DEFAULT_BATCH_SIZE = 131_072


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        metadata = build_weekly_panel(
            args.transactions,
            args.customers,
            args.sample_manifest,
            args.split_manifest,
            args.profile,
            args.panel,
            args.metadata,
        )
    except (OSError, ValueError, json.JSONDecodeError, pa.ArrowException) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Panel rows: {metadata['panel']['row_count']:,}")
    print(f"Transactions represented: {metadata['transaction_count']:,}")
    print(f"Zero-activity weeks: {metadata['zero_activity_week_count']:,}")
    print(f"Panel SHA-256: {metadata['panel']['sha256']}")
    print(f"Elapsed seconds: {metadata['runtime']['elapsed_seconds']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
