#!/usr/bin/env python3
"""Build deterministic customer activity profiles from banking transactions."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from array import array
from collections import Counter
from datetime import date, datetime, timedelta
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

try:
    from scripts.check_sme_feasibility import identify_columns
    from scripts.analyze_customer_distributions import _distribution
except ModuleNotFoundError:
    from check_sme_feasibility import identify_columns
    from analyze_customer_distributions import _distribution


DATASET_DIR = Path("synthetic_banking/student_export")
METADATA_REPORT = Path(
    "reports/data_inspection/parquet_inventory_summary.json"
)
PROFILE_OUTPUT = Path("data/interim/customer_profiles.parquet")
JSON_REPORT = Path(
    "reports/data_inspection/customer_profile_summary.json"
)
MARKDOWN_REPORT = Path(
    "reports/data_inspection/customer_profile_summary.md"
)
RUNTIME_REPORT = Path(
    "data/interim/customer_profile_runtime.json"
)

CONFIG_VERSION = "1.0"
SEED = "202401"
SAMPLE_SIZE = 5_000
DEFAULT_BATCH_SIZE = 131_072
WINDOW_START = date(2024, 1, 1)
WINDOW_END_EXCLUSIVE = date(2025, 12, 29)
WINDOW_END_INCLUSIVE = WINDOW_END_EXCLUSIVE - timedelta(days=1)
COMPLETE_WEEKS = 104
ELIGIBILITY = {
    "minimum_transactions": 50,
    "minimum_active_weeks": 26,
    "minimum_history_days": 180,
    "active_2024": True,
    "active_2025": True,
}
PROFILE_SCHEMA = pa.schema(
    [
        pa.field("client_id", pa.string(), nullable=False),
        pa.field("segment", pa.string(), nullable=False),
        pa.field("transaction_count", pa.int64(), nullable=False),
        pa.field("active_complete_weeks", pa.int16(), nullable=False),
        pa.field("first_transaction_date", pa.date32(), nullable=True),
        pa.field("last_transaction_date", pa.date32(), nullable=True),
        pa.field("observed_history_days", pa.int16(), nullable=True),
        pa.field("active_2024", pa.bool_(), nullable=False),
        pa.field("active_2025", pa.bool_(), nullable=False),
        pa.field("eligible", pa.bool_(), nullable=False),
    ]
)


def _utf8_key(value: str) -> bytes:
    return value.encode("utf-8")


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_normalized_json(path: Path) -> str:
    value = json.loads(path.read_text(encoding="utf-8"))
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def _process_memory_bytes() -> dict[str, int] | None:
    if os.name != "nt":
        return None

    class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    counters = PROCESS_MEMORY_COUNTERS_EX()
    counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX)
    kernel32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX),
        ctypes.c_ulong,
    ]
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    process = kernel32.GetCurrentProcess()
    success = psapi.GetProcessMemoryInfo(
        process, ctypes.byref(counters), counters.cb
    )
    if not success:
        return None
    return {
        "working_set_bytes": int(counters.WorkingSetSize),
        "peak_working_set_bytes": int(counters.PeakWorkingSetSize),
        "private_usage_bytes": int(counters.PrivateUsage),
    }


def load_customers(path: Path) -> tuple[list[str], dict[str, str], int, Counter[str]]:
    identifiers: list[str] = []
    segments: dict[str, str] = {}
    segment_counts: Counter[str] = Counter()
    rows = 0
    parquet_file = pq.ParquetFile(path)
    for batch in parquet_file.iter_batches(
        batch_size=65_536, columns=["client_id", "segment"]
    ):
        rows += batch.num_rows
        for client_id, segment in zip(
            batch.column("client_id").to_pylist(),
            batch.column("segment").to_pylist(),
        ):
            if client_id is None or str(client_id).strip() == "":
                raise ValueError("Customer table contains a null or blank ID")
            if client_id in segments:
                raise ValueError("Customer table contains duplicate customer IDs")
            identifiers.append(str(client_id))
            segments[str(client_id)] = str(segment)
            segment_counts[str(segment)] += 1
    identifiers.sort(key=_utf8_key)
    return identifiers, segments, rows, segment_counts


def _transaction_fields(metadata_path: Path) -> dict[str, str]:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    fields = identify_columns(metadata)["transaction"]
    required = {"customer_reference", "date", "amount", "direction"}
    if not required <= set(fields):
        raise ValueError("Task 2B metadata does not identify all required fields")
    return fields


def _active_week_index(day_index: int) -> int:
    return day_index // 7


def profile_transactions(
    transactions_path: Path,
    metadata_path: Path,
    customer_ids: Sequence[str],
    batch_size: int,
) -> dict[str, Any]:
    fields = _transaction_fields(metadata_path)
    customer_count = len(customer_ids)
    customer_values = pa.array(customer_ids)
    transaction_counts = array("I", [0]) * customer_count
    active_week_counts = array("H", [0]) * customer_count
    active_week_bits = bytearray(customer_count * COMPLETE_WEEKS)
    first_days = array("h", [-1]) * customer_count
    last_days = array("h", [-1]) * customer_count
    active_2024 = bytearray(customer_count)
    active_2025 = bytearray(customer_count)

    rows_scanned = 0
    valid_rows = 0
    null_customer_references = 0
    orphan_reference_rows = 0
    null_booking_dates = 0
    rows_before_window = 0
    rows_after_window = 0
    null_amounts = 0
    nonpositive_amounts = 0
    unsupported_directions = 0
    groups_processed = 0
    batches = 0
    peak_memory: dict[str, int] | None = None

    start_scalar = pa.scalar(datetime(2024, 1, 1), type=pa.timestamp("ns"))
    end_scalar = pa.scalar(datetime(2025, 12, 29), type=pa.timestamp("ns"))
    parquet_file = pq.ParquetFile(transactions_path)
    columns = [
        fields["customer_reference"],
        fields["date"],
        fields["amount"],
        fields["direction"],
    ]
    missing = set(columns) - set(parquet_file.schema_arrow.names)
    if missing:
        raise ValueError(f"Transaction source is missing columns: {sorted(missing)}")

    started = time.perf_counter()
    for batch in parquet_file.iter_batches(batch_size=batch_size, columns=columns):
        batches += 1
        rows_scanned += batch.num_rows
        references = batch.column(fields["customer_reference"])
        dates = batch.column(fields["date"])
        amounts = batch.column(fields["amount"])
        directions = batch.column(fields["direction"])

        null_customer_references += references.null_count
        customer_indices = pc.index_in(references, value_set=customer_values)
        valid_reference = pc.is_valid(customer_indices)
        orphan_reference_rows += int(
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
        day_indices = pc.cast(
            pc.days_between(start_scalar, dates), pa.int32()
        )
        before_window = pc.less(day_indices, 0)
        after_window = pc.greater_equal(
            day_indices, (WINDOW_END_INCLUSIVE - WINDOW_START).days + 1
        )
        rows_before_window += int(
            pc.sum(pc.cast(before_window, pa.int64())).as_py() or 0
        )
        rows_after_window += int(
            pc.sum(pc.cast(after_window, pa.int64())).as_py() or 0
        )
        valid_date = pc.and_(
            pc.is_valid(day_indices),
            pc.and_(pc.invert(before_window), pc.invert(after_window)),
        )

        null_amounts += amounts.null_count
        valid_amount = pc.and_(
            pc.is_valid(amounts), pc.greater(amounts, 0)
        )
        nonpositive_amounts += int(
            pc.sum(
                pc.cast(
                    pc.and_(pc.is_valid(amounts), pc.less_equal(amounts, 0)),
                    pa.int64(),
                )
            ).as_py()
            or 0
        )
        valid_direction = pc.is_in(
            directions, value_set=pa.array(["C", "D"])
        )
        unsupported_directions += int(
            pc.sum(
                pc.cast(
                    pc.and_(pc.is_valid(directions), pc.invert(valid_direction)),
                    pa.int64(),
                )
            ).as_py()
            or 0
        )
        valid = pc.and_(
            pc.and_(valid_reference, valid_date),
            pc.and_(valid_amount, valid_direction),
        )
        valid_count = int(
            pc.sum(pc.cast(valid, pa.int64())).as_py() or 0
        )
        valid_rows += valid_count
        if not valid_count:
            continue

        indexed_customers = pc.cast(
            customer_indices.filter(valid), pa.int32()
        )
        included_days = day_indices.filter(valid)
        grouped = (
            pa.table(
                {
                    "customer_index": indexed_customers,
                    "day_index": included_days,
                    "row_count": pa.array(
                        [1] * valid_count, type=pa.int64()
                    ),
                }
            )
            .group_by(["customer_index", "day_index"], use_threads=True)
            .aggregate([("row_count", "sum")])
            .sort_by(
                [
                    ("customer_index", "ascending"),
                    ("day_index", "ascending"),
                ]
            )
        )
        grouped_columns = grouped.to_pydict()
        groups_processed += len(grouped_columns["customer_index"])
        for customer_index, day_index, count in zip(
            grouped_columns["customer_index"],
            grouped_columns["day_index"],
            grouped_columns["row_count_sum"],
        ):
            transaction_counts[customer_index] += int(count)
            week_index = _active_week_index(day_index)
            week_offset = customer_index * COMPLETE_WEEKS + week_index
            if not active_week_bits[week_offset]:
                active_week_bits[week_offset] = 1
                active_week_counts[customer_index] += 1

            previous_first = first_days[customer_index]
            if previous_first < 0 or day_index < previous_first:
                first_days[customer_index] = day_index
            if day_index > last_days[customer_index]:
                last_days[customer_index] = day_index

            if WINDOW_START + timedelta(days=day_index) < date(2025, 1, 1):
                active_2024[customer_index] = 1
            else:
                active_2025[customer_index] = 1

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

        if batches % 50 == 0:
            elapsed = time.perf_counter() - started
            print(
                f"Progress: batches={batches:,}, rows={rows_scanned:,}, "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )

    elapsed = time.perf_counter() - started
    accounted = (
        valid_rows
        + null_customer_references
        + orphan_reference_rows
        + null_booking_dates
        + rows_before_window
        + rows_after_window
        + null_amounts
        + nonpositive_amounts
        + unsupported_directions
    )
    if accounted != rows_scanned:
        raise ValueError(
            "Transaction validation categories do not reconcile to source rows: "
            f"accounted={accounted}, scanned={rows_scanned}"
        )

    return {
        "transaction_counts": transaction_counts,
        "active_week_counts": active_week_counts,
        "first_days": first_days,
        "last_days": last_days,
        "active_2024": active_2024,
        "active_2025": active_2025,
        "validation": {
            "rows_scanned": rows_scanned,
            "valid_in_window_rows": valid_rows,
            "null_customer_reference_rows": null_customer_references,
            "orphan_customer_reference_rows": orphan_reference_rows,
            "null_booking_date_rows": null_booking_dates,
            "rows_before_window": rows_before_window,
            "rows_after_window": rows_after_window,
            "null_amount_rows": null_amounts,
            "nonpositive_amount_rows": nonpositive_amounts,
            "unsupported_direction_rows": unsupported_directions,
            "customer_day_groups_processed": groups_processed,
        },
        "runtime": {
            "batches": batches,
            "batch_size": batch_size,
            "transaction_scan_elapsed_seconds": round(elapsed, 6),
            "peak_memory": peak_memory,
        },
    }


def build_profile_table(
    customer_ids: Sequence[str],
    segments: dict[str, str],
    transaction_result: dict[str, Any],
) -> tuple[pa.Table, list[dict[str, Any]]]:
    transaction_counts = transaction_result["transaction_counts"]
    active_week_counts = transaction_result["active_week_counts"]
    first_days = transaction_result["first_days"]
    last_days = transaction_result["last_days"]
    active_2024 = transaction_result["active_2024"]
    active_2025 = transaction_result["active_2025"]

    records: list[dict[str, Any]] = []
    for index, client_id in enumerate(customer_ids):
        first_day = first_days[index]
        last_day = last_days[index]
        first_date = (
            WINDOW_START + timedelta(days=first_day) if first_day >= 0 else None
        )
        last_date = (
            WINDOW_START + timedelta(days=last_day) if last_day >= 0 else None
        )
        history_days = (
            last_day - first_day + 1 if first_day >= 0 and last_day >= 0 else None
        )
        has_2024 = bool(active_2024[index])
        has_2025 = bool(active_2025[index])
        segment = segments[client_id]
        eligible = (
            segment == "Private"
            and transaction_counts[index] >= ELIGIBILITY["minimum_transactions"]
            and active_week_counts[index] >= ELIGIBILITY["minimum_active_weeks"]
            and history_days is not None
            and history_days >= ELIGIBILITY["minimum_history_days"]
            and has_2024 == ELIGIBILITY["active_2024"]
            and has_2025 == ELIGIBILITY["active_2025"]
        )
        records.append(
            {
                "client_id": client_id,
                "segment": segment,
                "transaction_count": int(transaction_counts[index]),
                "active_complete_weeks": int(active_week_counts[index]),
                "first_transaction_date": first_date,
                "last_transaction_date": last_date,
                "observed_history_days": history_days,
                "active_2024": has_2024,
                "active_2025": has_2025,
                "eligible": eligible,
            }
        )

    table = pa.Table.from_pylist(records, schema=PROFILE_SCHEMA)
    return table, records


def _tertile_hash(client_id: str) -> str:
    return hashlib.sha256(
        f"{SEED}|tertile|{client_id}".encode("utf-8")
    ).hexdigest()


def assign_transaction_tiers(
    eligible_records: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ordered = sorted(
        eligible_records,
        key=lambda item: (
            item["transaction_count"],
            _tertile_hash(item["client_id"]),
            _utf8_key(item["client_id"]),
        ),
    )
    count = len(ordered)
    base, remainder = divmod(count, 3)
    sizes = {
        "low": base + (1 if remainder >= 1 else 0),
        "medium": base + (1 if remainder >= 2 else 0),
        "high": base,
    }
    assigned: list[dict[str, Any]] = []
    offset = 0
    for tier in ("low", "medium", "high"):
        for record in ordered[offset : offset + sizes[tier]]:
            assigned.append({**record, "transaction_tier": tier})
        offset += sizes[tier]

    boundaries: list[dict[str, Any]] = []
    for left_tier, right_tier in (("low", "medium"), ("medium", "high")):
        left_counts = [
            item["transaction_count"]
            for item in assigned
            if item["transaction_tier"] == left_tier
        ]
        right_counts = [
            item["transaction_count"]
            for item in assigned
            if item["transaction_tier"] == right_tier
        ]
        if not left_counts or not right_counts:
            continue
        boundary = max(left_counts)
        if boundary == min(right_counts):
            total_at_value = sum(
                item["transaction_count"] == boundary for item in eligible_records
            )
            left_at_value = sum(
                item["transaction_count"] == boundary
                for item in assigned
                if item["transaction_tier"] == left_tier
            )
            right_at_value = sum(
                item["transaction_count"] == boundary
                for item in assigned
                if item["transaction_tier"] == right_tier
            )
            boundaries.append(
                {
                    "between_tiers": [left_tier, right_tier],
                    "transaction_count": boundary,
                    "total_eligible_at_value": total_at_value,
                    "left_tier_count": left_at_value,
                    "right_tier_count": right_at_value,
                }
            )
    return assigned, boundaries


def activity_band(active_weeks: int) -> str:
    if active_weeks == 104:
        return "full"
    if 98 <= active_weeks <= 103:
        return "near_full"
    if 26 <= active_weeks <= 97:
        return "partial"
    return "out_of_scope"


def propose_allocations(
    stratum_counts: dict[str, int],
    sample_size: int,
) -> dict[str, int]:
    total = sum(stratum_counts.values())
    if total <= 0:
        raise ValueError("Cannot allocate a sample from an empty population")
    if sample_size > total:
        raise ValueError("Sample size exceeds eligible population")

    allocations: dict[str, int] = {}
    remainders: list[tuple[Fraction, str]] = []
    for key in sorted(stratum_counts):
        ideal = Fraction(sample_size * stratum_counts[key], total)
        allocations[key] = ideal.numerator // ideal.denominator
        remainders.append((ideal - allocations[key], key))

    remaining = sample_size - sum(allocations.values())
    for _, key in sorted(remainders, key=lambda item: (-item[0], item[1]))[:remaining]:
        allocations[key] += 1
    return allocations


def build_stratification(
    profile_records: Sequence[dict[str, Any]],
    sample_size: int = SAMPLE_SIZE,
) -> dict[str, Any]:
    eligible = [record for record in profile_records if record["eligible"]]
    assigned, tie_boundaries = assign_transaction_tiers(eligible)
    for record in assigned:
        record["activity_band"] = activity_band(record["active_complete_weeks"])

    tertile_ranges = {}
    for tier in ("low", "medium", "high"):
        values = [
            record["transaction_count"]
            for record in assigned
            if record["transaction_tier"] == tier
        ]
        tertile_ranges[tier] = {
            "customer_count": len(values),
            "minimum_transaction_count": min(values) if values else None,
            "maximum_transaction_count": max(values) if values else None,
        }
    band_counts = Counter(record["activity_band"] for record in assigned)
    stratum_counts = Counter(
        f"{record['transaction_tier']}|{record['activity_band']}"
        for record in assigned
    )
    all_strata = [
        f"{tier}|{band}"
        for tier in ("low", "medium", "high")
        for band in ("full", "near_full", "partial")
    ]
    complete_counts = {key: stratum_counts.get(key, 0) for key in all_strata}
    sampling_target_possible = len(eligible) >= sample_size
    allocations = (
        propose_allocations(complete_counts, sample_size)
        if sampling_target_possible
        else {key: 0 for key in all_strata}
    )
    return {
        "eligible_customer_count": len(eligible),
        "transaction_count_distribution": _distribution(
            [record["transaction_count"] for record in eligible]
        ),
        "active_week_distribution": _distribution(
            [record["active_complete_weeks"] for record in eligible]
        ),
        "transaction_tiers": tertile_ranges,
        "identical_counts_spanning_tiers": tie_boundaries,
        "activity_bands": {
            band: band_counts.get(band, 0)
            for band in ("full", "near_full", "partial")
        },
        "stratum_counts": complete_counts,
        "proposed_5000_allocation": allocations,
        "sampling_target": sample_size,
        "sampling_target_possible": sampling_target_possible,
        "empty_strata": [
            key for key, value in complete_counts.items() if value == 0
        ],
        "small_strata_under_100": [
            key for key, value in complete_counts.items() if 0 < value < 100
        ],
        "all_nonempty_allocations_positive": all(
            count == 0 or allocations[key] > 0
            for key, count in complete_counts.items()
        ),
        "design_ready": (
            sampling_target_possible
            and
            all(value > 0 for value in complete_counts.values())
            and all(value > 0 for value in allocations.values())
        ),
    }


def _write_parquet_atomic(table: pa.Table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{path.stem}.", suffix=".tmp", dir=path.parent
    )
    os.close(file_descriptor)
    temp_path = Path(temp_name)
    try:
        pq.write_table(table, temp_path, compression="snappy")
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def _source_metadata(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "file_name": path.name,
        "size_bytes": stat.st_size,
        "last_write_time_utc": datetime.fromtimestamp(
            stat.st_mtime, tz=__import__("datetime").timezone.utc
        ).isoformat(),
        "sha256": _sha256_file(path),
    }


def write_reports(
    summary: dict[str, Any],
    json_path: Path,
    markdown_path: Path,
) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    strata = summary["stratification"]["stratum_counts"]
    allocations = summary["stratification"]["proposed_5000_allocation"]
    lines = [
        "# Customer Profile Build Summary",
        "",
        "## Scope",
        "",
        "This report summarises a customer-level profile generated from the",
        "complete-week observation window 2024-01-01 through 2025-12-28. No",
        "customer sample, train/validation/test split or forecasting panel was",
        "created.",
        "",
        "## Source and output",
        "",
        f"- Source customers: {summary['source_files']['customers']['file_name']}",
        f"- Source transactions: {summary['source_files']['transactions']['file_name']}",
        f"- Customers.parquet SHA-256: "
        f"`{summary['source_files']['customers']['sha256']}`",
        f"- Transactions.parquet SHA-256: "
        f"`{summary['source_files']['transactions']['sha256']}`",
        f"- Profile rows: {summary['profile']['row_count']:,}",
        f"- Profile bytes: {summary['profile']['size_bytes']:,}",
        f"- Profile SHA-256: `{summary['profile']['sha256']}`",
        "",
        "## Validation",
        "",
    ]
    for key, value in summary["validation"].items():
        lines.append(f"- {key}: {value:,}")

    lines.extend(
        [
            "",
            "## Eligibility",
            "",
            f"- Eligible customers: "
            f"{summary['stratification']['eligible_customer_count']:,}",
            f"- Previous mixed-window estimate: "
            f"{summary['previous_eligible_estimate']:,}",
            f"- Difference from previous estimate: "
            f"{summary['eligible_count_difference']:+,}",
            "",
            "## Activity Bands",
            "",
            "| Band | Customers |",
            "| --- | ---: |",
        ]
    )
    for key, value in summary["stratification"]["activity_bands"].items():
        lines.append(f"| `{key}` | {value:,} |")

    lines.extend(
        [
            "",
            "## Transaction Tiers",
            "",
            "| Tier | Customers | Minimum count | Maximum count |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for key, value in summary["stratification"]["transaction_tiers"].items():
        lines.append(
            f"| `{key}` | {value['customer_count']:,} | "
            f"{value['minimum_transaction_count']} | "
            f"{value['maximum_transaction_count']} |"
        )

    lines.extend(
        [
            "",
            "## Nine Proposed Strata",
            "",
            "| Stratum | Customers | Proposed sample allocation |",
            "| --- | ---: | ---: |",
        ]
    )
    for key in strata:
        lines.append(
            f"| `{key}` | {strata[key]:,} | {allocations[key]:,} |"
        )

    lines.extend(
        [
            "",
            "## Design assessment",
            "",
            f"- Empty strata: {summary['stratification']['empty_strata'] or 'None'}",
            f"- Very small strata (<100 customers): "
            f"{summary['stratification']['small_strata_under_100'] or 'None'}",
            f"- All non-empty strata receive a positive sample allocation: "
            f"{summary['stratification']['all_nonempty_allocations_positive']}",
            f"- 3 x 3 design ready without revision: "
            f"{summary['stratification']['design_ready']}",
            "",
            "Tied transaction counts that cross a tier boundary:",
            "",
        ]
    )
    ties = summary["stratification"]["identical_counts_spanning_tiers"]
    if ties:
        for tie in ties:
            lines.append(
                f"- Count {tie['transaction_count']} spans "
                f"{tie['between_tiers']}; "
                f"{tie['total_eligible_at_value']} eligible customers have that "
                "count."
            )
    else:
        lines.append("No identical transaction-count tie crossed a tier boundary.")
    lines.extend(
        [
            "",
            "The output profile and runtime metrics remain local under ignored",
            "`data/interim/` storage.",
            "",
        ]
    )
    markdown_path.write_text(
        "\n".join(lines), encoding="utf-8", newline="\n"
    )


def build_customer_profiles(
    dataset_dir: Path,
    metadata_path: Path,
    profile_output: Path,
    json_report: Path,
    markdown_report: Path,
    runtime_report: Path,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, Any]:
    if batch_size <= 0:
        raise ValueError("Batch size must be positive")
    customers_path = dataset_dir / "customers.parquet"
    transactions_path = dataset_dir / "transactions.parquet"
    if not customers_path.is_file() or not transactions_path.is_file():
        raise ValueError("Required customer or transaction source file is missing")
    for report_path in (profile_output, runtime_report):
        if report_path.resolve() == customers_path.resolve() or report_path.resolve() == transactions_path.resolve():
            raise ValueError("Output path cannot overwrite a source file")

    started = time.perf_counter()
    source_and_config = {
        "config_version": CONFIG_VERSION,
        "seed": SEED,
        "sample_size": SAMPLE_SIZE,
        "batch_size": batch_size,
        "window_start": WINDOW_START.isoformat(),
        "window_end_exclusive": WINDOW_END_EXCLUSIVE.isoformat(),
        "week_start": "Monday",
        "eligibility": ELIGIBILITY,
    }
    config_sha256 = hashlib.sha256(
        _canonical_json(source_and_config)
    ).hexdigest()

    customer_ids, segments, customer_rows, segment_counts = load_customers(
        customers_path
    )
    transaction_result = profile_transactions(
        transactions_path,
        metadata_path,
        customer_ids,
        batch_size,
    )
    profile_table, profile_records = build_profile_table(
        customer_ids, segments, transaction_result
    )
    _write_parquet_atomic(profile_table, profile_output)

    profile_file = pq.ParquetFile(profile_output)
    if profile_file.metadata.num_rows != customer_rows:
        raise ValueError("Profile row count does not equal source customer count")
    if profile_file.schema_arrow != PROFILE_SCHEMA:
        raise ValueError("Written profile schema differs from the explicit schema")
    profile_ids = profile_file.read(columns=["client_id"]).column(
        "client_id"
    ).to_pylist()
    if profile_ids != sorted(profile_ids, key=_utf8_key):
        raise ValueError("Profile rows are not in UTF-8 customer-ID order")
    if len(profile_ids) != len(set(profile_ids)):
        raise ValueError("Profile contains duplicate customer IDs")

    stratification = build_stratification(profile_records)
    profile_hash = _sha256_file(profile_output)
    summary = {
        "schema_version": "1.0",
        "config": source_and_config,
        "config_sha256": config_sha256,
        "git_commit": _git_commit(),
        "source_files": {
            "customers": _source_metadata(customers_path),
            "transactions": _source_metadata(transactions_path),
        },
        "customer_source_row_count": customer_rows,
        "customer_segment_counts": dict(segment_counts),
        "validation": transaction_result["validation"],
        "profile": {
            "file_name": profile_output.name,
            "row_count": customer_rows,
            "size_bytes": profile_output.stat().st_size,
            "sha256": profile_hash,
            "schema": [
                {
                    "name": field.name,
                    "type": str(field.type),
                    "nullable": field.nullable,
                }
                for field in PROFILE_SCHEMA
            ],
        },
        "stratification": stratification,
        "previous_eligible_estimate": 189_608,
        "eligible_count_difference": (
            stratification["eligible_customer_count"] - 189_608
        ),
        "limitations": [
            "Profiles use transactions from 2024-01-01 through 2025-12-28 only.",
            "The partial 2025-12-29 to 2025-12-31 tail is excluded from every "
            "profile metric.",
            "No customer sample, partition assignment, weekly panel or model was "
            "created.",
            "Exact transaction-ID uniqueness remains a separate preprocessing "
            "requirement and was not scanned in this stage.",
        ],
    }

    runtime = {
        "wall_elapsed_seconds": round(time.perf_counter() - started, 6),
        **transaction_result["runtime"],
        "profile_output_bytes": profile_output.stat().st_size,
    }
    runtime_report.parent.mkdir(parents=True, exist_ok=True)
    runtime_report.write_text(
        json.dumps(runtime, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    write_reports(summary, json_report, markdown_report)
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build a deterministic customer activity profile without creating "
            "a sample or forecasting panel."
        )
    )
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--metadata-report", type=Path, default=METADATA_REPORT)
    parser.add_argument("--profile-output", type=Path, default=PROFILE_OUTPUT)
    parser.add_argument("--json-report", type=Path, default=JSON_REPORT)
    parser.add_argument("--markdown-report", type=Path, default=MARKDOWN_REPORT)
    parser.add_argument("--runtime-report", type=Path, default=RUNTIME_REPORT)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        summary = build_customer_profiles(
            args.dataset_dir,
            args.metadata_report,
            args.profile_output,
            args.json_report,
            args.markdown_report,
            args.runtime_report,
            batch_size=args.batch_size,
        )
    except (OSError, ValueError, json.JSONDecodeError, pa.ArrowException) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    runtime = json.loads(args.runtime_report.read_text(encoding="utf-8"))
    print(f"Profile rows: {summary['profile']['row_count']:,}")
    print(
        "Eligible customers: "
        f"{summary['stratification']['eligible_customer_count']:,}"
    )
    print(
        "Difference from previous estimate: "
        f"{summary['eligible_count_difference']:+,}"
    )
    print(f"Profile bytes: {summary['profile']['size_bytes']:,}")
    print(
        "Transaction scan seconds: "
        f"{runtime['transaction_scan_elapsed_seconds']:.3f}"
    )
    print(f"Wall seconds: {runtime['wall_elapsed_seconds']:.3f}")
    print(
        "Peak working set bytes: "
        f"{(runtime['peak_memory'] or {}).get('peak_working_set_bytes')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
