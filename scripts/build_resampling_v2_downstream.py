#!/usr/bin/env python3
"""Rebuild extraction, weekly panel and features for resampling V2."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import sys
import tempfile
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Sequence

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

try:
    from scripts.build_customer_profiles import _process_memory_bytes
    from scripts.build_forecasting_features import (
        ALLOWED_MODEL_PREDICTORS,
        FEATURE_SCHEMA,
        MIN_HISTORY_WEEKS,
        _stddev_population,
        build_feature_records,
        build_forecasting_features,
    )
    from scripts.build_weekly_cashflow import (
        PANEL_SCHEMA,
        STUDY_END,
        STUDY_START,
        WEEK_COUNT,
        _sha256_file,
        _write_text_atomic,
        build_weekly_panel,
    )
    from scripts.extract_sampled_transactions import (
        SPLIT_SCHEMA,
        _parquet_schema_signature,
        extract_sample,
    )
    from scripts.resample_v2 import (
        SAMPLE_SCHEMA as V2_SAMPLE_SCHEMA,
    )
except ModuleNotFoundError:
    from build_customer_profiles import _process_memory_bytes
    from build_forecasting_features import (
        ALLOWED_MODEL_PREDICTORS,
        FEATURE_SCHEMA,
        MIN_HISTORY_WEEKS,
        _stddev_population,
        build_feature_records,
        build_forecasting_features,
    )
    from build_weekly_cashflow import (
        PANEL_SCHEMA,
        STUDY_END,
        STUDY_START,
        WEEK_COUNT,
        _sha256_file,
        _write_text_atomic,
        build_weekly_panel,
    )
    from extract_sampled_transactions import (
        SPLIT_SCHEMA,
        _parquet_schema_signature,
        extract_sample,
    )
    from resample_v2 import SAMPLE_SCHEMA as V2_SAMPLE_SCHEMA


DATASET_DIR = Path("synthetic_banking/student_export")
V2_DIR = Path("data/interim/resampling_v2")
V2_PROFILE = V2_DIR / "eligible_customer_profile.parquet"
V2_SAMPLE = V2_DIR / "sample_manifest.parquet"
V2_SPLIT = V2_DIR / "split_manifest.parquet"
V2_TRANSACTIONS = V2_DIR / "sampled_transactions.parquet"
V2_CUSTOMERS = V2_DIR / "sampled_customers.parquet"
V2_PANEL = V2_DIR / "customer_week_panel.parquet"
V2_FEATURES = V2_DIR / "forecasting_features.parquet"

EXTRACTION_RUNTIME = V2_DIR / "extraction_runtime.json"
EXTRACTION_SUMMARY_JSON = V2_DIR / "extraction_summary.json"
EXTRACTION_SUMMARY_MD = V2_DIR / "extraction_summary.md"
PANEL_METADATA = V2_DIR / "weekly_panel_build_metadata.json"
FEATURE_RUNTIME = V2_DIR / "forecasting_feature_runtime.json"
FEATURE_SUMMARY_JSON = V2_DIR / "feature_build_summary.json"
FEATURE_SUMMARY_MD = V2_DIR / "feature_build_summary.md"
COMPLETION_MANIFEST = V2_DIR / "preprocessing_completion_manifest.json"

JSON_REPORT = Path(
    "reports/data_inspection/resampling_v2_preprocessing_summary.json"
)
MARKDOWN_REPORT = Path(
    "reports/data_inspection/resampling_v2_preprocessing_summary.md"
)

EXPECTED_PROFILE_SHA256 = (
    "85576c972b01648ffea1455e6260634a3cc12b2fc3beae09e0a443cb83142d5e"
)
EXPECTED_SAMPLE_SHA256 = (
    "5a3ed2e58a1bf5803d552268cc99b420c1ac0e11604c1b4181f0b132d2762b3f"
)
EXPECTED_SPLIT_SHA256 = (
    "428c94f3e560723fccc8f8d4a36f86ee9a0ce5ef0120bfcf7e97851b5b64f7d4"
)
EXPECTED_TRANSACTION_SOURCE_SHA256 = (
    "6b722066f8e21196f202934bff232ac5617d67ee0c7afccbfae8d3ad445c0e21"
)
EXPECTED_CUSTOMER_SOURCE_SHA256 = (
    "4303e9ddbf9b7c4be31590c5a33ea3b165e8ea40991dfed8881ad4964c2137dc"
)

SAMPLE_SIZE = 5_000
PROFILE_ROWS = 189_608
SPLIT_COUNTS = {"train": 3_500, "validation": 750, "test": 750}
EXPECTED_CUSTOMERS_SHA256 = (
    "4303e9ddbf9b7c4be31590c5a33ea3b165e8ea40991dfed8881ad4964c2137dc"
)
EXPECTED_TRANSACTIONS_SHA256 = (
    "6b722066f8e21196f202934bff232ac5617d67ee0c7afccbfae8d3ad445c0e21"
)
DEFAULT_BATCH_SIZE = 131_072
OLD_OUTPUT_HASHES = {
    "data/interim/sample_manifest.parquet": (
        "ca91344c32ff6a010f66f0b08c5cef49350cd15a7cdb111ddd150e4deec50d96"
    ),
    "data/interim/split_manifest.parquet": (
        "84f0fcf8f16c33db5033755d3d00f1f23447d7aa81832d33161375488ed1ea35"
    ),
    "data/interim/sampled_transactions.parquet": (
        "2f6afc4b23e6a3a0595eec1e2dbc1053a829d8daff04351b39fbc69559e2764f"
    ),
    "data/interim/sampled_customers.parquet": (
        "4bf2faab8d4aeb2ec1601ad0e7edbfba933ecf4dcd80a42fdf37fc8bcdef6e2b"
    ),
    "data/interim/customer_week_panel.parquet": (
        "dc7316357bb948351c1917e0b23d92fb23deb72a06c8fbd3bea66f30a5388b99"
    ),
    "data/interim/forecasting_features.parquet": (
        "8e0f56dfe5d8d8749842932620636f5ac4d30208c56483a505173a327a8360b9"
    ),
}


def _verify_hash(path: Path, expected: str, label: str) -> str:
    if not path.is_file():
        raise ValueError(f"{label} not found")
    actual = _sha256_file(path)
    if actual != expected:
        raise ValueError(
            f"{label} fingerprint mismatch: expected {expected}, got {actual}"
        )
    return actual


def _derive_panel_expectations(
    sampled_transactions_path: Path,
    split_manifest_path: Path,
) -> dict[str, Any]:
    transactions = pq.read_table(
        sampled_transactions_path,
        columns=["txn_id", "client_id_fk", "book_date"],
    )
    if transactions.num_rows == 0:
        raise ValueError("Sampled transaction output is empty")
    dates = transactions.column("book_date")
    if dates.null_count:
        raise ValueError("Sampled transaction dates contain nulls")
    date_values = pc.cast(dates, pa.date32())
    if pc.any(
        pc.or_(
            pc.less(date_values, pa.scalar(STUDY_START, pa.date32())),
            pc.greater(date_values, pa.scalar(STUDY_END, pa.date32())),
        )
    ).as_py():
        raise ValueError("Sampled transactions contain out-of-window dates")
    day_indices = pc.days_between(
        pa.scalar(STUDY_START, pa.date32()), date_values
    )
    week_indices = pc.cast(
        pc.divide(day_indices, pa.scalar(7, pa.int32())), pa.int16()
    )
    first_weeks = (
        pa.table(
            {
                "client_id": transactions.column("client_id_fk"),
                "week_index": week_indices,
            }
        )
        .group_by(["client_id"], use_threads=True)
        .aggregate([("week_index", "min")])
    )
    first_by_customer = {
        row["client_id"]: int(row["week_index_min"])
        for row in first_weeks.to_pylist()
    }
    counts_raw = (
        transactions.group_by(["client_id_fk"], use_threads=True)
        .aggregate([("txn_id", "count")])
        .to_pylist()
    )
    counts_by_customer = {
        row["client_id_fk"]: int(row["txn_id_count"]) for row in counts_raw
    }
    split_rows = pq.read_table(split_manifest_path).to_pylist()
    split_by_customer = {
        row["client_id"]: row["split"] for row in split_rows
    }
    if set(first_by_customer) != set(split_by_customer):
        raise ValueError("Sampled transaction and split customer sets differ")
    panel_rows_by_split = Counter()
    panel_rows_by_customer = {}
    for client_id, first_week in first_by_customer.items():
        row_count = WEEK_COUNT - first_week
        panel_rows_by_customer[client_id] = row_count
        panel_rows_by_split[split_by_customer[client_id]] += row_count

    txn_ids = transactions.column("txn_id")
    value_counts = pc.value_counts(txn_ids)
    repeated = value_counts.filter(
        pc.greater(value_counts.field("counts"), 1)
    )
    repeated_ids = set(repeated.field("values").to_pylist())
    if repeated_ids:
        repeated_rows = int(
            pc.sum(
                pc.cast(
                    pc.is_in(
                        txn_ids,
                        value_set=pa.array(sorted(repeated_ids), type=pa.string()),
                    ),
                    pa.int64(),
                )
            ).as_py()
            or 0
        )
    else:
        repeated_rows = 0
    return {
        "transaction_count": transactions.num_rows,
        "counts_by_customer": counts_by_customer,
        "first_week_by_customer": first_by_customer,
        "panel_rows_by_customer": panel_rows_by_customer,
        "panel_rows": sum(panel_rows_by_customer.values()),
        "panel_rows_by_split": {
            split: panel_rows_by_split.get(split, 0)
            for split in ("train", "validation", "test")
        },
        "repeated_ids": len(repeated_ids),
        "repeated_rows": repeated_rows,
    }


def _validate_full_source_artifact(
    source_path: Path,
    output_path: Path,
    sample_manifest_path: Path = V2_SAMPLE,
) -> dict[str, Any]:
    source_file = pq.ParquetFile(source_path)
    output_file = pq.ParquetFile(output_path)
    source_schema = source_file.schema_arrow
    output_schema = output_file.schema_arrow
    source_parquet_schema = _parquet_schema_signature(source_path)
    output_parquet_schema = _parquet_schema_signature(output_path)
    if output_schema != source_schema:
        raise ValueError(
            "Full source-schema validation failed: output schema differs "
            "from source schema"
        )

    output = output_file.read()
    sample_ids = set(
        pq.read_table(sample_manifest_path, columns=["client_id"])
        .column("client_id")
        .to_pylist()
    )
    sample_values = pa.array(sorted(sample_ids))
    start = pa.scalar(
        datetime(2024, 1, 1), type=pa.timestamp("ns")
    )
    end = pa.scalar(
        datetime(2025, 12, 29), type=pa.timestamp("ns")
    )
    filtered_batches = []
    filtered_rows = 0
    for batch in source_file.iter_batches(
        batch_size=DEFAULT_BATCH_SIZE,
        columns=source_schema.names,
    ):
        member = pc.is_in(
            batch.column("client_id_fk"), value_set=sample_values
        )
        if not bool(pc.any(member).as_py()):
            continue
        selected = batch.filter(member)
        dates = selected.column("book_date")
        in_window = pc.and_(
            pc.greater_equal(dates, start),
            pc.less(dates, end),
        )
        if not bool(pc.any(in_window).as_py()):
            continue
        filtered = selected.filter(in_window)
        filtered_batches.append(filtered)
        filtered_rows += filtered.num_rows
    source_filtered = (
        pa.Table.from_batches(filtered_batches, schema=source_schema)
        if filtered_batches
        else pa.Table.from_batches([], schema=source_schema)
    )
    if filtered_rows != output.num_rows:
        raise ValueError(
            "Full source-to-output validation failed: row counts differ"
        )
    if not source_filtered.equals(output):
        raise ValueError(
            "Full source-to-output validation failed: row values or order differ"
        )
    return {
        "source_column_count": len(source_schema.names),
        "output_column_count": len(output_schema.names),
        "schema_exact": output_schema == source_schema,
        "column_names_and_order_exact": (
            output_schema.names == source_schema.names
        ),
        "logical_types_and_nullability_exact": all(
            output_schema.field(index).type == source_schema.field(index).type
            and output_schema.field(index).nullable
            == source_schema.field(index).nullable
            for index in range(len(source_schema))
        ),
        "physical_and_parquet_logical_metadata_exact": (
            output_parquet_schema == source_parquet_schema
        ),
        "source_filtered_rows": filtered_rows,
        "output_rows": output.num_rows,
        "all_20_column_values_and_row_order_exact": source_filtered.equals(
            output
        ),
    }


def _feature_expected_counts(
    panel_rows_by_customer: dict[str, int],
    split_by_customer: dict[str, str],
) -> tuple[int, dict[str, int]]:
    counts_by_split = Counter()
    for client_id, panel_rows in panel_rows_by_customer.items():
        feature_rows = panel_rows - MIN_HISTORY_WEEKS
        if feature_rows <= 0:
            raise ValueError("A sampled customer has no complete feature origin")
        counts_by_split[split_by_customer[client_id]] += feature_rows
    return sum(counts_by_split.values()), {
        split: counts_by_split.get(split, 0)
        for split in ("train", "validation", "test")
    }


def _recompute_feature_row(
    by_week: dict[int, dict[str, Any]],
    origin_week: int,
) -> dict[str, Any]:
    target_week = origin_week + 1
    nets = [
        by_week[origin_week - offset]["weekly_net_eur"]
        for offset in range(8)
    ][::-1]
    credits = [
        by_week[origin_week - offset]["weekly_credit_eur"]
        for offset in range(4)
    ][::-1]
    debits = [
        by_week[origin_week - offset]["weekly_debit_eur"]
        for offset in range(4)
    ][::-1]
    active_days = [
        by_week[origin_week - offset]["active_day_count"]
        for offset in range(2)
    ][::-1]
    origin = by_week[origin_week]
    target = by_week[target_week]
    first_week = min(by_week)
    return {
        "split": origin["split"],
        "origin_week_index": origin_week,
        "origin_week_start": origin["week_start"],
        "origin_week_end": origin["week_end"],
        "target_week_index": target_week,
        "target_week_start": target["week_start"],
        "target_week_end": target["week_end"],
        "history_week_count": origin_week - first_week + 1,
        "lag_1_net_eur": nets[-1],
        "lag_2_net_eur": nets[-2],
        "lag_4_net_eur": nets[-4],
        "lag_8_net_eur": nets[-8],
        "rolling_2_mean_eur": math.fsum(nets[-2:]) / 2,
        "rolling_4_mean_eur": math.fsum(nets[-4:]) / 4,
        "rolling_8_mean_eur": math.fsum(nets) / 8,
        "rolling_8_std_eur": _stddev_population(nets),
        "credit_sum_2_eur": math.fsum(credits[-2:]),
        "credit_sum_4_eur": math.fsum(credits),
        "debit_sum_2_eur": math.fsum(debits[-2:]),
        "debit_sum_4_eur": math.fsum(debits),
        "active_day_count_2w": sum(active_days),
        "active_week_count_8w": sum(
            by_week[origin_week - offset]["transaction_count"] > 0
            for offset in range(8)
        ),
        "origin_week_of_year": origin["week_start"].isocalendar().week,
        "origin_month": origin["week_start"].month,
        "target_week_of_year": target["week_start"].isocalendar().week,
        "target_month": target["week_start"].month,
        "target_credit_eur": target["weekly_credit_eur"],
        "target_debit_eur": target["weekly_debit_eur"],
        "target_net_eur": target["weekly_net_eur"],
    }


def _audit_feature_sample(
    panel_path: Path,
    features_path: Path,
    sample_size: int = 25,
    seed: int = 202404,
) -> dict[str, Any]:
    features = pq.read_table(features_path).to_pylist()
    rng = random.Random(seed)
    selected_indices = set(
        rng.sample(range(len(features)), min(sample_size, len(features)))
    )
    first_origin = min(row["origin_week_index"] for row in features)
    last_origin = max(row["origin_week_index"] for row in features)
    selected_indices.add(
        next(
            index
            for index, row in enumerate(features)
            if row["origin_week_index"] == first_origin
        )
    )
    selected_indices.add(
        next(
            index
            for index, row in enumerate(features)
            if row["origin_week_index"] == last_origin
        )
    )
    selected_rows = [features[index] for index in sorted(selected_indices)]
    selected_customers = {row["client_id"] for row in selected_rows}
    panel_rows = pq.read_table(panel_path).to_pylist()
    panel_by_customer: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for row in panel_rows:
        if row["client_id"] in selected_customers:
            panel_by_customer[row["client_id"]][row["week_index"]] = row
    mismatches = 0
    max_difference = 0.0
    for actual in selected_rows:
        expected = _recompute_feature_row(
            panel_by_customer[actual["client_id"]],
            actual["origin_week_index"],
        )
        for field, expected_value in expected.items():
            actual_value = actual[field]
            if isinstance(expected_value, float):
                difference = abs(actual_value - expected_value)
                max_difference = max(max_difference, difference)
                if not math.isclose(
                    actual_value, expected_value, rel_tol=1e-12, abs_tol=1e-12
                ):
                    mismatches += 1
            elif actual_value != expected_value:
                mismatches += 1
    return {
        "method": (
            f"Python random.Random({seed}).sample(range({len(features)}), "
            f"{min(sample_size, len(features))}) plus earliest and latest "
            "origin rows"
        ),
        "sample_size": len(selected_rows),
        "feature_ordinals": sorted(selected_indices),
        "mismatch_count": mismatches,
        "maximum_absolute_float_difference": max_difference,
        "passed": mismatches == 0,
    }


def _leakage_counterfactual() -> dict[str, Any]:
    start = date(2024, 1, 1)
    rows = []
    for week in range(WEEK_COUNT):
        rows.append(
            {
                "client_id": "CF",
                "split": "train",
                "week_index": week,
                "week_start": start + timedelta(days=7 * week),
                "week_end": start + timedelta(days=7 * week + 6),
                "weekly_credit_eur": float(week + 1),
                "weekly_debit_eur": 0.0,
                "weekly_net_eur": float(week + 1),
                "transaction_count": 1,
                "active_day_count": 1,
            }
        )
    baseline = build_feature_records({"CF": [dict(row) for row in rows]})
    mutated_rows = [dict(row) for row in rows]
    mutated_rows[21]["weekly_credit_eur"] = 999_999.0
    mutated_rows[21]["weekly_net_eur"] = 999_999.0
    mutated = build_feature_records({"CF": mutated_rows})
    baseline_by_origin = {
        row["origin_week_index"]: row for row in baseline
    }
    mutated_by_origin = {row["origin_week_index"]: row for row in mutated}
    changed = [
        field
        for field in ALLOWED_MODEL_PREDICTORS
        if baseline_by_origin[20][field]
        != mutated_by_origin[20][field]
    ]
    return {
        "origin_week": 20,
        "future_week_modified": 21,
        "changed_predictor_count": len(changed),
        "changed_predictors": changed,
        "target_before": baseline_by_origin[20]["target_net_eur"],
        "target_after": mutated_by_origin[20]["target_net_eur"],
        "later_origin_lag_1_before": baseline_by_origin[21]["lag_1_net_eur"],
        "later_origin_lag_1_after": mutated_by_origin[21]["lag_1_net_eur"],
        "passed": (
            not changed
            and mutated_by_origin[20]["target_net_eur"] == 999_999.0
        ),
    }


def _repeat_downstream(
    sampled_transactions: Path,
    sampled_customers: Path,
    panel_expected: dict[str, Any],
    feature_rows: int,
    feature_split_rows: dict[str, int],
    panel_hash: str,
    feature_hash: str,
    extraction_hashes: dict[str, str],
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(
        prefix=".repeat.", dir=V2_DIR
    ) as temp_dir:
        root = Path(temp_dir)
        repeat_panel = root / "customer_week_panel.parquet"
        repeat_panel_metadata = root / "weekly_panel_build_metadata.json"
        build_weekly_panel(
            transactions_path=sampled_transactions,
            customers_path=sampled_customers,
            sample_manifest_path=V2_SAMPLE,
            split_manifest_path=V2_SPLIT,
            profile_path=V2_PROFILE,
            panel_path=repeat_panel,
            metadata_path=repeat_panel_metadata,
            expected_hashes=extraction_hashes,
            expected_sample_size=SAMPLE_SIZE,
            expected_profile_rows=PROFILE_ROWS,
            expected_split_counts=SPLIT_COUNTS,
            expected_transaction_count=panel_expected["transaction_count"],
            expected_panel_rows=panel_expected["panel_rows"],
            expected_panel_rows_by_split=panel_expected[
                "panel_rows_by_split"
            ],
            expected_repeated_ids=panel_expected["repeated_ids"],
            expected_repeated_rows=panel_expected["repeated_rows"],
            expected_sample_schema=V2_SAMPLE_SCHEMA,
        )
        repeat_features = root / "forecasting_features.parquet"
        build_forecasting_features(
            panel_path=repeat_panel,
            build_metadata_path=repeat_panel_metadata,
            features_path=repeat_features,
            runtime_path=root / "feature_runtime.json",
            json_report=root / "feature_summary.json",
            markdown_report=root / "feature_summary.md",
            expected_customers=SAMPLE_SIZE,
            expected_feature_rows=feature_rows,
            expected_split_rows=feature_split_rows,
        )
        repeat_panel_hash = _sha256_file(repeat_panel)
        repeat_feature_hash = _sha256_file(repeat_features)
        return {
            "panel_hash_match": repeat_panel_hash == panel_hash,
            "feature_hash_match": repeat_feature_hash == feature_hash,
            "repeat_panel_sha256": repeat_panel_hash,
            "repeat_feature_sha256": repeat_feature_hash,
            "passed": (
                repeat_panel_hash == panel_hash
                and repeat_feature_hash == feature_hash
            ),
        }


def _repeat_extraction(
    dataset_dir: Path,
    batch_size: int,
    expected_transactions_hash: str,
    expected_customers_hash: str,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(
        prefix=".repeat.extraction.", dir=V2_DIR
    ) as temp_dir:
        root = Path(temp_dir)
        transactions_output = root / "sampled_transactions.parquet"
        customers_output = root / "sampled_customers.parquet"
        extract_sample(
            dataset_dir=dataset_dir,
            profile_path=V2_PROFILE,
            sample_manifest_path=V2_SAMPLE,
            split_manifest_path=V2_SPLIT,
            transaction_output=transactions_output,
            customer_output=customers_output,
            runtime_report=root / "runtime.json",
            json_report=root / "summary.json",
            markdown_report=root / "summary.md",
            batch_size=batch_size,
            expected_hashes={
                "sample": EXPECTED_SAMPLE_SHA256,
                "split": EXPECTED_SPLIT_SHA256,
                "customers": EXPECTED_CUSTOMER_SOURCE_SHA256,
                "transactions": EXPECTED_TRANSACTION_SOURCE_SHA256,
                "profile": EXPECTED_PROFILE_SHA256,
            },
            expected_sample_size=SAMPLE_SIZE,
            expected_split_counts=SPLIT_COUNTS,
            expected_sample_schema=V2_SAMPLE_SCHEMA,
            expected_split_schema=SPLIT_SCHEMA,
            preserve_full_schema=True,
        )
        repeat_transactions_hash = _sha256_file(transactions_output)
        repeat_customers_hash = _sha256_file(customers_output)
        return {
            "transactions_hash_match": (
                repeat_transactions_hash == expected_transactions_hash
            ),
            "customers_hash_match": (
                repeat_customers_hash == expected_customers_hash
            ),
            "repeat_transactions_sha256": repeat_transactions_hash,
            "repeat_customers_sha256": repeat_customers_hash,
        }


def _output_record(path: Path, row_count: int) -> dict[str, Any]:
    return {
        "file_name": path.name,
        "size_bytes": path.stat().st_size,
        "row_count": row_count,
        "sha256": _sha256_file(path),
    }


def _format_number(value: float | int | None, digits: int = 6) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:,.{digits}f}"
    return f"{value:,}"


def _render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Resampling V2 Downstream Preprocessing Summary",
        "",
        "## Status",
        "",
        "The resampling V2 sample was extracted and rebuilt through the weekly",
        "panel and forecasting feature stages. Original canonical outputs were",
        "not overwritten.",
        "",
        "## Inputs",
        "",
    ]
    for key, value in summary["inputs"].items():
        lines.append(f"- `{key}`: `{value}`")

    lines.extend(
        [
            "",
            "## Counts",
            "",
            f"- Extracted transactions: "
            f"{summary['counts']['transaction_count']:,}",
            f"- Panel rows: {summary['counts']['panel_rows']:,}",
            f"- Feature rows: {summary['counts']['feature_rows']:,}",
            f"- Zero-activity weeks: "
            f"{summary['counts']['zero_activity_weeks']:,}",
            "",
            "| Split | Customers | Transactions | Panel rows | Feature rows |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for split in ("train", "validation", "test"):
        lines.append(
            f"| `{split}` | {summary['counts']['customers_by_split'][split]:,} | "
            f"{summary['counts']['transactions_by_split'][split]:,} | "
            f"{summary['counts']['panel_rows_by_split'][split]:,} | "
            f"{summary['counts']['feature_rows_by_split'][split]:,} |"
        )

    monetary = summary["monetary_reconciliation"]
    lines.extend(
        [
            "",
            "## Monetary reconciliation",
            "",
            f"- Profile credit: "
            f"{_format_number(monetary['profile_credit_eur'])} EUR",
            f"- Extracted credit: "
            f"{_format_number(monetary['extracted_credit_eur'])} EUR",
            f"- Panel credit: "
            f"{_format_number(monetary['panel_credit_eur'])} EUR",
            f"- Profile debit: "
            f"{_format_number(monetary['profile_debit_eur'])} EUR",
            f"- Extracted debit: "
            f"{_format_number(monetary['extracted_debit_eur'])} EUR",
            f"- Panel debit: "
            f"{_format_number(monetary['panel_debit_eur'])} EUR",
            f"- Credit extraction difference: "
            f"{monetary['extraction_credit_difference_eur']:.12g} EUR",
            f"- Debit extraction difference: "
            f"{monetary['extraction_debit_difference_eur']:.12g} EUR",
            f"- Credit panel difference: "
            f"{monetary['panel_credit_difference_eur']:.12g} EUR",
            f"- Debit panel difference: "
            f"{monetary['panel_debit_difference_eur']:.12g} EUR",
            "",
            "## Feature and leakage validation",
            "",
            f"- Approved predictors: "
            f"{summary['features']['predictor_count']}",
            f"- Deterministic independently recomputed feature rows: "
            f"{summary['features']['sample_audit']['sample_size']}",
            f"- Recomputed sample mismatches: "
            f"{summary['features']['sample_audit']['mismatch_count']}",
            f"- Feature sample audit passed: "
            f"{summary['features']['sample_audit']['passed']}",
            f"- Counterfactual future-week predictors changed: "
            f"{summary['features']['leakage_counterfactual']['changed_predictor_count']}",
            f"- Counterfactual target changed as expected: "
            f"{summary['features']['leakage_counterfactual']['target_after']}",
            f"- Full feature validation passed: "
            f"{summary['features']['validation_passed']}",
            "",
            "## Repeatability",
            "",
            f"- Repeated panel fingerprint match: "
            f"{summary['repeatability']['panel_hash_match']}",
            f"- Repeated feature fingerprint match: "
            f"{summary['repeatability']['feature_hash_match']}",
            f"- Repeated transaction fingerprint match: "
            f"{summary['repeatability']['transactions_hash_match']}",
            f"- Repeated customer fingerprint match: "
            f"{summary['repeatability']['customers_hash_match']}",
            f"- Repeated build passed: "
            f"{summary['repeatability']['passed']}",
            "",
            "## Source-schema preservation",
            "",
            f"- Source columns: "
            f"{summary['transaction_schema_validation']['source_column_count']}",
            f"- Output columns: "
            f"{summary['transaction_schema_validation']['output_column_count']}",
            f"- Column names and order exact: "
            f"{summary['transaction_schema_validation']['column_names_and_order_exact']}",
            f"- Logical types and nullability exact: "
            f"{summary['transaction_schema_validation']['logical_types_and_nullability_exact']}",
            f"- Physical and Parquet logical metadata exact: "
            f"{summary['transaction_schema_validation']['physical_and_parquet_logical_metadata_exact']}",
            f"- All source columns, values and row order exact: "
            f"{summary['transaction_schema_validation']['all_20_column_values_and_row_order_exact']}",
            "",
            "## Outputs",
            "",
            "| Output | Rows | Bytes | SHA-256 |",
            "| --- | ---: | ---: | --- |",
        ]
    )
    for key in ("transactions", "customers", "panel", "features"):
        output = summary["outputs"][key]
        lines.append(
            f"| `{output['file_name']}` | {output['row_count']:,} | "
            f"{output['size_bytes']:,} | `{output['sha256']}` |"
        )

    lines.extend(
        [
            "",
            "## Runtime and memory",
            "",
            f"- Extraction wall seconds: "
            f"{summary['runtime']['extraction_wall_seconds']:.6f}",
            f"- Panel build seconds: "
            f"{summary['runtime']['panel_elapsed_seconds']:.6f}",
            f"- Feature build seconds: "
            f"{summary['runtime']['feature_elapsed_seconds']:.6f}",
            f"- Total orchestration wall seconds: "
            f"{summary['runtime']['wall_elapsed_seconds']:.6f}",
            f"- Process-lifetime peak working-set bytes: "
            f"{(summary['runtime'].get('process_lifetime_memory') or {}).get('peak_working_set_bytes')}",
            "",
            "## Validation",
            "",
        ]
    )
    for key, passed in summary["validation"].items():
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
            "**GO for independent Stage 04F audit.**",
            "",
            "The four required V2 outputs are complete and internally",
            "reconciled. Models and baseline evaluation were not run.",
            "",
        ]
    )
    return "\n".join(lines)


def build_downstream(
    dataset_dir: Path = DATASET_DIR,
    output_dir: Path = V2_DIR,
    json_report: Path = JSON_REPORT,
    markdown_report: Path = MARKDOWN_REPORT,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, Any]:
    started = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    completion_path = output_dir / COMPLETION_MANIFEST.name
    extraction_runtime_path = output_dir / EXTRACTION_RUNTIME.name
    extraction_summary_json_path = output_dir / EXTRACTION_SUMMARY_JSON.name
    extraction_summary_markdown_path = output_dir / EXTRACTION_SUMMARY_MD.name
    panel_metadata_path = output_dir / PANEL_METADATA.name
    feature_runtime_path = output_dir / FEATURE_RUNTIME.name
    feature_summary_json_path = output_dir / FEATURE_SUMMARY_JSON.name
    feature_summary_markdown_path = output_dir / FEATURE_SUMMARY_MD.name
    if completion_path.exists():
        completion_path.unlink()

    old_hashes_before = {
        name: _verify_hash(Path(name), expected, name)
        for name, expected in OLD_OUTPUT_HASHES.items()
    }
    for path, expected, label in (
        (V2_PROFILE, EXPECTED_PROFILE_SHA256, "Stage 04E profile"),
        (V2_SAMPLE, EXPECTED_SAMPLE_SHA256, "Stage 04E sample manifest"),
        (V2_SPLIT, EXPECTED_SPLIT_SHA256, "Stage 04E split manifest"),
    ):
        _verify_hash(path, expected, label)
    input_hashes = {
        "profile": EXPECTED_PROFILE_SHA256,
        "sample": EXPECTED_SAMPLE_SHA256,
        "split": EXPECTED_SPLIT_SHA256,
        "transactions_source": EXPECTED_TRANSACTION_SOURCE_SHA256,
        "customers_source": EXPECTED_CUSTOMER_SOURCE_SHA256,
    }

    extraction = extract_sample(
        dataset_dir=dataset_dir,
        profile_path=V2_PROFILE,
        sample_manifest_path=V2_SAMPLE,
        split_manifest_path=V2_SPLIT,
        transaction_output=output_dir / "sampled_transactions.parquet",
        customer_output=output_dir / "sampled_customers.parquet",
        runtime_report=extraction_runtime_path,
        json_report=extraction_summary_json_path,
        markdown_report=extraction_summary_markdown_path,
        batch_size=batch_size,
        expected_hashes={
            "sample": EXPECTED_SAMPLE_SHA256,
            "split": EXPECTED_SPLIT_SHA256,
            "customers": EXPECTED_CUSTOMER_SOURCE_SHA256,
            "transactions": EXPECTED_TRANSACTION_SOURCE_SHA256,
            "profile": EXPECTED_PROFILE_SHA256,
        },
        expected_sample_size=SAMPLE_SIZE,
        expected_split_counts=SPLIT_COUNTS,
        expected_sample_schema=V2_SAMPLE_SCHEMA,
        expected_split_schema=SPLIT_SCHEMA,
        preserve_full_schema=True,
    )
    sampled_transactions = output_dir / "sampled_transactions.parquet"
    sampled_customers = output_dir / "sampled_customers.parquet"
    source_schema_validation = _validate_full_source_artifact(
        dataset_dir / "transactions.parquet",
        sampled_transactions,
    )
    panel_expected = _derive_panel_expectations(
        sampled_transactions, V2_SPLIT
    )
    split_by_customer = {
        row["client_id"]: row["split"]
        for row in pq.read_table(V2_SPLIT).to_pylist()
    }
    feature_rows, feature_rows_by_split = _feature_expected_counts(
        panel_expected["panel_rows_by_customer"], split_by_customer
    )
    extraction_hashes = {
        "transactions": _sha256_file(sampled_transactions),
        "customers": _sha256_file(sampled_customers),
        "sample": EXPECTED_SAMPLE_SHA256,
        "split": EXPECTED_SPLIT_SHA256,
        "profile": EXPECTED_PROFILE_SHA256,
    }
    repeated_extraction = _repeat_extraction(
        dataset_dir,
        batch_size,
        extraction_hashes["transactions"],
        extraction_hashes["customers"],
    )
    panel_metadata = build_weekly_panel(
        transactions_path=sampled_transactions,
        customers_path=sampled_customers,
        sample_manifest_path=V2_SAMPLE,
        split_manifest_path=V2_SPLIT,
        profile_path=V2_PROFILE,
        panel_path=output_dir / "customer_week_panel.parquet",
        metadata_path=panel_metadata_path,
        expected_hashes=extraction_hashes,
        expected_sample_size=SAMPLE_SIZE,
        expected_profile_rows=PROFILE_ROWS,
        expected_split_counts=SPLIT_COUNTS,
        expected_transaction_count=panel_expected["transaction_count"],
        expected_panel_rows=panel_expected["panel_rows"],
        expected_panel_rows_by_split=panel_expected[
            "panel_rows_by_split"
        ],
        expected_repeated_ids=panel_expected["repeated_ids"],
        expected_repeated_rows=panel_expected["repeated_rows"],
        expected_sample_schema=V2_SAMPLE_SCHEMA,
    )
    feature_summary = build_forecasting_features(
        panel_path=output_dir / "customer_week_panel.parquet",
        build_metadata_path=panel_metadata_path,
        features_path=output_dir / "forecasting_features.parquet",
        runtime_path=feature_runtime_path,
        json_report=feature_summary_json_path,
        markdown_report=feature_summary_markdown_path,
        expected_customers=SAMPLE_SIZE,
        expected_feature_rows=feature_rows,
        expected_split_rows=feature_rows_by_split,
    )

    panel_path = output_dir / "customer_week_panel.parquet"
    features_path = output_dir / "forecasting_features.parquet"
    sample_audit = _audit_feature_sample(panel_path, features_path)
    leakage = _leakage_counterfactual()
    repeatability = _repeat_downstream(
        sampled_transactions,
        sampled_customers,
        panel_expected,
        feature_rows,
        feature_rows_by_split,
        _sha256_file(panel_path),
        _sha256_file(features_path),
        extraction_hashes,
    )
    repeatability = {**repeated_extraction, **repeatability}
    repeatability["passed"] = all(
        repeatability[key]
        for key in (
            "transactions_hash_match",
            "customers_hash_match",
            "panel_hash_match",
            "feature_hash_match",
        )
    )
    if (
        not sample_audit["passed"]
        or not leakage["passed"]
        or not repeatability["passed"]
    ):
        raise ValueError("Independent feature, leakage or repeatability audit failed")

    panel_table = pq.read_table(panel_path)
    feature_table = pq.read_table(features_path)
    panel_validation = feature_summary["validation"]
    feature_predictors = feature_summary["features"]["allowed_model_predictors"]
    if len(feature_predictors) != 18:
        raise ValueError("Forecasting feature predictor count changed")

    extraction_financial = extraction["financial_reconciliation"]
    panel_financial = panel_metadata["monetary_reconciliation"]
    financial = {
        "profile_credit_eur": extraction_financial["profile_credit_total_eur"],
        "extracted_credit_eur": extraction_financial[
            "extracted_credit_total_eur"
        ],
        "panel_credit_eur": panel_metadata["weekly_credit_total_eur"],
        "profile_debit_eur": extraction_financial["profile_debit_total_eur"],
        "extracted_debit_eur": extraction_financial[
            "extracted_debit_total_eur"
        ],
        "panel_debit_eur": panel_metadata["weekly_debit_total_eur"],
        "extraction_credit_difference_eur": abs(
            extraction_financial["extracted_credit_total_eur"]
            - extraction_financial["profile_credit_total_eur"]
        ),
        "extraction_debit_difference_eur": abs(
            extraction_financial["extracted_debit_total_eur"]
            - extraction_financial["profile_debit_total_eur"]
        ),
        "panel_credit_difference_eur": panel_financial["credit_difference_eur"],
        "panel_debit_difference_eur": panel_financial["debit_difference_eur"],
    }
    counts = {
        "transaction_count": extraction["extracted_transaction_count"],
        "panel_rows": panel_table.num_rows,
        "feature_rows": feature_table.num_rows,
        "zero_activity_weeks": panel_metadata["zero_activity_week_count"],
        "customers_by_split": dict(
            Counter(
                row["split"]
                for row in pq.read_table(V2_SPLIT).to_pylist()
            )
        ),
        "transactions_by_split": extraction["transactions_by_split"],
        "panel_rows_by_split": panel_metadata["panel_rows_by_split"],
        "feature_rows_by_split": feature_summary["features"][
            "split_row_counts"
        ],
    }
    outputs = {
        "transactions": _output_record(
            sampled_transactions, extraction["extracted_transaction_count"]
        ),
        "customers": _output_record(sampled_customers, SAMPLE_SIZE),
        "panel": _output_record(panel_path, panel_table.num_rows),
        "features": _output_record(features_path, feature_table.num_rows),
    }
    old_hashes_after = {
        name: _sha256_file(Path(name)) for name in OLD_OUTPUT_HASHES
    }
    old_outputs_unchanged = old_hashes_before == old_hashes_after
    if not old_outputs_unchanged:
        raise ValueError("An original canonical preprocessing output changed")

    validation = {
        "input_fingerprints_match": True,
        "sample_5000_unique_customers": (
            extraction["validation"]["selected_customer_count"] == SAMPLE_SIZE
        ),
        "split_counts_exact": extraction["validation"]["split_counts_preserved"],
        "all_extracted_counts_match_profiles": extraction["validation"][
            "all_selected_customers_have_expected_count"
        ],
        "full_source_schema_and_rows_preserved": all(
            source_schema_validation[key]
            for key in (
                "schema_exact",
                "column_names_and_order_exact",
                "logical_types_and_nullability_exact",
                "physical_and_parquet_logical_metadata_exact",
                "all_20_column_values_and_row_order_exact",
            )
        ),
        "extracted_monetary_totals_match_profiles": (
            extraction_financial["mismatched_customer_count"] == 0
        ),
        "panel_calendar_and_features_validated": panel_validation[
            "target_week_alignment"
        ],
        "independent_feature_sample_passed": sample_audit["passed"],
        "counterfactual_leakage_test_passed": leakage["passed"],
        "repeated_build_passed": repeatability["passed"],
        "old_canonical_outputs_unchanged": old_outputs_unchanged,
    }
    if not all(validation.values()):
        raise ValueError(f"Comprehensive validation failed: {validation}")

    process_memory = _process_memory_bytes()
    runtime = {
        "extraction_wall_seconds": extraction["runtime"][
            "wall_elapsed_seconds"
        ],
        "panel_elapsed_seconds": panel_metadata["runtime"]["elapsed_seconds"],
        "feature_elapsed_seconds": feature_summary["runtime"]["elapsed_seconds"],
        "wall_elapsed_seconds": round(time.perf_counter() - started, 6),
        "process_lifetime_memory": process_memory,
    }
    summary = {
        "schema_version": "1.0",
        "status": "complete",
        "inputs": input_hashes,
        "counts": counts,
        "monetary_reconciliation": financial,
        "transaction_schema_validation": source_schema_validation,
        "features": {
            "predictor_count": len(feature_predictors),
            "allowed_predictors": feature_predictors,
            "validation_passed": True,
            "sample_audit": sample_audit,
            "leakage_counterfactual": leakage,
        },
        "repeatability": repeatability,
        "outputs": outputs,
        "runtime": runtime,
        "validation": validation,
        "old_outputs": {
            "hashes_before": old_hashes_before,
            "hashes_after": old_hashes_after,
            "unchanged": old_outputs_unchanged,
        },
        "limitations": [
            "All four output fingerprints matched in an independent repeated "
            "build, but byte-identical output may depend on the pinned runtime.",
            "Atomic publication is per file, not a fully transactional "
            "multi-file commit.",
            "Sampling and downstream evaluation use a fixed 5,000-customer "
            "subset of the eligible population.",
            "The dataset is synthetic and customer-disjoint evaluation does "
            "not establish future-year generalization.",
            "No model training, baseline evaluation, dashboard build or CSV "
            "conversion was performed.",
        ],
    }
    serialized = json.dumps(
        summary, ensure_ascii=False, indent=2, sort_keys=True
    ) + "\n"
    _write_text_atomic(json_report, serialized)
    _write_text_atomic(markdown_report, _render_markdown(summary))

    report_outputs = {
        "json_report": {
            "path": json_report.as_posix(),
            "sha256": _sha256_file(json_report),
        },
        "markdown_report": {
            "path": markdown_report.as_posix(),
            "sha256": _sha256_file(markdown_report),
        },
    }
    metadata_files = {}
    for key, path in (
        ("extraction_runtime", extraction_runtime_path),
        ("extraction_summary_json", extraction_summary_json_path),
        ("extraction_summary_markdown", extraction_summary_markdown_path),
        ("panel_metadata", panel_metadata_path),
        ("feature_runtime", feature_runtime_path),
        ("feature_summary_json", feature_summary_json_path),
        ("feature_summary_markdown", feature_summary_markdown_path),
    ):
        metadata_files[key] = {
            "file_name": path.name,
            "size_bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        }
    completion = {
        "schema_version": "1.0",
        "status": "complete",
        "outputs": outputs,
        "metadata_files": metadata_files,
        "reports": report_outputs,
        "validation": validation,
        "atomicity": (
            "Each output file is published atomically. The complete output set "
            "is not a transactional multi-file commit; this manifest is written "
            "last as the completion marker."
        ),
    }
    _write_text_atomic(
        completion_path,
        json.dumps(completion, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
    )
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Rebuild downstream preprocessing for resampling V2."
    )
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=V2_DIR)
    parser.add_argument("--json-report", type=Path, default=JSON_REPORT)
    parser.add_argument(
        "--markdown-report", type=Path, default=MARKDOWN_REPORT
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        summary = build_downstream(
            args.dataset_dir,
            args.output_dir,
            args.json_report,
            args.markdown_report,
            args.batch_size,
        )
    except (OSError, ValueError, KeyError, json.JSONDecodeError, pa.ArrowException) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Transactions: {summary['counts']['transaction_count']:,}")
    print(f"Panel rows: {summary['counts']['panel_rows']:,}")
    print(f"Feature rows: {summary['counts']['feature_rows']:,}")
    print(f"Panel SHA-256: {summary['outputs']['panel']['sha256']}")
    print(f"Feature SHA-256: {summary['outputs']['features']['sha256']}")
    print(f"Wall seconds: {summary['runtime']['wall_elapsed_seconds']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
