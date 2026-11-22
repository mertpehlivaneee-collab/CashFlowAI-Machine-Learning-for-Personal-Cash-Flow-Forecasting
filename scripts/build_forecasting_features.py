#!/usr/bin/env python3
"""Build leakage-safe weekly forecasting features from the frozen panel."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Sequence

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

try:
    from scripts.build_customer_profiles import (
        _process_memory_bytes,
        _sha256_file,
        _utf8_key,
        _write_parquet_atomic,
    )
    from scripts.build_weekly_cashflow import (
        BUILD_METADATA_PATH,
        MONEY_TOLERANCE,
        PANEL_PATH,
        PANEL_SCHEMA,
        STUDY_START,
        WEEK_COUNT,
        _write_text_atomic,
    )
    from scripts.extract_sampled_transactions import EXPECTED_SPLIT_SHA256
except ModuleNotFoundError:
    from build_customer_profiles import (
        _process_memory_bytes,
        _sha256_file,
        _utf8_key,
        _write_parquet_atomic,
    )
    from build_weekly_cashflow import (
        BUILD_METADATA_PATH,
        MONEY_TOLERANCE,
        PANEL_PATH,
        PANEL_SCHEMA,
        STUDY_START,
        WEEK_COUNT,
        _write_text_atomic,
    )
    from extract_sampled_transactions import EXPECTED_SPLIT_SHA256


V2_DIR = Path("data/interim/resampling_v2")
FEATURES_PATH = V2_DIR / "forecasting_features.parquet"
FEATURE_RUNTIME_PATH = V2_DIR / "forecasting_feature_runtime.json"
JSON_REPORT = V2_DIR / "feature_build_summary.json"
MARKDOWN_REPORT = V2_DIR / "feature_build_summary.md"
EXPECTED_CUSTOMERS = 5_000
EXPECTED_FEATURE_ROWS = 469_855
EXPECTED_FEATURE_ROWS_BY_SPLIT = {
    "train": 328_369,
    "validation": 70_609,
    "test": 70_877,
}
MIN_HISTORY_WEEKS = 8
LAST_ORIGIN_WEEK = WEEK_COUNT - 2
MONEY_TOLERANCE = 1e-8

FEATURE_SCHEMA = pa.schema(
    [
        pa.field("client_id", pa.string(), nullable=False),
        pa.field("split", pa.string(), nullable=False),
        pa.field("origin_week_index", pa.int16(), nullable=False),
        pa.field("origin_week_start", pa.date32(), nullable=False),
        pa.field("origin_week_end", pa.date32(), nullable=False),
        pa.field("target_week_index", pa.int16(), nullable=False),
        pa.field("target_week_start", pa.date32(), nullable=False),
        pa.field("target_week_end", pa.date32(), nullable=False),
        pa.field("history_week_count", pa.int16(), nullable=False),
        pa.field("lag_1_net_eur", pa.float64(), nullable=False),
        pa.field("lag_2_net_eur", pa.float64(), nullable=False),
        pa.field("lag_4_net_eur", pa.float64(), nullable=False),
        pa.field("lag_8_net_eur", pa.float64(), nullable=False),
        pa.field("rolling_2_mean_eur", pa.float64(), nullable=False),
        pa.field("rolling_4_mean_eur", pa.float64(), nullable=False),
        pa.field("rolling_8_mean_eur", pa.float64(), nullable=False),
        pa.field("rolling_8_std_eur", pa.float64(), nullable=False),
        pa.field("credit_sum_2_eur", pa.float64(), nullable=False),
        pa.field("credit_sum_4_eur", pa.float64(), nullable=False),
        pa.field("debit_sum_2_eur", pa.float64(), nullable=False),
        pa.field("debit_sum_4_eur", pa.float64(), nullable=False),
        pa.field("active_day_count_2w", pa.int16(), nullable=False),
        pa.field("active_week_count_8w", pa.int16(), nullable=False),
        pa.field("origin_week_of_year", pa.int16(), nullable=False),
        pa.field("origin_month", pa.int16(), nullable=False),
        pa.field("target_week_of_year", pa.int16(), nullable=False),
        pa.field("target_month", pa.int16(), nullable=False),
        pa.field("target_credit_eur", pa.float64(), nullable=False),
        pa.field("target_debit_eur", pa.float64(), nullable=False),
        pa.field("target_net_eur", pa.float64(), nullable=False),
    ]
)

ALLOWED_MODEL_PREDICTORS = (
    "lag_1_net_eur",
    "lag_2_net_eur",
    "lag_4_net_eur",
    "lag_8_net_eur",
    "rolling_2_mean_eur",
    "rolling_4_mean_eur",
    "rolling_8_mean_eur",
    "rolling_8_std_eur",
    "credit_sum_2_eur",
    "credit_sum_4_eur",
    "debit_sum_2_eur",
    "debit_sum_4_eur",
    "active_day_count_2w",
    "active_week_count_8w",
    "origin_week_of_year",
    "origin_month",
    "target_week_of_year",
    "target_month",
)
NON_PREDICTOR_COLUMNS = (
    "client_id",
    "split",
    "origin_week_index",
    "origin_week_start",
    "origin_week_end",
    "target_week_index",
    "target_week_start",
    "target_week_end",
    "history_week_count",
    "target_credit_eur",
    "target_debit_eur",
    "target_net_eur",
)


def _distribution(values: Sequence[float | int]) -> dict[str, Any]:
    ordered = sorted(values)
    if not ordered:
        return {
            "count": 0,
            "minimum": None,
            "p25": None,
            "median": None,
            "p75": None,
            "p95": None,
            "maximum": None,
            "mean": None,
        }

    def quantile(q: float) -> float:
        position = (len(ordered) - 1) * q
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        weight = position - lower
        return float(
            ordered[lower] * (1 - weight) + ordered[upper] * weight
        )

    return {
        "count": len(ordered),
        "minimum": ordered[0],
        "p25": quantile(0.25),
        "median": quantile(0.5),
        "p75": quantile(0.75),
        "p95": quantile(0.95),
        "maximum": ordered[-1],
        "mean": statistics.fmean(ordered),
    }


def _validate_panel(panel: pa.Table, expected_customers: int) -> None:
    if panel.schema != PANEL_SCHEMA:
        raise ValueError("Customer-week panel schema differs from the frozen schema")
    if panel.num_rows == 0:
        raise ValueError("Customer-week panel is empty")

    weeks_by_customer: dict[str, set[int]] = defaultdict(set)
    split_by_customer: dict[str, str] = {}
    for row in panel.to_pylist():
        client_id = row["client_id"]
        if not client_id or not client_id.strip():
            raise ValueError("Customer-week panel contains a blank customer ID")
        week_index = row["week_index"]
        if week_index < 0 or week_index >= WEEK_COUNT:
            raise ValueError(
                f"Customer-week panel contains week_index outside 0-{WEEK_COUNT - 1}"
            )
        expected_start = STUDY_START + timedelta(days=7 * week_index)
        expected_end = expected_start + timedelta(days=6)
        if row["week_start"] != expected_start:
            raise ValueError("week_start does not agree with week_index")
        if row["week_end"] != expected_end:
            raise ValueError("week_end does not agree with week_index")
        if row["week_start"].weekday() != 0:
            raise ValueError("week_start must be a Monday")
        if row["week_end"].weekday() != 6:
            raise ValueError("week_end must be a Sunday")

        prior_split = split_by_customer.get(client_id)
        if prior_split is not None and prior_split != row["split"]:
            raise ValueError("A customer has conflicting split assignments")
        split_by_customer[client_id] = row["split"]
        customer_weeks = weeks_by_customer[client_id]
        if week_index in customer_weeks:
            raise ValueError("Customer-week panel contains duplicate keys")
        customer_weeks.add(week_index)

    if len(weeks_by_customer) != expected_customers:
        raise ValueError(
            f"Customer-week panel does not contain exactly "
            f"{expected_customers:,} customers"
        )
    for weeks in weeks_by_customer.values():
        if weeks != set(range(min(weeks), WEEK_COUNT)):
            raise ValueError(
                "Customer-week panel is not a contiguous observed history"
            )


def _group_panel_rows(
    panel: pa.Table,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str]]:
    columns = panel.to_pydict()
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    split_by_customer: dict[str, str] = {}
    for index in range(panel.num_rows):
        row = {name: columns[name][index] for name in panel.schema.names}
        client_id = row["client_id"]
        if client_id in split_by_customer and split_by_customer[client_id] != row["split"]:
            raise ValueError("A customer has conflicting split assignments")
        split_by_customer[client_id] = row["split"]
        grouped[client_id].append(row)
    return grouped, split_by_customer


def _stddev_population(values: Sequence[float]) -> float:
    mean = math.fsum(values) / len(values)
    variance = math.fsum((value - mean) ** 2 for value in values) / len(values)
    return math.sqrt(max(variance, 0.0))


def build_feature_records(
    grouped: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for client_id in sorted(grouped, key=_utf8_key):
        rows = grouped[client_id]
        rows.sort(key=lambda row: row["week_index"])
        first_week = rows[0]["week_index"]
        expected_weeks = list(range(first_week, WEEK_COUNT))
        if [row["week_index"] for row in rows] != expected_weeks:
            raise ValueError("Customer-week panel is not a contiguous observed history")
        split = rows[0]["split"]
        by_week = {row["week_index"]: row for row in rows}

        for origin_week in range(
            first_week + MIN_HISTORY_WEEKS - 1,
            LAST_ORIGIN_WEEK + 1,
        ):
            target_week = origin_week + 1
            origin = by_week[origin_week]
            target = by_week[target_week]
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
            active_weeks = sum(
                by_week[origin_week - offset]["transaction_count"] > 0
                for offset in range(8)
            )

            records.append(
                {
                    "client_id": client_id,
                    "split": split,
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
                    "active_week_count_8w": active_weeks,
                    "origin_week_of_year": origin["week_start"].isocalendar().week,
                    "origin_month": origin["week_start"].month,
                    "target_week_of_year": target["week_start"].isocalendar().week,
                    "target_month": target["week_start"].month,
                    "target_credit_eur": target["weekly_credit_eur"],
                    "target_debit_eur": target["weekly_debit_eur"],
                    "target_net_eur": target["weekly_net_eur"],
                }
            )
    return records


def validate_features(
    table: pa.Table,
    panel: pa.Table,
    expected_rows: int = EXPECTED_FEATURE_ROWS,
    expected_split_rows: dict[str, int] | None = None,
    expected_customers: int = EXPECTED_CUSTOMERS,
) -> dict[str, Any]:
    if table.schema != FEATURE_SCHEMA:
        raise ValueError("Feature schema mismatch")
    if table.num_rows != expected_rows:
        raise ValueError(
            f"Feature row count differs: {table.num_rows}, expected "
            f"{expected_rows}"
        )
    split_counts = Counter(table.column("split").to_pylist())
    split_expectation = expected_split_rows or EXPECTED_FEATURE_ROWS_BY_SPLIT
    if (
        set(split_counts) - set(split_expectation)
        or any(
            split_counts.get(split, 0) != expected
            for split, expected in split_expectation.items()
        )
    ):
        raise ValueError(f"Feature split row counts differ: {dict(split_counts)}")
    customers = set(table.column("client_id").to_pylist())
    if len(customers) != expected_customers:
        raise ValueError(
            f"Feature table does not contain exactly "
            f"{expected_customers:,} customers"
        )
    customers_by_split: dict[str, set[str]] = defaultdict(set)
    for client_id, split in zip(
        table.column("client_id").to_pylist(),
        table.column("split").to_pylist(),
    ):
        customers_by_split[split].add(client_id)
    if not set(ALLOWED_MODEL_PREDICTORS).isdisjoint(
        {
            "client_id",
            "split",
            "target_credit_eur",
            "target_debit_eur",
            "target_net_eur",
        }
    ):
        raise ValueError("Forbidden target or identity field in predictor list")

    required_columns = list(ALLOWED_MODEL_PREDICTORS) + ["target_net_eur"]
    for name in required_columns:
        column = table.column(name)
        if column.null_count:
            raise ValueError(f"Required feature or target has nulls: {name}")
        if pa.types.is_floating(column.type):
            invalid = pc.sum(
                pc.cast(pc.invert(pc.is_finite(column)), pa.int64())
            ).as_py()
            if invalid:
                raise ValueError(f"Non-finite values in {name}")
    if pc.any(
        pc.not_equal(
            table.column("target_week_index"),
            pc.add(table.column("origin_week_index"), 1),
        )
    ).as_py():
        raise ValueError("Target week is not origin week + 1")
    if pc.any(
        pc.less(
            table.column("history_week_count"),
            MIN_HISTORY_WEEKS,
        )
    ).as_py():
        raise ValueError("Feature table includes incomplete history")

    # Direct target reconciliation from the panel without joining future values
    # into predictors.
    panel_columns = panel.to_pydict()
    panel_lookup: dict[tuple[str, str, int], float] = {}
    for index in range(panel.num_rows):
        key = (
            panel_columns["client_id"][index],
            panel_columns["week_index"][index],
        )
        panel_lookup[("credit", *key)] = panel_columns["weekly_credit_eur"][index]
        panel_lookup[("debit", *key)] = panel_columns["weekly_debit_eur"][index]
        panel_lookup[("net", *key)] = panel_columns["weekly_net_eur"][index]
    for row in table.select(
        [
            "client_id",
            "target_week_index",
            "target_credit_eur",
            "target_debit_eur",
            "target_net_eur",
        ]
    ).to_pylist():
        credit = panel_lookup[("credit", row["client_id"], row["target_week_index"])]
        debit = panel_lookup[("debit", row["client_id"], row["target_week_index"])]
        net = panel_lookup[("net", row["client_id"], row["target_week_index"])]
        if (
            abs(credit - row["target_credit_eur"]) > MONEY_TOLERANCE
            or abs(debit - row["target_debit_eur"]) > MONEY_TOLERANCE
            or abs(net - row["target_net_eur"]) > MONEY_TOLERANCE
        ):
            raise ValueError("Target values differ from the weekly panel")

    return {
        "split_customer_counts": {
            split: len(customers_by_split.get(split, set()))
            for split in ("train", "validation", "test")
        },
        "split_row_counts": {
            split: split_counts.get(split, 0)
            for split in ("train", "validation", "test")
        },
        "feature_row_count": table.num_rows,
        "target_week_alignment": True,
        "complete_history_only": True,
        "required_model_values_complete": True,
        "allowed_model_predictors": list(ALLOWED_MODEL_PREDICTORS),
        "non_predictor_columns": list(NON_PREDICTOR_COLUMNS),
    }


def build_forecasting_features(
    panel_path: Path = PANEL_PATH,
    build_metadata_path: Path = BUILD_METADATA_PATH,
    features_path: Path = FEATURES_PATH,
    runtime_path: Path = FEATURE_RUNTIME_PATH,
    json_report: Path = JSON_REPORT,
    markdown_report: Path = MARKDOWN_REPORT,
    expected_customers: int = EXPECTED_CUSTOMERS,
    expected_feature_rows: int = EXPECTED_FEATURE_ROWS,
    expected_split_rows: dict[str, int] | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    if not build_metadata_path.is_file():
        raise ValueError("Weekly panel build metadata is missing")
    panel_metadata = json.loads(
        build_metadata_path.read_text(encoding="utf-8")
    )
    actual_panel_hash = _sha256_file(panel_path)
    if actual_panel_hash != panel_metadata["panel"]["sha256"]:
        raise ValueError("Weekly panel fingerprint differs from build metadata")
    panel = pq.read_table(panel_path)
    _validate_panel(panel, expected_customers)

    grouped, split_by_customer = _group_panel_rows(panel)
    records = build_feature_records(grouped)
    feature_table = pa.Table.from_pylist(records, schema=FEATURE_SCHEMA)
    validation = validate_features(
        feature_table,
        panel,
        expected_rows=expected_feature_rows,
        expected_split_rows=expected_split_rows,
        expected_customers=expected_customers,
    )
    _write_parquet_atomic(feature_table, features_path)
    feature_hash = _sha256_file(features_path)
    elapsed = time.perf_counter() - started

    target_values = feature_table.column("target_net_eur").to_pylist()
    runtime = {
        "elapsed_seconds": round(elapsed, 6),
        "elapsed_measurement_start": (
            "build_forecasting_features entry, before panel metadata loading, "
            "fingerprint validation and panel loading"
        ),
        "elapsed_measurement_end": (
            "after feature Parquet publication and output fingerprint "
            "calculation; excludes runtime and report publication"
        ),
        "process_lifetime_memory": _process_memory_bytes(),
        "process_lifetime_memory_scope": (
            "Process-lifetime memory counters, including "
            "PeakWorkingSetSize; these are not stage-specific measurements."
        ),
    }
    _write_text_atomic(
        runtime_path,
        json.dumps(runtime, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    summary = {
        "schema_version": "1.0",
        "input_fingerprints": panel_metadata["input_fingerprints"],
        "panel_build": panel_metadata,
        "features": {
            "file_name": features_path.name,
            "size_bytes": features_path.stat().st_size,
            "sha256": feature_hash,
            "row_count": feature_table.num_rows,
            "schema": [
                {
                    "name": field.name,
                    "type": str(field.type),
                    "nullable": field.nullable,
                }
                for field in FEATURE_SCHEMA
            ],
            "target_distribution": _distribution(target_values),
            "split_row_counts": validation["split_row_counts"],
            "allowed_model_predictors": validation["allowed_model_predictors"],
            "non_predictor_columns": validation["non_predictor_columns"],
        },
        "validation": validation,
        "runtime": runtime,
        "limitations": [
            "The analysis covers the fixed 5,000-customer sample, not the full "
            "eligible population.",
            "Customer-disjoint evaluation does not establish future-year "
            "generalization.",
            "The source dataset is synthetic.",
            "No models, baselines, dashboard features or CSV exports were "
            "created.",
            "Companion JSON and Markdown files are individually atomic. "
            "Publication across multiple companion files is not transactional.",
        ],
    }
    _write_reports(summary, json_report, markdown_report)
    return summary


def _write_reports(
    summary: dict[str, Any],
    json_report: Path,
    markdown_report: Path,
) -> None:
    """Publish each report atomically; the report set is not transactional."""

    _write_text_atomic(
        json_report,
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
    )
    panel_build = summary["panel_build"]
    target = summary["features"]["target_distribution"]
    lines = [
        "# Weekly Cash-Flow Preprocessing Summary",
        "",
        "## Inputs",
        "",
    ]
    for key, value in summary["input_fingerprints"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(
        [
            "",
            "## Customer-week panel",
            "",
            f"- Rows: {panel_build['panel']['row_count']:,}",
            f"- Transactions represented: {panel_build['transaction_count']:,}",
            f"- Zero-activity weeks: "
            f"{panel_build['zero_activity_week_count']:,}",
            f"- Active weeks: {panel_build['active_week_count']:,}",
            f"- Weekly credit total: "
            f"{panel_build['weekly_credit_total_eur']:.6f} EUR",
            f"- Weekly debit total: "
            f"{panel_build['weekly_debit_total_eur']:.6f} EUR",
            f"- Weekly net total: "
            f"{panel_build['weekly_net_total_eur']:.6f} EUR",
            f"- Train rows: {panel_build['panel_rows_by_split']['train']:,}",
            f"- Validation rows: "
            f"{panel_build['panel_rows_by_split']['validation']:,}",
            f"- Test rows: {panel_build['panel_rows_by_split']['test']:,}",
            f"- SHA-256: `{panel_build['panel']['sha256']}`",
            "",
            "## Feature/target dataset",
            "",
            f"- Rows: {summary['features']['row_count']:,}",
            f"- Train rows: {summary['features']['split_row_counts']['train']:,}",
            f"- Validation rows: "
            f"{summary['features']['split_row_counts']['validation']:,}",
            f"- Test rows: {summary['features']['split_row_counts']['test']:,}",
            f"- Target mean: {target['mean']:.6f}",
            f"- Target median: {target['median']:.6f}",
            f"- Target range: {target['minimum']:.6f} to "
            f"{target['maximum']:.6f}",
            f"- SHA-256: `{summary['features']['sha256']}`",
            "",
            "## Leakage safeguards",
            "",
            f"- Target alignment verified: "
            f"{summary['validation']['target_week_alignment']}",
            f"- Complete history only: "
            f"{summary['validation']['complete_history_only']}",
            f"- Required predictor/target values complete: "
            f"{summary['validation']['required_model_values_complete']}",
            "",
            "Allowed model predictors:",
            "",
        ]
    )
    lines.extend(
        f"- `{name}`" for name in summary["features"]["allowed_model_predictors"]
    )
    lines.extend(
        [
            "",
            "Customer identity, split and all target diagnostics are explicitly "
            "excluded from the predictor list.",
            "",
            "## Duplicate and precision controls",
            "",
            f"- Repeated transaction IDs preserved: "
            f"{panel_build['duplicate_id_diagnostics']['repeated_transaction_ids']}",
            f"- Repeated-ID rows preserved: "
            f"{panel_build['duplicate_id_diagnostics']['rows_in_repeated_id_groups']}",
            f"- Exact duplicate full-row groups: "
            f"{panel_build['duplicate_id_diagnostics']['exact_duplicate_full_row_groups']}",
            f"- Credit reconciliation difference EUR: "
            f"{panel_build['monetary_reconciliation']['credit_difference_eur']}",
            f"- Debit reconciliation difference EUR: "
            f"{panel_build['monetary_reconciliation']['debit_difference_eur']}",
            "",
            "## Runtime",
            "",
            f"- Panel elapsed seconds: "
            f"{panel_build['runtime']['elapsed_seconds']:.6f}",
            f"- Panel timing starts: "
            f"{panel_build['runtime']['elapsed_measurement_start']}",
            f"- Panel timing ends: "
            f"{panel_build['runtime']['elapsed_measurement_end']}",
            f"- Feature elapsed seconds: "
            f"{summary['runtime']['elapsed_seconds']:.6f}",
            f"- Feature timing starts: "
            f"{summary['runtime']['elapsed_measurement_start']}",
            f"- Feature timing ends: "
            f"{summary['runtime']['elapsed_measurement_end']}",
            f"- Process-lifetime peak working-set bytes: "
            f"{(summary['runtime'].get('process_lifetime_memory') or {}).get('peak_working_set_bytes')}",
            f"- Memory scope: "
            f"{summary['runtime']['process_lifetime_memory_scope']}",
            "",
            "## Limitations",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in summary["limitations"])
    lines.append("")
    _write_text_atomic(markdown_report, "\n".join(lines))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build leakage-safe next-week cash-flow forecasting features."
    )
    parser.add_argument("--panel", type=Path, default=PANEL_PATH)
    parser.add_argument(
        "--build-metadata", type=Path, default=BUILD_METADATA_PATH
    )
    parser.add_argument("--features", type=Path, default=FEATURES_PATH)
    parser.add_argument("--runtime", type=Path, default=FEATURE_RUNTIME_PATH)
    parser.add_argument("--json-report", type=Path, default=JSON_REPORT)
    parser.add_argument("--markdown-report", type=Path, default=MARKDOWN_REPORT)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        summary = build_forecasting_features(
            args.panel,
            args.build_metadata,
            args.features,
            args.runtime,
            args.json_report,
            args.markdown_report,
        )
    except (OSError, ValueError, KeyError, json.JSONDecodeError, pa.ArrowException) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Feature rows: {summary['features']['row_count']:,}")
    print(
        "Split rows: "
        f"{summary['features']['split_row_counts']['train']:,}/"
        f"{summary['features']['split_row_counts']['validation']:,}/"
        f"{summary['features']['split_row_counts']['test']:,}"
    )
    print(f"Feature SHA-256: {summary['features']['sha256']}")
    print(f"Elapsed seconds: {summary['runtime']['elapsed_seconds']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
