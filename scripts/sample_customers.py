#!/usr/bin/env python3
"""Create the deterministic 5,000-customer sample and fixed split manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import date, datetime
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Sequence

import pyarrow as pa
import pyarrow.parquet as pq

try:
    from scripts.build_customer_profiles import (
        PROFILE_SCHEMA,
        SAMPLE_SIZE,
        SEED,
        _canonical_json,
        _process_memory_bytes,
        _sha256_file,
        _utf8_key,
        _write_parquet_atomic,
        activity_band,
        assign_transaction_tiers,
        propose_allocations,
    )
except ModuleNotFoundError:
    from build_customer_profiles import (
        PROFILE_SCHEMA,
        SAMPLE_SIZE,
        SEED,
        _canonical_json,
        _process_memory_bytes,
        _sha256_file,
        _utf8_key,
        _write_parquet_atomic,
        activity_band,
        assign_transaction_tiers,
        propose_allocations,
    )


PROFILE_PATH = Path("data/interim/customer_profiles.parquet")
PROFILE_SHA256 = (
    "3a02ed2ea5decfe3e32e844140ec1c5850e05271dda6fbfb2d274d19421ef894"
)
EXPECTED_PROFILE_ROWS = 200_000
EXPECTED_ELIGIBLE_COUNT = 189_608
SAMPLE_MANIFEST = Path("data/interim/sample_manifest.parquet")
SPLIT_MANIFEST = Path("data/interim/split_manifest.parquet")
RUNTIME_REPORT = Path("data/interim/sampling_runtime.json")
JSON_REPORT = Path("reports/data_inspection/sampling_summary.json")
MARKDOWN_REPORT = Path("reports/data_inspection/sampling_summary.md")
CONFIG_VERSION = "1.0"
SPLITS = ("train", "validation", "test")
SPLIT_TOTALS = {"train": 3_500, "validation": 750, "test": 750}
TIER_ORDER = ("low", "medium", "high")
BAND_ORDER = ("full", "near_full", "partial")
STRATUM_ORDER = tuple(
    f"{tier}|{band}" for tier in TIER_ORDER for band in BAND_ORDER
)
REVIEWED_ALLOCATIONS = {
    "low|full": 101,
    "low|near_full": 783,
    "low|partial": 783,
    "medium|full": 645,
    "medium|near_full": 896,
    "medium|partial": 126,
    "high|full": 1_183,
    "high|near_full": 447,
    "high|partial": 36,
}
SAMPLE_SCHEMA = pa.schema(
    [
        pa.field("client_id", pa.string(), nullable=False),
        pa.field("transaction_tier", pa.string(), nullable=False),
        pa.field("activity_band", pa.string(), nullable=False),
        pa.field("stratum", pa.string(), nullable=False),
        pa.field("sampling_rank", pa.int16(), nullable=False),
    ]
)
SPLIT_SCHEMA = pa.schema(
    [
        pa.field("client_id", pa.string(), nullable=False),
        pa.field("stratum", pa.string(), nullable=False),
        pa.field("split", pa.string(), nullable=False),
    ]
)


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sample_rank_key(record: dict[str, Any]) -> tuple[str, bytes]:
    return (
        _sha256_text(f"{SEED}|sample|{record['client_id']}"),
        _utf8_key(record["client_id"]),
    )


def _partition_rank_key(record: dict[str, Any]) -> tuple[str, bytes]:
    return (
        _sha256_text(f"{SEED}|partition|{record['client_id']}"),
        _utf8_key(record["client_id"]),
    )


def verify_profile(
    path: Path,
    expected_sha256: str,
    expected_rows: int,
) -> tuple[pa.Table, str]:
    if not path.is_file():
        raise ValueError(f"Profile input not found: {path}")
    actual_hash = _sha256_file(path)
    if actual_hash != expected_sha256:
        raise ValueError(
            "Customer profile fingerprint mismatch: "
            f"expected {expected_sha256}, got {actual_hash}"
        )
    parquet_file = pq.ParquetFile(path)
    if parquet_file.schema_arrow != PROFILE_SCHEMA:
        raise ValueError("Customer profile schema does not match expected schema")
    table = parquet_file.read()
    if table.num_rows != expected_rows:
        raise ValueError(
            f"Profile row-count mismatch: expected {expected_rows}, "
            f"got {table.num_rows}"
        )
    identifiers = table.column("client_id").to_pylist()
    if any(value is None for value in identifiers):
        raise ValueError("Customer profile contains null customer IDs")
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Customer profile contains duplicate customer IDs")
    if any(value is None for value in table.column("segment").to_pylist()):
        raise ValueError("Customer profile contains null segment values")
    return table, actual_hash


def prepare_population(
    records: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int], list[dict[str, Any]]]:
    eligible = [record for record in records if bool(record["eligible"])]
    assigned, tie_boundaries = assign_transaction_tiers(eligible)
    for record in assigned:
        record["activity_band"] = activity_band(record["active_complete_weeks"])
        record["stratum"] = (
            f"{record['transaction_tier']}|{record['activity_band']}"
        )
    population_counts = {
        stratum: sum(record["stratum"] == stratum for record in assigned)
        for stratum in STRATUM_ORDER
    }
    quotas = propose_allocations(population_counts, SAMPLE_SIZE)
    if quotas != REVIEWED_ALLOCATIONS:
        raise ValueError(
            "Computed proportional allocation does not match reviewed quotas: "
            f"computed={quotas}, reviewed={REVIEWED_ALLOCATIONS}"
        )
    return assigned, quotas, tie_boundaries


def select_customers(
    assigned_population: Sequence[dict[str, Any]],
    quotas: dict[str, int],
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for stratum in STRATUM_ORDER:
        candidates = sorted(
            (
                record
                for record in assigned_population
                if record["stratum"] == stratum
            ),
            key=_sample_rank_key,
        )
        quota = quotas[stratum]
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
) -> list[tuple[tuple[int, int, int], Fraction]]:
    ideals = [
        Fraction(quota * SPLIT_TOTALS[split], total_sample_size)
        for split in SPLITS
    ]
    floors = [math_floor for math_floor in (int(value) for value in ideals)]
    options: list[tuple[tuple[int, int, int], Fraction]] = []
    for train in range(floors[0], floors[0] + 3):
        for validation in range(floors[1], floors[1] + 3):
            test = quota - train - validation
            if test < 0:
                continue
            allocation = (train, validation, test)
            if max(abs(allocation[index] - ideals[index]) for index in range(3)) > 2:
                continue
            cost = sum(
                (Fraction(allocation[index]) - ideals[index]) ** 2
                for index in range(3)
            )
            options.append((allocation, cost))
    return sorted(options, key=lambda item: item[0])


def allocate_partition_quotas(
    quotas: dict[str, int],
    split_totals: dict[str, int] = SPLIT_TOTALS,
) -> dict[str, dict[str, int]]:
    """Minimise squared deviation with exact stratum and partition totals."""

    total_sample_size = sum(quotas.values())
    if total_sample_size != sum(split_totals.values()):
        raise ValueError("Stratum quotas and split totals differ")
    if any(quotas[key] < 0 for key in quotas):
        raise ValueError("Stratum quotas must be nonnegative")
    if sum(split_totals.values()) != SAMPLE_SIZE:
        expected = {
            "train": split_totals.get("train"),
            "validation": split_totals.get("validation"),
            "test": split_totals.get("test"),
        }
        if expected != SPLIT_TOTALS:
            raise ValueError(
                "Non-standard split totals are not supported by this Stage 03C CLI"
            )

    states: dict[tuple[int, int], tuple[Fraction, tuple[tuple[int, int, int], ...]]] = {
        (0, 0): (Fraction(0), ())
    }
    for stratum in STRATUM_ORDER:
        options = _row_split_options(quotas[stratum], total_sample_size)
        next_states: dict[
            tuple[int, int],
            tuple[Fraction, tuple[tuple[int, int, int], ...]],
        ] = {}
        for (validation_total, test_total), (
            cost_so_far,
            previous_allocations,
        ) in states.items():
            for allocation, option_cost in options:
                new_validation = validation_total + allocation[1]
                new_test = test_total + allocation[2]
                if (
                    new_validation > split_totals["validation"]
                    or new_test > split_totals["test"]
                ):
                    continue
                new_cost = cost_so_far + option_cost
                key = (new_validation, new_test)
                candidate = (new_cost, previous_allocations + (allocation,))
                current = next_states.get(key)
                if current is None or candidate[0] < current[0] or (
                    candidate[0] == current[0]
                    and candidate[1] < current[1]
                ):
                    next_states[key] = candidate
        states = next_states

    target_state = (split_totals["validation"], split_totals["test"])
    if target_state not in states:
        raise ValueError("No exact constrained partition allocation exists")
    _, allocations = states[target_state]
    result = {
        stratum: {
            split: allocation[index]
            for index, split in enumerate(SPLITS)
        }
        for stratum, allocation in zip(STRATUM_ORDER, allocations)
    }
    if any(
        sum(result[stratum].values()) != quotas[stratum]
        for stratum in STRATUM_ORDER
    ):
        raise AssertionError("Stratum row totals are inconsistent")
    if {
        split: sum(result[stratum][split] for stratum in STRATUM_ORDER)
        for split in SPLITS
    } != split_totals:
        raise AssertionError("Global partition totals are inconsistent")
    return result


def assign_partitions(
    selected: Sequence[dict[str, Any]],
    partition_quotas: dict[str, dict[str, int]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    split_manifest: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    split_order = {split: index for index, split in enumerate(SPLITS)}
    for stratum in STRATUM_ORDER:
        candidates = sorted(
            (record for record in selected if record["stratum"] == stratum),
            key=_partition_rank_key,
        )
        offset = 0
        for split in SPLITS:
            count = partition_quotas[stratum][split]
            for record in candidates[offset : offset + count]:
                split_manifest.append(
                    {
                        "client_id": record["client_id"],
                        "stratum": stratum,
                        "split": split,
                    }
                )
            offset += count
        if offset != len(candidates):
            raise AssertionError("Partition quotas do not cover the sampled stratum")

    split_assignments = {
        record["client_id"]: record["split"] for record in split_manifest
    }
    for record in selected:
        sample_rows.append(
            {
                "client_id": record["client_id"],
                "transaction_tier": record["transaction_tier"],
                "activity_band": record["activity_band"],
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
    split_manifest.sort(
        key=lambda record: (
            split_order[record["split"]],
            STRATUM_ORDER.index(record["stratum"]),
            _utf8_key(record["client_id"]),
        )
    )
    return sample_rows, split_manifest


def _metric_distribution(
    population: Sequence[dict[str, Any]],
    sample: Sequence[dict[str, Any]],
    field: str,
) -> dict[str, Any]:
    function = _distribution
    return {
        "population": function([record[field] for record in population]),
        "sample": function([record[field] for record in sample]),
    }


def _distribution(values: Sequence[float | int]) -> dict[str, Any]:
    ordered = sorted(values)
    if not ordered:
        return {
            "count": 0,
            "minimum": None,
            "p25": None,
            "median": None,
            "p75": None,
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
        "maximum": ordered[-1],
        "mean": statistics.fmean(ordered),
    }


def validate_manifests(
    profile_records: Sequence[dict[str, Any]],
    selected: Sequence[dict[str, Any]],
    split_rows: Sequence[dict[str, Any]],
    quotas: dict[str, int],
) -> dict[str, Any]:
    profile_ids = {record["client_id"] for record in profile_records}
    eligible_ids = {
        record["client_id"] for record in profile_records if record["eligible"]
    }
    sample_ids = [record["client_id"] for record in selected]
    split_ids = [record["client_id"] for record in split_rows]
    split_counts = Counter(record["split"] for record in split_rows)
    sample_stratum_counts = Counter(record["stratum"] for record in selected)

    duplicated_sample_ids = len(sample_ids) - len(set(sample_ids))
    duplicate_split_ids = len(split_ids) - len(set(split_ids))
    missing_from_profile = sorted(set(sample_ids) - profile_ids)
    ineligible_sampled = sorted(set(sample_ids) - eligible_ids)
    partition_sets = {
        split: {
            record["client_id"]
            for record in split_rows
            if record["split"] == split
        }
        for split in SPLITS
    }
    overlaps = {
        f"{left}-{right}": len(partition_sets[left] & partition_sets[right])
        for left, right in (
            ("train", "validation"),
            ("train", "test"),
            ("validation", "test"),
        )
    }

    checks = {
        "sample_size_exactly_5000": len(selected) == SAMPLE_SIZE,
        "all_sampled_customers_are_eligible": not ineligible_sampled,
        "no_duplicate_sample_ids": duplicated_sample_ids == 0,
        "all_sample_ids_exist_in_profile": not missing_from_profile,
        "sample_stratum_quotas_match": (
            dict(sample_stratum_counts) == quotas
        ),
        "split_size_3500_750_750": split_counts == Counter(SPLIT_TOTALS),
        "no_partition_overlap": all(value == 0 for value in overlaps.values()),
        "partition_union_equals_sample": set(split_ids) == set(sample_ids),
        "no_duplicate_partition_ids": duplicate_split_ids == 0,
        "split_manifest_has_5000_rows": len(split_rows) == SAMPLE_SIZE,
    }
    return {
        "checks": checks,
        "passed": all(checks.values()),
        "sample_stratum_counts": dict(sample_stratum_counts),
        "split_counts": dict(split_counts),
        "overlap_counts": overlaps,
        "duplicate_sample_id_count": duplicated_sample_ids,
        "duplicate_partition_id_count": duplicate_split_ids,
        "sample_ids_missing_from_profile": len(missing_from_profile),
        "sampled_ineligible_customer_count": len(ineligible_sampled),
    }


def _profile_records(table: pa.Table) -> list[dict[str, Any]]:
    return table.to_pylist()


def _build_summary(
    profile_hash: str,
    population: Sequence[dict[str, Any]],
    selected: Sequence[dict[str, Any]],
    quotas: dict[str, int],
    partition_quotas: dict[str, dict[str, int]],
    split_rows: Sequence[dict[str, Any]],
    validation: dict[str, Any],
    sample_hash: str,
    split_hash: str,
    runtime: dict[str, Any],
    tie_boundaries: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    population_counts = {
        stratum: sum(record["stratum"] == stratum for record in population)
        for stratum in STRATUM_ORDER
    }
    sample_counts = Counter(record["stratum"] for record in selected)
    split_table = {}
    for stratum in STRATUM_ORDER:
        split_counts = Counter(
            record["split"]
            for record in split_rows
            if record["stratum"] == stratum
        )
        split_table[stratum] = {
            "population": population_counts[stratum],
            "sample": quotas[stratum],
            **{
                split: partition_quotas[stratum][split]
                for split in SPLITS
            },
        }
    config = {
        "config_version": CONFIG_VERSION,
        "profile_sha256": profile_hash,
        "seed": SEED,
        "sample_size": SAMPLE_SIZE,
        "split_totals": SPLIT_TOTALS,
        "stratum_order": STRATUM_ORDER,
        "activity_bands": {
            "full": [104, 104],
            "near_full": [98, 103],
            "partial": [26, 97],
        },
        "sample_rank_rule": "SHA-256('202401|sample|' + client_id)",
        "partition_rank_rule": "SHA-256('202401|partition|' + client_id)",
    }
    return {
        "schema_version": "1.0",
        "sampling_config": config,
        "config_sha256": hashlib.sha256(_canonical_json(config)).hexdigest(),
        "algorithms": {
            "sampling": (
                "Recompute proportional quotas with deterministic "
                "largest-remainder apportionment. Within each stratum, sort by "
                "SHA-256('202401|sample|' + client_id), then UTF-8 client_id, "
                "and take the quota without replacement."
            ),
            "partition_allocation": (
                "Find deterministic nonnegative integer allocations with exact "
                "stratum row sums and exact 3500/750/750 column totals while "
                "minimising squared deviation from each stratum's ideal "
                "70/15/15 allocation. Equal-cost solutions use lexicographic "
                "stratum and train/validation/test order."
            ),
            "partition_assignment": (
                "Within each stratum, sort sampled customers by "
                "SHA-256('202401|partition|' + client_id), then UTF-8 "
                "client_id, and allocate in train, validation, test order."
            ),
        },
        "source_profile_sha256": profile_hash,
        "population_eligible_count": len(population),
        "sample_size": len(selected),
        "split_totals": dict(Counter(record["split"] for record in split_rows)),
        "strata": split_table,
        "representativeness": {
            "transaction_count": _metric_distribution(
                population, selected, "transaction_count"
            ),
            "active_complete_weeks": _metric_distribution(
                population, selected, "active_complete_weeks"
            ),
            "observed_history_days": _metric_distribution(
                population, selected, "observed_history_days"
            ),
        },
        "validation": validation,
        "identical_transaction_counts_spanning_tiers": list(tie_boundaries),
        "manifests": {
            "sample": {
                "file_name": SAMPLE_MANIFEST.name,
                "sha256": sample_hash,
            },
            "split": {
                "file_name": SPLIT_MANIFEST.name,
                "sha256": split_hash,
            },
        },
        "runtime": runtime,
        "limitations": [
            "The sample contains 5,000 of 189,608 eligible customers and is "
            "not the complete eligible population.",
            "Customer-disjoint splits support unseen-customer evaluation, not "
            "future-year generalization.",
            "The transaction and profile sources are synthetic.",
            "No transaction extraction, weekly panel, CSV conversion or model "
            "training was performed in this stage.",
        ],
    }


def _render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Deterministic Customer Sampling Summary",
        "",
        "## Configuration",
        "",
        f"- Seed: `{SEED}`",
        f"- Eligible population: "
        f"{summary['population_eligible_count']:,}",
        f"- Sample size: {summary['sample_size']:,}",
        f"- Train: {summary['split_totals']['train']:,}",
        f"- Validation: {summary['split_totals']['validation']:,}",
        f"- Test: {summary['split_totals']['test']:,}",
        f"- Source profile SHA-256: "
        f"`{summary['source_profile_sha256']}`",
        f"- Sample manifest SHA-256: "
        f"`{summary['manifests']['sample']['sha256']}`",
        f"- Split manifest SHA-256: "
        f"`{summary['manifests']['split']['sha256']}`",
        "",
        "## Algorithms",
        "",
        f"- Sampling: {summary['algorithms']['sampling']}",
        f"- Partition allocation: "
        f"{summary['algorithms']['partition_allocation']}",
        f"- Partition assignment: "
        f"{summary['algorithms']['partition_assignment']}",
        "",
        "## Nine-Strata Split",
        "",
        "| Stratum | Population | Sample | Train | Validation | Test |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for stratum, values in summary["strata"].items():
        lines.append(
            f"| `{stratum}` | {values['population']:,} | "
            f"{values['sample']:,} | {values['train']:,} | "
            f"{values['validation']:,} | {values['test']:,} |"
        )

    ties = summary["identical_transaction_counts_spanning_tiers"]
    lines.extend(
        [
            "",
            "## Tier-boundary ties",
            "",
        ]
    )
    if ties:
        for tie in ties:
            lines.append(
                f"- Transaction count {tie['transaction_count']} spans "
                f"{tie['between_tiers']}; "
                f"{tie['total_eligible_at_value']} eligible customers share "
                "this count."
            )
    else:
        lines.append("No identical transaction count crossed a tier boundary.")

    lines.extend(
        [
            "",
            "## Representativeness",
            "",
            "| Metric | Population mean | Sample mean | Population median | "
            "Sample median |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    labels = {
        "transaction_count": "Transaction count",
        "active_complete_weeks": "Active complete weeks",
        "observed_history_days": "Observed history days",
    }
    for key, label in labels.items():
        values = summary["representativeness"][key]
        lines.append(
            f"| {label} | {values['population']['mean']:.4f} | "
            f"{values['sample']['mean']:.4f} | "
            f"{values['population']['median']:.4f} | "
            f"{values['sample']['median']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Validation",
            "",
        ]
    )
    for key, passed in summary["validation"]["checks"].items():
        lines.append(f"- {key}: {passed}")

    lines.extend(
        [
            "",
            "## Runtime and limitations",
            "",
            f"- Wall elapsed seconds: "
            f"{summary['runtime']['wall_elapsed_seconds']:.6f}",
            f"- Peak working-set bytes: "
            f"{(summary['runtime'].get('peak_memory') or {}).get('peak_working_set_bytes')}",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in summary["limitations"])
    lines.append("")
    return "\n".join(lines)


def _write_summary(summary: dict[str, Any]) -> None:
    JSON_REPORT.parent.mkdir(parents=True, exist_ok=True)
    MARKDOWN_REPORT.parent.mkdir(parents=True, exist_ok=True)
    JSON_REPORT.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    MARKDOWN_REPORT.write_text(
        _render_markdown(summary), encoding="utf-8", newline="\n"
    )


def execute_sampling(
    profile_path: Path = PROFILE_PATH,
    expected_profile_sha256: str = PROFILE_SHA256,
    sample_manifest_path: Path = SAMPLE_MANIFEST,
    split_manifest_path: Path = SPLIT_MANIFEST,
    runtime_path: Path = RUNTIME_REPORT,
) -> dict[str, Any]:
    started = time.perf_counter()
    start_memory = _process_memory_bytes()
    profile_table, profile_hash = verify_profile(
        profile_path, expected_profile_sha256, EXPECTED_PROFILE_ROWS
    )
    records = _profile_records(profile_table)
    if sum(record["eligible"] for record in records) != EXPECTED_ELIGIBLE_COUNT:
        raise ValueError("Profile eligible count differs from the reviewed count")

    population, quotas, tie_boundaries = prepare_population(records)
    selected = select_customers(population, quotas)
    partition_quotas = allocate_partition_quotas(quotas)
    sample_rows, split_rows = assign_partitions(selected, partition_quotas)
    validation = validate_manifests(
        records, selected, split_rows, quotas
    )
    if not validation["passed"]:
        raise ValueError(f"Manifest validation failed: {validation}")

    sample_table = pa.Table.from_pylist(sample_rows, schema=SAMPLE_SCHEMA)
    split_table = pa.Table.from_pylist(split_rows, schema=SPLIT_SCHEMA)
    _write_parquet_atomic(sample_table, sample_manifest_path)
    _write_parquet_atomic(split_table, split_manifest_path)
    sample_hash = _sha256_file(sample_manifest_path)
    split_hash = _sha256_file(split_manifest_path)

    end_memory = _process_memory_bytes() or start_memory
    runtime = {
        "wall_elapsed_seconds": round(time.perf_counter() - started, 6),
        "peak_memory": end_memory,
        "sample_manifest_bytes": sample_manifest_path.stat().st_size,
        "split_manifest_bytes": split_manifest_path.stat().st_size,
    }
    summary = _build_summary(
        profile_hash,
        population,
        selected,
        quotas,
        partition_quotas,
        split_rows,
        validation,
        sample_hash,
        split_hash,
        runtime,
        tie_boundaries,
    )
    runtime_path.parent.mkdir(parents=True, exist_ok=True)
    runtime_path.write_text(
        json.dumps(runtime, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    _write_summary(summary)
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Select a deterministic 5,000-customer sample and assign fixed "
            "customer-disjoint partitions from the persisted profile."
        )
    )
    parser.add_argument("--profile", type=Path, default=PROFILE_PATH)
    parser.add_argument(
        "--expected-profile-sha256", default=PROFILE_SHA256
    )
    parser.add_argument(
        "--sample-manifest", type=Path, default=SAMPLE_MANIFEST
    )
    parser.add_argument(
        "--split-manifest", type=Path, default=SPLIT_MANIFEST
    )
    parser.add_argument("--runtime-report", type=Path, default=RUNTIME_REPORT)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        summary = execute_sampling(
            args.profile,
            args.expected_profile_sha256,
            args.sample_manifest,
            args.split_manifest,
            args.runtime_report,
        )
    except (OSError, ValueError, json.JSONDecodeError, pa.ArrowException) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"Sample size: {summary['sample_size']:,}")
    print(
        "Split sizes: "
        f"{summary['split_totals']['train']:,}/"
        f"{summary['split_totals']['validation']:,}/"
        f"{summary['split_totals']['test']:,}"
    )
    print(
        "Sample manifest SHA-256: "
        f"{summary['manifests']['sample']['sha256']}"
    )
    print(
        "Split manifest SHA-256: "
        f"{summary['manifests']['split']['sha256']}"
    )
    print(f"Wall seconds: {summary['runtime']['wall_elapsed_seconds']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
