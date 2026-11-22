#!/usr/bin/env python3
"""Extract transactions for the frozen deterministic customer sample."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
import tempfile
import time
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any, Sequence

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

try:
    from scripts.build_customer_profiles import (
        PROFILE_SCHEMA,
        _canonical_json,
        _process_memory_bytes,
        _sha256_file,
        _utf8_key,
    )
    from scripts.resample_v2 import SAMPLE_SCHEMA as V2_SAMPLE_SCHEMA
except ModuleNotFoundError:
    from build_customer_profiles import (
        PROFILE_SCHEMA,
        _canonical_json,
        _process_memory_bytes,
        _sha256_file,
        _utf8_key,
    )
    from resample_v2 import SAMPLE_SCHEMA as V2_SAMPLE_SCHEMA


DATASET_DIR = Path("synthetic_banking/student_export")
V2_DIR = Path("data/interim/resampling_v2")
PROFILE_PATH = V2_DIR / "eligible_customer_profile.parquet"
PROFILE_SHA256 = (
    "85576c972b01648ffea1455e6260634a3cc12b2fc3beae09e0a443cb83142d5e"
)
SAMPLE_MANIFEST = V2_DIR / "sample_manifest.parquet"
SPLIT_MANIFEST = V2_DIR / "split_manifest.parquet"
TRANSACTION_OUTPUT = V2_DIR / "sampled_transactions.parquet"
CUSTOMER_OUTPUT = V2_DIR / "sampled_customers.parquet"
RUNTIME_REPORT = V2_DIR / "extraction_runtime.json"
JSON_REPORT = V2_DIR / "extraction_summary.json"
MARKDOWN_REPORT = V2_DIR / "extraction_summary.md"

CONFIG_VERSION = "1.0"
DEFAULT_BATCH_SIZE = 131_072
WINDOW_START = date(2024, 1, 1)
WINDOW_END_EXCLUSIVE = date(2025, 12, 29)
EXPECTED_SAMPLE_SHA256 = (
    "5a3ed2e58a1bf5803d552268cc99b420c1ac0e11604c1b4181f0b132d2762b3f"
)
EXPECTED_SPLIT_SHA256 = (
    "428c94f3e560723fccc8f8d4a36f86ee9a0ce5ef0120bfcf7e97851b5b64f7d4"
)
EXPECTED_CUSTOMER_SHA256 = (
    "4303e9ddbf9b7c4be31590c5a33ea3b165e8ea40991dfed8881ad4964c2137dc"
)
EXPECTED_TRANSACTION_SHA256 = (
    "6b722066f8e21196f202934bff232ac5617d67ee0c7afccbfae8d3ad445c0e21"
)
EXPECTED_SAMPLE_SIZE = 5_000
EXPECTED_SPLIT_COUNTS = {"train": 3_500, "validation": 750, "test": 750}
REQUIRED_TRANSACTION_FIELDS = (
    "txn_id",
    "client_id_fk",
    "book_date",
    "amount_eur",
    "dc_indicator",
)
OPTIONAL_TRANSACTION_FIELDS = (
    "txn_type",
    "channel",
    "purpose_code",
)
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
CUSTOMER_OUTPUT_SCHEMA = pa.schema(
    [
        pa.field("client_id", pa.string(), nullable=False),
        pa.field("segment", pa.string(), nullable=False),
    ]
)


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _atomic_target(path: Path) -> tuple[Path, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{path.stem}.", suffix=".tmp", dir=path.parent
    )
    os.close(file_descriptor)
    return Path(temp_name), path


def _verify_fingerprint(path: Path, expected: str, label: str) -> str:
    if not path.is_file():
        raise ValueError(f"{label} not found: {path}")
    actual = _sha256_file(path)
    if actual != expected:
        raise ValueError(
            f"{label} fingerprint mismatch: expected {expected}, got {actual}"
        )
    return actual


def _read_manifests(
    sample_path: Path,
    split_path: Path,
    expected_sample_size: int,
    expected_split_counts: dict[str, int],
    expected_sample_schema: pa.Schema,
    expected_split_schema: pa.Schema,
) -> tuple[list[str], dict[str, str], dict[str, str]]:
    sample_file = pq.ParquetFile(sample_path)
    split_file = pq.ParquetFile(split_path)
    if sample_file.schema_arrow != expected_sample_schema:
        raise ValueError("Sample manifest schema differs from the frozen schema")
    if split_file.schema_arrow != expected_split_schema:
        raise ValueError("Split manifest schema differs from the frozen schema")

    sample_table = sample_file.read()
    split_table = split_file.read()
    sample_ids = sample_table.column("client_id").to_pylist()
    split_ids = split_table.column("client_id").to_pylist()
    if len(sample_ids) != expected_sample_size:
        raise ValueError(
            f"Sample manifest has {len(sample_ids)} rows, expected "
            f"{expected_sample_size}"
        )
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("Sample manifest contains duplicate customer IDs")
    if set(sample_ids) != set(split_ids):
        raise ValueError("Sample and split manifests contain different customers")
    if len(set(split_ids)) != len(split_ids):
        raise ValueError("Split manifest contains duplicate customer IDs")
    split_counts = Counter(split_table.column("split").to_pylist())
    if (
        set(split_counts) - set(expected_split_counts)
        or any(
            split_counts.get(split, 0) != expected
            for split, expected in expected_split_counts.items()
        )
    ):
        raise ValueError(
            f"Split totals differ from {expected_split_counts}: "
            f"{dict(split_counts)}"
        )
    split_by_customer = dict(
        zip(
            split_ids,
            split_table.column("split").to_pylist(),
        )
    )
    stratum_by_customer = dict(
        zip(
            split_ids,
            split_table.column("stratum").to_pylist(),
        )
    )
    return sample_ids, split_by_customer, stratum_by_customer


def _read_profile_expectations(
    profile_path: Path,
    sample_ids: set[str],
) -> dict[str, int]:
    profile_file = pq.ParquetFile(profile_path)
    required = {
        "client_id",
        "transaction_count",
        "eligible",
    }
    if not required <= set(profile_file.schema_arrow.names):
        raise ValueError("Profile lacks required count or eligibility fields")
    table = profile_file.read(
        columns=["client_id", "transaction_count", "eligible"]
    )
    ids = table.column("client_id").to_pylist()
    counts = table.column("transaction_count").to_pylist()
    eligible = table.column("eligible").to_pylist()
    profile = dict(zip(ids, zip(counts, eligible)))
    missing = sample_ids - set(profile)
    if missing:
        raise ValueError(f"{len(missing)} sampled IDs are absent from the profile")
    ineligible = [client_id for client_id in sample_ids if not profile[client_id][1]]
    if ineligible:
        raise ValueError(f"{len(ineligible)} sampled customers are ineligible")
    return {client_id: int(profile[client_id][0]) for client_id in sample_ids}


def _read_profile_financials(
    profile_path: Path,
    sample_ids: set[str],
) -> dict[str, dict[str, float]] | None:
    profile_file = pq.ParquetFile(profile_path)
    required = {"client_id", "total_credit_eur", "total_debit_eur"}
    if not required <= set(profile_file.schema_arrow.names):
        return None
    rows = profile_file.read(
        columns=["client_id", "total_credit_eur", "total_debit_eur"]
    ).to_pylist()
    values = {
        row["client_id"]: {
            "credit": float(row["total_credit_eur"]),
            "debit": float(row["total_debit_eur"]),
        }
        for row in rows
        if row["client_id"] in sample_ids
    }
    if set(values) != sample_ids:
        raise ValueError("Not every sampled customer has profile monetary totals")
    return values


def _aggregate_extracted_financials(
    transactions_path: Path,
    sample_ids: Sequence[str],
) -> dict[str, dict[str, float]]:
    table = pq.read_table(
        transactions_path,
        columns=["client_id_fk", "amount_eur", "dc_indicator"],
    )
    sample_values = pa.array(sorted(sample_ids, key=_utf8_key))
    if pc.any(
        pc.invert(pc.is_in(table.column("client_id_fk"), value_set=sample_values))
    ).as_py():
        raise ValueError("Extracted transactions contain customers outside the sample")
    amounts = table.column("amount_eur")
    if amounts.null_count or pc.any(pc.invert(pc.is_finite(amounts))).as_py():
        raise ValueError("Extracted transactions contain invalid amounts")
    if pc.any(pc.less_equal(amounts, 0)).as_py():
        raise ValueError("Extracted transactions contain nonpositive amounts")
    directions = table.column("dc_indicator")
    is_credit = pc.equal(directions, "C")
    is_debit = pc.equal(directions, "D")
    if not bool(pc.all(pc.or_(is_credit, is_debit)).as_py()):
        raise ValueError("Extracted transactions contain unsupported directions")
    grouped = (
        pa.table(
            {
                "client_id": table.column("client_id_fk"),
                "credit_amount": pc.if_else(
                    is_credit, amounts, pa.scalar(0.0, pa.float64())
                ),
                "debit_amount": pc.if_else(
                    is_debit, amounts, pa.scalar(0.0, pa.float64())
                ),
            }
        )
        .group_by(["client_id"], use_threads=True)
        .aggregate(
            [
                ("credit_amount", "sum"),
                ("debit_amount", "sum"),
            ]
        )
    )
    result = {
        row["client_id"]: {
            "credit": float(row["credit_amount_sum"]),
            "debit": float(row["debit_amount_sum"]),
        }
        for row in grouped.to_pylist()
    }
    if set(result) != set(sample_ids):
        raise ValueError("Extracted monetary totals do not cover every sample customer")
    return result


def _source_schema(
    transactions_path: Path,
    preserve_full_schema: bool = False,
) -> tuple[pa.Schema, list[str]]:
    source_schema = pq.ParquetFile(transactions_path).schema_arrow
    names = set(source_schema.names)
    missing = set(REQUIRED_TRANSACTION_FIELDS) - names
    if missing:
        raise ValueError(f"Required transaction fields are missing: {sorted(missing)}")

    if not pa.types.is_string(source_schema.field("txn_id").type):
        raise ValueError("txn_id must be string")
    if not pa.types.is_string(source_schema.field("client_id_fk").type):
        raise ValueError("client_id_fk must be string")
    if not pa.types.is_timestamp(source_schema.field("book_date").type):
        raise ValueError("book_date must be a timestamp")
    if not pa.types.is_floating(source_schema.field("amount_eur").type):
        raise ValueError("amount_eur must be floating point")
    if not pa.types.is_string(source_schema.field("dc_indicator").type):
        raise ValueError("dc_indicator must be string")

    if preserve_full_schema:
        return source_schema, []

    selected = list(REQUIRED_TRANSACTION_FIELDS)
    selected.extend(
        field for field in OPTIONAL_TRANSACTION_FIELDS if field in names
    )
    output_schema = pa.schema(
        [pa.field(field, source_schema.field(field).type) for field in selected]
    )
    missing_optional = [
        field for field in OPTIONAL_TRANSACTION_FIELDS if field not in names
    ]
    return output_schema, missing_optional


CT_STOP = 0
CT_TRUE = 1
CT_FALSE = 2
CT_BYTE = 3
CT_I16 = 4
CT_I32 = 5
CT_I64 = 6
CT_DOUBLE = 7
CT_BINARY = 8
CT_LIST = 9
CT_SET = 10
CT_MAP = 11
CT_STRUCT = 12


class _CompactReader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.offset = 0

    def read_varint(self) -> int:
        value = 0
        shift = 0
        while True:
            byte = self.data[self.offset]
            self.offset += 1
            value |= (byte & 0x7F) << shift
            if byte < 128:
                return value
            shift += 7

    def read_zigzag(self) -> int:
        value = self.read_varint()
        return (value >> 1) ^ -(value & 1)

    def read_value(self, type_code: int) -> Any:
        if type_code == CT_TRUE:
            return True
        if type_code == CT_FALSE:
            return False
        if type_code == CT_BYTE:
            value = self.data[self.offset]
            self.offset += 1
            return value
        if type_code in (CT_I16, CT_I32, CT_I64):
            return self.read_zigzag()
        if type_code == CT_DOUBLE:
            value = struct.unpack(
                "<d", self.data[self.offset : self.offset + 8]
            )[0]
            self.offset += 8
            return value
        if type_code == CT_BINARY:
            length = self.read_varint()
            value = self.data[self.offset : self.offset + length]
            self.offset += length
            return value
        if type_code in (CT_LIST, CT_SET):
            header = self.data[self.offset]
            self.offset += 1
            size = header >> 4
            element_type = header & 0x0F
            if size == 15:
                size = self.read_varint()
            return (
                element_type,
                [self.read_value(element_type) for _ in range(size)],
            )
        if type_code == CT_MAP:
            size = self.read_varint()
            if size == 0:
                return (None, [])
            types = self.data[self.offset]
            self.offset += 1
            key_type = types >> 4
            value_type = types & 0x0F
            return (
                (key_type, value_type),
                [
                    (
                        self.read_value(key_type),
                        self.read_value(value_type),
                    )
                    for _ in range(size)
                ],
            )
        if type_code == CT_STRUCT:
            return self.read_struct()
        raise ValueError(f"Unsupported compact-protocol type {type_code}")

    def read_struct(self) -> list[tuple[int, int, Any]]:
        previous_id = 0
        fields: list[tuple[int, int, Any]] = []
        while True:
            header = self.data[self.offset]
            self.offset += 1
            if header == CT_STOP:
                return fields
            type_code = header & 0x0F
            delta = header >> 4
            field_id = (
                previous_id + delta if delta else self.read_zigzag()
            )
            previous_id = field_id
            fields.append((field_id, type_code, self.read_value(type_code)))


def _write_varint(value: int) -> bytes:
    output = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        output.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(output)


def _write_zigzag(value: int) -> bytes:
    return _write_varint((value << 1) ^ (value >> 63))


def _write_compact_value(type_code: int, value: Any) -> bytes:
    if type_code in (CT_TRUE, CT_FALSE):
        return b""
    if type_code == CT_BYTE:
        return _write_varint(int(value))
    if type_code in (CT_I16, CT_I32, CT_I64):
        return _write_zigzag(int(value))
    if type_code == CT_DOUBLE:
        return struct.pack("<d", float(value))
    if type_code == CT_BINARY:
        return _write_varint(len(value)) + value
    if type_code in (CT_LIST, CT_SET):
        element_type, items = value
        if len(items) < 15:
            header = bytes([(len(items) << 4) | element_type])
        else:
            header = bytes([0xF0 | element_type]) + _write_varint(len(items))
        return header + b"".join(
            _write_compact_value(element_type, item) for item in items
        )
    if type_code == CT_MAP:
        types, items = value
        if not items:
            return _write_varint(0)
        key_type, value_type = types
        return (
            _write_varint(len(items))
            + bytes([(key_type << 4) | value_type])
            + b"".join(
                _write_compact_value(key_type, key)
                + _write_compact_value(value_type, item)
                for key, item in items
            )
        )
    if type_code == CT_STRUCT:
        return _write_compact_struct(value)
    raise ValueError(f"Unsupported compact-protocol type {type_code}")


def _write_compact_struct(fields: list[tuple[int, int, Any]]) -> bytes:
    output = bytearray()
    previous_id = 0
    for field_id, type_code, value in sorted(fields):
        delta = field_id - previous_id
        if 0 < delta <= 15:
            output.append((delta << 4) | type_code)
        else:
            output.append(type_code)
            output.extend(_write_zigzag(field_id))
        output.extend(_write_compact_value(type_code, value))
        previous_id = field_id
    output.append(CT_STOP)
    return bytes(output)


def _read_parquet_footer(path: Path) -> tuple[list[tuple[int, int, Any]], int]:
    with path.open("rb") as stream:
        stream.seek(-8, os.SEEK_END)
        footer_length = struct.unpack("<I", stream.read(4))[0]
        if stream.read(4) != b"PAR1":
            raise ValueError("Parquet file does not end with PAR1 magic")
        stream.seek(-8 - footer_length, os.SEEK_END)
        footer = stream.read(footer_length)
    reader = _CompactReader(footer)
    root = reader.read_struct()
    if reader.offset != len(footer):
        raise ValueError("Parquet footer contains trailing compact-protocol data")
    return root, footer_length


def _write_parquet_with_footer(
    path: Path,
    root: list[tuple[int, int, Any]],
    original_footer_length: int,
) -> None:
    new_footer = _write_compact_struct(root)
    file_size = path.stat().st_size
    data_end = file_size - 8 - original_footer_length
    file_descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{path.stem}.", suffix=".schema.tmp", dir=path.parent
    )
    os.close(file_descriptor)
    temp_path = Path(temp_name)
    try:
        with path.open("rb") as source, temp_path.open("wb") as destination:
            remaining = data_end
            while remaining:
                chunk = source.read(min(1024 * 1024, remaining))
                if not chunk:
                    raise ValueError("Unexpected end of Parquet data pages")
                destination.write(chunk)
                remaining -= len(chunk)
            destination.write(new_footer)
            destination.write(struct.pack("<I", len(new_footer)))
            destination.write(b"PAR1")
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def _parquet_schema_signature(path: Path) -> list[dict[str, Any]]:
    root, _ = _read_parquet_footer(path)
    schema_fields = [field for field in root if field[0] == 2]
    if len(schema_fields) != 1 or schema_fields[0][1] != CT_LIST:
        raise ValueError("Parquet footer lacks a valid schema list")
    _, elements = schema_fields[0][2]
    signatures = []
    for element in elements:
        values = {field_id: value for field_id, _, value in element}
        signatures.append(
            {
                "type": values.get(1),
                "type_length": values.get(2),
                "repetition_type": values.get(3),
                "name": values.get(4),
                "num_children": values.get(5),
                "converted_type": values.get(6),
                "scale": values.get(7),
                "precision": values.get(8),
                "field_id": values.get(9),
                "logical_type": values.get(10),
            }
        )
    return signatures


def _preserve_parquet_schema_metadata(
    source_path: Path,
    output_path: Path,
) -> None:
    source_root, _ = _read_parquet_footer(source_path)
    output_root, output_footer_length = _read_parquet_footer(output_path)
    source_schema = [field for field in source_root if field[0] == 2]
    output_schema = [field for field in output_root if field[0] == 2]
    if len(source_schema) != 1 or len(output_schema) != 1:
        raise ValueError("Could not locate Parquet schema metadata")
    source_elements = source_schema[0][2][1]
    output_elements = output_schema[0][2][1]
    if len(source_elements) != len(output_elements):
        raise ValueError("Parquet schema element counts differ")

    metadata_field_ids = {6, 7, 8, 9, 10}
    patched_elements = []
    for element_index, (source_element, output_element) in enumerate(
        zip(source_elements, output_elements)
    ):
        source_map = {
            field_id: (type_code, value)
            for field_id, type_code, value in source_element
        }
        output_map = {
            field_id: (type_code, value)
            for field_id, type_code, value in output_element
        }
        for field_id in (1, 2, 3, 4, 5):
            if element_index == 0 and field_id == 4:
                continue
            if source_map.get(field_id) != output_map.get(field_id):
                raise ValueError(
                    "Core Parquet schema metadata differs before correction"
                )
        patched = [
            (field_id, type_code, value)
            for field_id, type_code, value in output_element
            if field_id not in metadata_field_ids
            and not (element_index == 0 and field_id == 4)
        ]
        patched.extend(
            (field_id, type_code, value)
            for field_id, (type_code, value) in source_map.items()
            if field_id in metadata_field_ids
        )
        if element_index == 0:
            patched.append((4, *source_map[4]))
        patched_elements.append(patched)

    output_schema[0][2][1][:] = patched_elements
    _write_parquet_with_footer(
        output_path, output_root, output_footer_length
    )
    if _parquet_schema_signature(output_path) != _parquet_schema_signature(
        source_path
    ):
        raise ValueError("Parquet schema metadata correction failed")


def _write_customer_extract(
    customers_path: Path,
    sample_ids: set[str],
    output_path: Path,
    expected_sample_size: int,
) -> None:
    source = pq.ParquetFile(customers_path)
    required = {"client_id", "segment"}
    if not required <= set(source.schema_arrow.names):
        raise ValueError("Customer source lacks client_id or segment")
    selected_rows: list[dict[str, str]] = []
    for batch in source.iter_batches(
        batch_size=65_536, columns=["client_id", "segment"]
    ):
        mask = pc.is_in(
            batch.column("client_id"), value_set=pa.array(sorted(sample_ids))
        )
        if not bool(pc.any(mask).as_py()):
            continue
        filtered = batch.filter(mask)
        selected_rows.extend(filtered.to_pylist())
    selected_rows.sort(key=lambda row: _utf8_key(row["client_id"]))
    if len(selected_rows) != expected_sample_size:
        raise ValueError(
            f"Extracted customer row count is {len(selected_rows)}, "
            f"expected {expected_sample_size}"
        )
    if len({row["client_id"] for row in selected_rows}) != expected_sample_size:
        raise ValueError("Extracted customer metadata contains duplicate IDs")
    table = pa.Table.from_pylist(selected_rows, schema=CUSTOMER_OUTPUT_SCHEMA)
    pq.write_table(table, output_path, compression="snappy")


def _extract_transactions_to_temp(
    transactions_path: Path,
    sample_ids: set[str],
    expected_counts: dict[str, int],
    batch_size: int,
    transaction_output: Path,
    preserve_full_schema: bool,
) -> tuple[Path, dict[str, Any], dict[str, int], dict[str, int]]:
    output_schema, missing_optional = _source_schema(
        transactions_path, preserve_full_schema
    )
    sample_array = pa.array(sorted(sample_ids))
    start = pa.scalar(datetime(2024, 1, 1), type=pa.timestamp("ns"))
    end = pa.scalar(datetime(2025, 12, 29), type=pa.timestamp("ns"))
    temp_path, _ = _atomic_target(transaction_output)

    counts: Counter[str] = Counter()
    seen_transaction_ids: set[str] = set()
    duplicate_transaction_ids: set[str] = set()
    duplicate_transaction_rows = 0
    null_transaction_ids = 0
    null_customer_references = 0
    null_booking_dates = 0
    null_amounts = 0
    nonpositive_amounts = 0
    unsupported_directions = 0
    selected_outside_window_rows = 0
    rows_scanned = 0
    rows_selected = 0
    batches = 0
    first_date: Any = None
    last_date: Any = None
    peak_memory: dict[str, int] | None = None
    started = time.perf_counter()

    transaction_file = pq.ParquetFile(transactions_path)
    try:
        with pq.ParquetWriter(
            temp_path, output_schema, compression="snappy"
        ) as writer:
            for batch in transaction_file.iter_batches(
                batch_size=batch_size, columns=output_schema.names
            ):
                batches += 1
                rows_scanned += batch.num_rows
                member = pc.is_in(
                    batch.column("client_id_fk"), value_set=sample_array
                )
                if not bool(pc.any(member).as_py()):
                    continue
                selected_customer_batch = batch.filter(member)
                dates = selected_customer_batch.column("book_date")
                in_window = pc.and_(
                    pc.greater_equal(dates, start), pc.less(dates, end)
                )
                selected_outside_window_rows += (
                    selected_customer_batch.num_rows
                    - int(pc.sum(pc.cast(in_window, pa.int64())).as_py() or 0)
                )
                if not bool(pc.any(in_window).as_py()):
                    continue
                extracted = selected_customer_batch.filter(in_window)
                rows_selected += extracted.num_rows
                ids = extracted.column("client_id_fk").to_pylist()
                counts.update(ids)
                null_customer_references += extracted.column(
                    "client_id_fk"
                ).null_count
                null_booking_dates += extracted.column("book_date").null_count
                null_amounts += extracted.column("amount_eur").null_count
                null_transaction_ids += extracted.column("txn_id").null_count
                nonpositive_amounts += int(
                    pc.sum(
                        pc.cast(
                            pc.and_(
                                pc.is_valid(extracted.column("amount_eur")),
                                pc.less_equal(
                                    extracted.column("amount_eur"), 0
                                ),
                            ),
                            pa.int64(),
                        )
                    ).as_py()
                    or 0
                )
                unsupported_directions += int(
                    pc.sum(
                        pc.cast(
                            pc.and_(
                                pc.is_valid(extracted.column("dc_indicator")),
                                pc.invert(
                                    pc.is_in(
                                        extracted.column("dc_indicator"),
                                        value_set=pa.array(["C", "D"]),
                                    )
                                ),
                            ),
                            pa.int64(),
                        )
                    ).as_py()
                    or 0
                )

                for transaction_id in extracted.column("txn_id").to_pylist():
                    if transaction_id is None:
                        continue
                    if transaction_id in seen_transaction_ids:
                        duplicate_transaction_rows += 1
                        duplicate_transaction_ids.add(transaction_id)
                    else:
                        seen_transaction_ids.add(transaction_id)

                dates_in_extract = extracted.column("book_date")
                minimum_maximum = pc.min_max(dates_in_extract).as_py()
                if minimum_maximum["min"] is not None:
                    first_date = (
                        minimum_maximum["min"]
                        if first_date is None
                        else min(first_date, minimum_maximum["min"])
                    )
                    last_date = (
                        minimum_maximum["max"]
                        if last_date is None
                        else max(last_date, minimum_maximum["max"])
                    )
                writer.write_batch(extracted)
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
                    print(
                        f"Progress: batches={batches:,}, rows={rows_scanned:,}, "
                        f"selected={rows_selected:,}, "
                        f"elapsed={time.perf_counter() - started:.1f}s",
                        flush=True,
                    )
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise

    if preserve_full_schema:
        _preserve_parquet_schema_metadata(transactions_path, temp_path)

    if dict(counts) != expected_counts:
        mismatched = {
            client_id: {
                "expected": expected_counts.get(client_id, 0),
                "extracted": counts.get(client_id, 0),
            }
            for client_id in sample_ids
            if expected_counts.get(client_id, 0) != counts.get(client_id, 0)
        }
        if temp_path.exists():
            temp_path.unlink()
        raise ValueError(
            "Extracted per-customer counts do not match profile counts; "
            f"sample of mismatches: {list(mismatched.items())[:5]}"
        )

    validation = {
        "rows_scanned": rows_scanned,
        "rows_selected": rows_selected,
        "selected_customer_rows_outside_window": selected_outside_window_rows,
        "null_transaction_ids": null_transaction_ids,
        "null_customer_references": null_customer_references,
        "null_booking_dates": null_booking_dates,
        "null_amounts": null_amounts,
        "nonpositive_amounts": nonpositive_amounts,
        "unsupported_directions": unsupported_directions,
        "duplicate_transaction_id_extra_rows": duplicate_transaction_rows,
        "distinct_duplicate_transaction_ids": len(duplicate_transaction_ids),
        "duplicate_id_check_performed": True,
        "first_transaction_date": first_date.isoformat() if first_date else None,
        "last_transaction_date": last_date.isoformat() if last_date else None,
        "batches": batches,
    }
    runtime = {
        "elapsed_seconds": round(time.perf_counter() - started, 6),
        "peak_memory": peak_memory,
    }
    return temp_path, validation, dict(counts), runtime


def _validate_extracted_transactions(
    path: Path,
    expected_schema: pa.Schema,
    sample_ids: set[str],
    expected_counts: dict[str, int],
) -> tuple[dict[str, int], dict[str, Any]]:
    source = pq.ParquetFile(path)
    if source.schema_arrow != expected_schema:
        raise ValueError("Extracted transaction schema differs from explicit schema")
    counts: Counter[str] = Counter()
    rows = 0
    first_date: Any = None
    last_date: Any = None
    start = pa.scalar(datetime(2024, 1, 1), type=pa.timestamp("ns"))
    end = pa.scalar(datetime(2025, 12, 29), type=pa.timestamp("ns"))
    for batch in source.iter_batches(batch_size=DEFAULT_BATCH_SIZE):
        rows += batch.num_rows
        clients = batch.column("client_id_fk")
        if pc.any(pc.is_null(clients)).as_py():
            raise ValueError("Extracted file contains null customer references")
        unique_values = set(pc.unique(clients).to_pylist())
        if not unique_values <= sample_ids:
            raise ValueError("Extracted file contains customers outside the sample")
        dates = batch.column("book_date")
        in_window = pc.and_(
            pc.greater_equal(dates, start), pc.less(dates, end)
        )
        if not bool(pc.all(in_window).as_py()):
            raise ValueError("Extracted file contains an out-of-window date")
        minimum_maximum = pc.min_max(dates).as_py()
        if minimum_maximum["min"] is not None:
            first_date = (
                minimum_maximum["min"]
                if first_date is None
                else min(first_date, minimum_maximum["min"])
            )
            last_date = (
                minimum_maximum["max"]
                if last_date is None
                else max(last_date, minimum_maximum["max"])
            )
        counts.update(batch.column("client_id_fk").to_pylist())
    if dict(counts) != expected_counts:
        raise ValueError("Re-reading extracted output changed customer counts")
    return dict(counts), {
        "rows_read_back": rows,
        "first_transaction_date": first_date.isoformat() if first_date else None,
        "last_transaction_date": last_date.isoformat() if last_date else None,
    }


def _write_outputs_atomically(
    transaction_temp: Path,
    customer_temp: Path,
    transaction_output: Path,
    customer_output: Path,
) -> None:
    try:
        os.replace(transaction_temp, transaction_output)
        os.replace(customer_temp, customer_output)
    except Exception:
        for path in (transaction_temp, customer_temp):
            if path.exists():
                path.unlink()
        raise


def _write_reports(
    summary: dict[str, Any],
    json_report: Path,
    markdown_report: Path,
) -> None:
    json_report.parent.mkdir(parents=True, exist_ok=True)
    markdown_report.parent.mkdir(parents=True, exist_ok=True)
    json_report.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    lines = [
        "# Sampled Transaction Extraction Summary",
        "",
        "## Inputs and fingerprints",
        "",
    ]
    for key, value in summary["source_fingerprints"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(
        [
            "",
            "## Extraction",
            "",
            f"- Selected customers: {summary['selected_customer_count']:,}",
            f"- Extracted transactions: "
            f"{summary['extracted_transaction_count']:,}",
            f"- Train transactions: "
            f"{summary['transactions_by_split']['train']:,}",
            f"- Validation transactions: "
            f"{summary['transactions_by_split']['validation']:,}",
            f"- Test transactions: "
            f"{summary['transactions_by_split']['test']:,}",
            f"- Date range: {summary['date_range']['minimum']} to "
            f"{summary['date_range']['maximum']}",
            f"- Source row order preserved: "
            f"{summary['source_order_preserved']}",
            "",
            "## Validation",
            "",
        ]
    )
    for key, value in summary["validation"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(
        [
            "",
            "## Outputs",
            "",
            f"- `sampled_transactions.parquet`: "
            f"{summary['outputs']['transactions']['size_bytes']:,} bytes, "
            f"SHA-256 `{summary['outputs']['transactions']['sha256']}`",
            f"- `sampled_customers.parquet`: "
            f"{summary['outputs']['customers']['size_bytes']:,} bytes, "
            f"SHA-256 `{summary['outputs']['customers']['sha256']}`",
            "",
            "## Runtime",
            "",
            f"- Transaction extraction time: "
            f"{summary['runtime']['extraction_elapsed_seconds']:.6f} seconds",
            f"- Total wall time: "
            f"{summary['runtime']['wall_elapsed_seconds']:.6f} seconds",
            f"- Peak working-set bytes: "
            f"{(summary['runtime'].get('peak_memory') or {}).get('peak_working_set_bytes')}",
            "",
            "## Limitations",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in summary["limitations"])
    lines.append("")
    markdown_report.write_text(
        "\n".join(lines), encoding="utf-8", newline="\n"
    )


def extract_sample(
    dataset_dir: Path = DATASET_DIR,
    profile_path: Path = PROFILE_PATH,
    sample_manifest_path: Path = SAMPLE_MANIFEST,
    split_manifest_path: Path = SPLIT_MANIFEST,
    transaction_output: Path = TRANSACTION_OUTPUT,
    customer_output: Path = CUSTOMER_OUTPUT,
    runtime_report: Path = RUNTIME_REPORT,
    json_report: Path = JSON_REPORT,
    markdown_report: Path = MARKDOWN_REPORT,
    batch_size: int = DEFAULT_BATCH_SIZE,
    expected_hashes: dict[str, str] | None = None,
    expected_sample_size: int = EXPECTED_SAMPLE_SIZE,
    expected_split_counts: dict[str, int] | None = None,
    expected_sample_schema: pa.Schema = SAMPLE_SCHEMA,
    expected_split_schema: pa.Schema = SPLIT_SCHEMA,
    preserve_full_schema: bool = False,
) -> dict[str, Any]:
    if batch_size <= 0:
        raise ValueError("Batch size must be positive")
    expected = expected_hashes or {
        "sample": EXPECTED_SAMPLE_SHA256,
        "split": EXPECTED_SPLIT_SHA256,
        "customers": EXPECTED_CUSTOMER_SHA256,
        "transactions": EXPECTED_TRANSACTION_SHA256,
        "profile": PROFILE_SHA256,
    }
    split_totals = expected_split_counts or EXPECTED_SPLIT_COUNTS
    transactions_path = dataset_dir / "transactions.parquet"
    customers_path = dataset_dir / "customers.parquet"
    started = time.perf_counter()

    sample_hash = _verify_fingerprint(
        sample_manifest_path, expected["sample"], "Sample manifest"
    )
    split_hash = _verify_fingerprint(
        split_manifest_path, expected["split"], "Split manifest"
    )
    customer_hash = _verify_fingerprint(
        customers_path, expected["customers"], "Customers source"
    )
    transaction_hash = _verify_fingerprint(
        transactions_path, expected["transactions"], "Transactions source"
    )
    profile_hash = _verify_fingerprint(
        profile_path, expected["profile"], "Customer profile"
    )

    sample_ids_list, split_by_customer, _ = _read_manifests(
        sample_manifest_path,
        split_manifest_path,
        expected_sample_size,
        split_totals,
        expected_sample_schema,
        expected_split_schema,
    )
    sample_ids = set(sample_ids_list)
    expected_counts = _read_profile_expectations(profile_path, sample_ids)
    expected_financials = _read_profile_financials(profile_path, sample_ids)
    expected_total = sum(expected_counts.values())

    schema, missing_optional = _source_schema(
        transactions_path, preserve_full_schema
    )
    customer_temp, _ = _atomic_target(customer_output)
    transaction_temp: Path | None = None
    try:
        _write_customer_extract(
            customers_path,
            sample_ids,
            customer_temp,
            expected_sample_size,
        )
        customer_rows = pq.ParquetFile(customer_temp).read().to_pylist()
        if len(customer_rows) != expected_sample_size:
            raise ValueError("Extracted customer file has the wrong row count")
        if {row["client_id"] for row in customer_rows} != sample_ids:
            raise ValueError("Extracted customer file has incorrect membership")

        transaction_temp, validation, extracted_counts, transaction_runtime = (
            _extract_transactions_to_temp(
                transactions_path,
                sample_ids,
                expected_counts,
                batch_size,
                transaction_output,
                preserve_full_schema,
            )
        )
        read_back_counts, read_back = _validate_extracted_transactions(
            transaction_temp, schema, sample_ids, expected_counts
        )
        extracted_financials = _aggregate_extracted_financials(
            transaction_temp, sample_ids_list
        )
        if expected_financials is not None:
            monetary_mismatches = 0
            for client_id in sample_ids:
                expected = expected_financials[client_id]
                actual = extracted_financials[client_id]
                tolerance = max(
                    1e-8,
                    abs(expected["credit"]) * 1e-12,
                    abs(expected["debit"]) * 1e-12,
                )
                if (
                    abs(actual["credit"] - expected["credit"]) > tolerance
                    or abs(actual["debit"] - expected["debit"]) > tolerance
                ):
                    monetary_mismatches += 1
            if monetary_mismatches:
                raise ValueError(
                    "Extracted monetary totals do not match profile totals for "
                    f"{monetary_mismatches} sampled customers"
                )
        else:
            monetary_mismatches = 0
        if read_back_counts != extracted_counts:
            raise ValueError("Extracted and read-back customer counts differ")
        _write_outputs_atomically(
            transaction_temp,
            customer_temp,
            transaction_output,
            customer_output,
        )
    finally:
        for temp_path in (transaction_temp, customer_temp):
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()

    transactions_by_split = Counter()
    for client_id, count in extracted_counts.items():
        transactions_by_split[split_by_customer[client_id]] += count
    expected_transactions_by_split = {
        split: sum(
            extracted_counts[client_id]
            for client_id in sample_ids
            if split_by_customer[client_id] == split
        )
        for split in ("train", "validation", "test")
    }
    actual_transactions_by_split = {
        split: transactions_by_split.get(split, 0)
        for split in ("train", "validation", "test")
    }
    if actual_transactions_by_split != expected_transactions_by_split:
        raise AssertionError("Split transaction counts are inconsistent")
    extracted_credit_total = math.fsum(
        value["credit"] for value in extracted_financials.values()
    )
    extracted_debit_total = math.fsum(
        value["debit"] for value in extracted_financials.values()
    )
    expected_credit_total = (
        math.fsum(value["credit"] for value in expected_financials.values())
        if expected_financials is not None
        else None
    )
    expected_debit_total = (
        math.fsum(value["debit"] for value in expected_financials.values())
        if expected_financials is not None
        else None
    )

    output_transaction_hash = _sha256_file(transaction_output)
    output_customer_hash = _sha256_file(customer_output)
    elapsed = time.perf_counter() - started
    runtime = {
        "wall_elapsed_seconds": round(elapsed, 6),
        "extraction_elapsed_seconds": transaction_runtime["elapsed_seconds"],
        "peak_memory": transaction_runtime["peak_memory"],
    }
    runtime_report.parent.mkdir(parents=True, exist_ok=True)
    runtime_report.write_text(
        json.dumps(runtime, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    summary = {
        "schema_version": "1.0",
        "source_fingerprints": {
            "transactions_parquet": transaction_hash,
            "customers_parquet": customer_hash,
            "sample_manifest_parquet": sample_hash,
            "split_manifest_parquet": split_hash,
            "customer_profiles_parquet": profile_hash,
        },
        "selected_customer_count": len(sample_ids),
            "extracted_transaction_count": validation["rows_selected"],
        "expected_profile_transaction_count": expected_total,
        "transactions_by_split": actual_transactions_by_split,
        "date_range": {
            "minimum": validation["first_transaction_date"],
            "maximum": validation["last_transaction_date"],
        },
        "outputs": {
            "transactions": {
                "file_name": transaction_output.name,
                "schema": [
                    {"name": field.name, "type": str(field.type)}
                    for field in schema
                ],
                "size_bytes": transaction_output.stat().st_size,
                "sha256": output_transaction_hash,
            },
            "customers": {
                "file_name": customer_output.name,
                "schema": [
                    {"name": field.name, "type": str(field.type)}
                    for field in CUSTOMER_OUTPUT_SCHEMA
                ],
                "size_bytes": customer_output.stat().st_size,
                "sha256": output_customer_hash,
            },
        },
        "missing_optional_transaction_fields": missing_optional,
        "financial_reconciliation": {
            "profile_totals_available": expected_financials is not None,
            "mismatched_customer_count": monetary_mismatches,
            "extracted_credit_total_eur": extracted_credit_total,
            "extracted_debit_total_eur": extracted_debit_total,
            "profile_credit_total_eur": expected_credit_total,
            "profile_debit_total_eur": expected_debit_total,
        },
        "source_order_preserved": True,
        "validation": {
            **validation,
            "rows_read_back": read_back["rows_read_back"],
            "selected_customer_count": len(sample_ids),
            "all_selected_customers_have_expected_count": (
                extracted_counts == expected_counts
            ),
            "extracted_total_matches_profile_total": (
                    validation["rows_selected"] == expected_total
            ),
            "duplicate_id_check_performed": True,
            "split_counts_preserved": (
                actual_transactions_by_split == expected_transactions_by_split
            ),
        },
        "runtime": runtime,
        "limitations": [
            "The extraction excludes transactions outside 2024-01-01 through "
            "2025-12-28 by design.",
            "The output is a customer sample, not the full eligible population.",
            "Raw transaction and customer records remain only in ignored local "
            "intermediate files.",
            "Weekly preprocessing, features, CSV conversion and model training "
            "were not performed.",
        ],
    }
    _write_reports(summary, json_report, markdown_report)
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extract all in-window transactions for the frozen 5,000-customer "
            "sample without changing the sample or split."
        )
    )
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--profile", type=Path, default=PROFILE_PATH)
    parser.add_argument("--sample-manifest", type=Path, default=SAMPLE_MANIFEST)
    parser.add_argument("--split-manifest", type=Path, default=SPLIT_MANIFEST)
    parser.add_argument(
        "--transaction-output", type=Path, default=TRANSACTION_OUTPUT
    )
    parser.add_argument(
        "--customer-output", type=Path, default=CUSTOMER_OUTPUT
    )
    parser.add_argument("--runtime-report", type=Path, default=RUNTIME_REPORT)
    parser.add_argument("--json-report", type=Path, default=JSON_REPORT)
    parser.add_argument("--markdown-report", type=Path, default=MARKDOWN_REPORT)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--preserve-full-schema",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Retain every source transaction column, type and nullability.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        summary = extract_sample(
            args.dataset_dir,
            args.profile,
            args.sample_manifest,
            args.split_manifest,
            args.transaction_output,
            args.customer_output,
            args.runtime_report,
            args.json_report,
            args.markdown_report,
            batch_size=args.batch_size,
            expected_sample_schema=V2_SAMPLE_SCHEMA,
            preserve_full_schema=args.preserve_full_schema,
        )
    except (OSError, ValueError, json.JSONDecodeError, pa.ArrowException) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Selected customers: {summary['selected_customer_count']:,}"
    )
    print(
        f"Extracted transactions: "
        f"{summary['extracted_transaction_count']:,}"
    )
    for split in ("train", "validation", "test"):
        print(
            f"{split.capitalize()} transactions: "
            f"{summary['transactions_by_split'][split]:,}"
        )
    print(
        "Transaction output SHA-256: "
        f"{summary['outputs']['transactions']['sha256']}"
    )
    print(
        "Customer output SHA-256: "
        f"{summary['outputs']['customers']['sha256']}"
    )
    print(
        "Transaction extraction seconds: "
        f"{summary['runtime']['extraction_elapsed_seconds']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
