#!/usr/bin/env python3
"""Compare upload-generated features with one verified training-panel row."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import upload_backend


V2 = ROOT / "data/interim/resampling_v2"
FEATURES_PATH = V2 / "forecasting_features.parquet"
TRANSACTIONS_PATH = V2 / "sampled_transactions.parquet"
REPORT_DIR = ROOT / "reports/data_inspection"

IDENTITY_COLUMNS = (
    "client_id",
    "split",
    "origin_week_index",
    "history_week_count",
)


def _pseudonym(client_id: str) -> str:
    return "Parity customer " + hashlib.sha256(client_id.encode()).hexdigest()[:10]


def _comparison_row() -> tuple[pd.Series, pd.DataFrame]:
    feature_frame = pq.read_table(
        FEATURES_PATH,
        columns=list(dict.fromkeys([*IDENTITY_COLUMNS, *upload_backend.FEATURES])),
    ).to_pandas()
    candidates = feature_frame.loc[
        (feature_frame["split"] == "test")
        & (feature_frame["origin_week_index"] >= 7)
    ].sort_values(["client_id", "origin_week_index"])
    if candidates.empty:
        raise ValueError("No eligible test forecast rows are available")

    transaction_dataset = ds.dataset(TRANSACTIONS_PATH, format="parquet")
    for client_id in candidates["client_id"].drop_duplicates():
        table = transaction_dataset.to_table(
            columns=["client_id_fk", "book_date", "amount_eur", "dc_indicator"],
            filter=ds.field("client_id_fk") == client_id,
        )
        if table.num_rows == 0:
            continue
        transactions = table.to_pandas().rename(
            columns={"client_id_fk": "customer_id"}
        )
        transactions["book_date"] = pd.to_datetime(transactions["book_date"])
        week_starts = (
            transactions["book_date"]
            .dt.to_period("W-SUN")
            .dt.start_time
            .drop_duplicates()
            .sort_values()
        )
        customer_candidates = candidates.loc[
            candidates["client_id"] == client_id
        ].sort_values("origin_week_index")
        for _, candidate in customer_candidates.iterrows():
            origin = pd.Timestamp("2024-01-01") + pd.Timedelta(
                days=int(candidate["origin_week_index"]) * 7
            )
            target_sunday = origin + pd.Timedelta(days=13)
            target_start = origin + pd.Timedelta(days=7)
            target_has_completed_activity = (
                (transactions["book_date"] >= target_start)
                & (transactions["book_date"] < target_sunday)
            ).any()
            if not target_has_completed_activity:
                continue
            first_week = origin - pd.Timedelta(
                days=7 * (int(candidate["history_week_count"]) - 1)
            )
            selected = transactions.loc[
                (transactions["book_date"] >= first_week)
                & (transactions["book_date"] < target_sunday)
            ].copy()
            features, _ = upload_backend.build_customer_features(
                upload_backend.validate_transactions(selected)
            )
            uploaded = features.loc[
                (features["customer_id"] == client_id)
                & (features["origin_week_index"] == int(candidate["origin_week_index"]))
            ]
            if len(uploaded) == 1:
                return candidate, uploaded
    raise ValueError("Could not construct a deterministic upload parity comparison")


def run_check(write_report: bool = True) -> dict:
    expected, actual = _comparison_row()
    differences = {
        feature: abs(float(actual.iloc[0][feature]) - float(expected[feature]))
        for feature in upload_backend.FEATURES
    }
    max_difference = max(differences.values())
    mismatches = {
        feature: value for feature, value in differences.items() if value > 1e-9
    }
    result = {
        "schema_version": "1.0",
        "status": "PASS" if not mismatches else "FAIL",
        "customer": _pseudonym(str(expected["client_id"])),
        "origin_week_index": int(expected["origin_week_index"]),
        "history_week_count": int(expected["history_week_count"]),
        "features_compared": len(upload_backend.FEATURES),
        "tolerance": 1e-9,
        "max_absolute_difference": max_difference,
        "mismatches": mismatches,
        "interpretation": (
            "Upload features match a verified training row for the selected "
            "deterministic comparison case."
        ),
    }
    if write_report:
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        (REPORT_DIR / "upload_feature_parity.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        lines = [
            "# Upload Feature Parity Check",
            "",
            f"**Status: {result['status']}**",
            "",
            f"- Pseudonymous customer: `{result['customer']}`",
            f"- Origin week index: {result['origin_week_index']}",
            f"- History weeks: {result['history_week_count']}",
            f"- Features compared: {result['features_compared']}",
            f"- Tolerance: {result['tolerance']:.1e}",
            f"- Maximum absolute difference: {result['max_absolute_difference']:.3e}",
            "",
            (
                "The upload adapter matches the original training pipeline for "
                "the deterministic comparison customer and origin."
                if result["status"] == "PASS"
                else "One or more generated features differ from the training row."
            ),
            "",
            "This checks one verified row. It does not replace a full-population "
            "feature-parity audit.",
            "",
        ]
        (REPORT_DIR / "upload_feature_parity.md").write_text(
            "\n".join(lines), encoding="utf-8", newline="\n"
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-report", action="store_true")
    args = parser.parse_args()
    result = run_check(write_report=not args.no_report)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
