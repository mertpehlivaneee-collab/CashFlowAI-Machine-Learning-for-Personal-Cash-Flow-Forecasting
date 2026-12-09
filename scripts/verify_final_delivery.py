#!/usr/bin/env python3
"""Verify a CashFlowAI final delivery using only files inside that delivery."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


REQUIRED_PAYLOAD = (
    "START_HERE.pdf",
    "01_Application/app.py",
    "01_Application/run_dashboard.ps1",
    "01_Application/upload_backend.py",
    "01_Application/cashflowai_sample_transactions.csv",
    "01_Application/experiments/catboost/models/catboost_cashflow.cbm",
    "02_Model_Inputs/forecasting_features.parquet",
    "02_Model_Inputs/split_manifest.parquet",
    "02_Model_Inputs/customer_week_panel.parquet",
    "03_Trained_Model/lgbm_full18.txt",
    "04_Results/deployment_manifest.json",
    "04_Results/test_metrics.csv",
    "04_Results/selected_test_predictions.parquet",
    "04_Results/explainability/feature_importance.csv",
    "04_Results/explainability/shap_values_sample.csv",
    "05_Academic_Documents/CashFlowAI_Final_Technical_Report.pdf",
    "05_Academic_Documents/Final_Project_Closure.json",
    "06_Presentation/CashFlowAI_Group_Presentation.pdf",
    "07_Reproduction/requirements.txt",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify_delivery(delivery: Path) -> dict:
    checksums_path = delivery / "08_Checksums/SHA256SUMS"
    manifest_path = delivery / "08_Checksums/handover_manifest.json"
    if not checksums_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("Delivery checksum files are missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    inventory = manifest["files"]
    inventory_paths = [item["relative_path"] for item in inventory]
    if len(inventory_paths) != len(set(inventory_paths)):
        raise ValueError("Duplicate paths in handover manifest")
    if manifest["file_count_before_manifest"] != len(inventory):
        raise ValueError("Manifest file count does not match inventory")
    if manifest["total_size_bytes_before_manifest"] != sum(
        item["size_bytes"] for item in inventory
    ):
        raise ValueError("Manifest total size does not match inventory")

    actual_hashes: dict[str, str] = {}
    for item in inventory:
        relative = item["relative_path"]
        path = delivery / relative
        if not path.is_file():
            raise FileNotFoundError(f"Missing payload: {relative}")
        if path.stat().st_size != item["size_bytes"]:
            raise ValueError(f"Size mismatch: {relative}")
        actual_hash = _sha256(path)
        if actual_hash != item["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {relative}")
        actual_hashes[relative] = actual_hash

    checksum_lines = checksums_path.read_text(encoding="utf-8").splitlines()
    checksum_entries: dict[str, str] = {}
    for line in checksum_lines:
        digest, separator, relative = line.partition("  ")
        if not separator or len(digest) != 64:
            raise ValueError(f"Malformed checksum line: {line!r}")
        checksum_entries[relative] = digest
    expected_hashes = {
        item["relative_path"]: item["sha256"] for item in inventory
    }
    if checksum_entries != expected_hashes:
        raise ValueError("SHA256SUMS does not match handover manifest")

    all_files = {
        path.relative_to(delivery).as_posix()
        for path in delivery.rglob("*")
        if path.is_file()
    }
    checksum_files = {
        "08_Checksums/SHA256SUMS",
        "08_Checksums/handover_manifest.json",
    }
    if all_files != set(inventory_paths) | checksum_files:
        extras = sorted(all_files - (set(inventory_paths) | checksum_files))
        missing = sorted((set(inventory_paths) | checksum_files) - all_files)
        raise ValueError(f"Delivery inventory differs; extras={extras}, missing={missing}")

    missing_required = [
        relative for relative in REQUIRED_PAYLOAD if not (delivery / relative).is_file()
    ]
    if missing_required:
        raise FileNotFoundError(f"Required delivery files missing: {missing_required}")

    forbidden_parts = {".venv", "archive", "old_handovers", "old_deliveries"}
    forbidden_names = {"synthetic_banking.tar.gz"}
    for relative in all_files:
        parts = set(Path(relative).parts)
        if parts & forbidden_parts or Path(relative).name in forbidden_names:
            raise ValueError(f"Forbidden historical/environment file: {relative}")
        if Path(relative).suffix.lower() in {".tar", ".gz", ".tgz", ".zip", ".7z"}:
            raise ValueError(f"Compressed archive unexpectedly included: {relative}")
        if (delivery / relative).stat().st_size > 2 * 1024**3:
            raise ValueError(f"Suspiciously large delivery file: {relative}")

    total_size = sum((delivery / relative).stat().st_size for relative in all_files)
    return {
        "delivery": delivery.as_posix(),
        "status": "PASS",
        "payload_files": len(inventory),
        "all_files": len(all_files),
        "total_size_bytes": total_size,
        "checksum_entries": len(checksum_entries),
        "manifest_sha256": _sha256(manifest_path),
        "checksums_sha256": _sha256(checksums_path),
        "raw_dataset_included": False,
        "historical_snapshot_included": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delivery", type=Path, required=True)
    args = parser.parse_args()
    result = verify_delivery(args.delivery)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
