"""Tests for final-delivery checksum and content verification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.verify_final_delivery import REQUIRED_PAYLOAD, verify_delivery


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _make_delivery(tmp_path: Path) -> Path:
    delivery = tmp_path / "CashFlowAI_Final_Delivery"
    inventory = []
    for index, relative in enumerate(REQUIRED_PAYLOAD):
        path = delivery / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        content = f"payload-{index}".encode()
        path.write_bytes(content)
        inventory.append(
            {
                "relative_path": relative,
                "source": "fixture",
                "size_bytes": len(content),
                "sha256": _sha256(content),
            }
        )
    checksums = delivery / "08_Checksums/SHA256SUMS"
    checksums.parent.mkdir(parents=True, exist_ok=True)
    checksums.write_text(
        "".join(
            f"{item['sha256']}  {item['relative_path']}\n" for item in inventory
        ),
        encoding="utf-8",
    )
    manifest = {
        "files": inventory,
        "file_count_before_manifest": len(inventory),
        "total_size_bytes_before_manifest": sum(
            item["size_bytes"] for item in inventory
        ),
    }
    (delivery / "08_Checksums/handover_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    return delivery


def test_delivery_verifier_accepts_complete_fixture(tmp_path: Path) -> None:
    delivery = _make_delivery(tmp_path)
    result = verify_delivery(delivery)
    assert result["status"] == "PASS"
    assert result["payload_files"] == len(REQUIRED_PAYLOAD)
    assert result["all_files"] == len(REQUIRED_PAYLOAD) + 2


def test_delivery_verifier_rejects_tampered_payload(tmp_path: Path) -> None:
    delivery = _make_delivery(tmp_path)
    target = delivery / "04_Results/test_metrics.csv"
    target.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Size mismatch"):
        verify_delivery(delivery)
