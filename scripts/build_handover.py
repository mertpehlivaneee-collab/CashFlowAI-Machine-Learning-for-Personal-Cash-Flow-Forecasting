#!/usr/bin/env python3
"""Build the verified CashFlowAI Downloads handover package."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DESTINATION = Path.home() / "Downloads" / "CashFlowAI_Handover"
REPORT = ROOT / "reports/stage_04g_project_status_and_roadmap.md"
PDF_NAME = "CashFlowAI_Project_Status_and_Roadmap.pdf"


HANDOVER_FILES = (
    (
        "data/interim/resampling_v2/forecasting_features.parquet",
        "01_Model_Inputs/forecasting_features.parquet",
        "Primary model feature and target dataset",
    ),
    (
        "data/interim/resampling_v2/split_manifest.parquet",
        "01_Model_Inputs/split_manifest.parquet",
        "Frozen customer-disjoint split",
    ),
    (
        "data/interim/resampling_v2/customer_week_panel.parquet",
        "02_Reference_Data/customer_week_panel.parquet",
        "Weekly cash-flow reference panel",
    ),
    (
        "data/interim/resampling_v2/sampled_transactions.parquet",
        "02_Reference_Data/sampled_transactions.parquet",
        "Full 20-column sampled source artifact",
    ),
    (
        "data/interim/resampling_v2/sampled_customers.parquet",
        "02_Reference_Data/sampled_customers.parquet",
        "Sampled customer segment reference",
    ),
    (
        "data/interim/resampling_v2/sample_manifest.parquet",
        "02_Reference_Data/sample_manifest.parquet",
        "Deterministic V2 sample manifest",
    ),
    (
        "data/interim/resampling_v2/eligible_customer_profile.parquet",
        "02_Reference_Data/eligible_customer_profile.parquet",
        "Full eligible-population profile",
    ),
    (
        "data/interim/resampling_v2/resampling_metadata.json",
        "02_Reference_Data/resampling_metadata.json",
        "Stage 04E sampling metadata",
    ),
    (
        "data/interim/resampling_v2/preprocessing_completion_manifest.json",
        "02_Reference_Data/preprocessing_completion_manifest.json",
        "Final preprocessing completion and checksum manifest",
    ),
    (
        "data/interim/resampling_v2/extraction_summary.json",
        "02_Reference_Data/extraction_summary.json",
        "Extraction validation summary",
    ),
    (
        "data/interim/resampling_v2/weekly_panel_build_metadata.json",
        "02_Reference_Data/weekly_panel_build_metadata.json",
        "Weekly panel schema and validation metadata",
    ),
    (
        "data/interim/resampling_v2/feature_build_summary.json",
        "02_Reference_Data/feature_build_summary.json",
        "Feature schema and validation summary",
    ),
    (
        "data/interim/resampling_v2/forecasting_feature_runtime.json",
        "02_Reference_Data/forecasting_feature_runtime.json",
        "Feature runtime metadata",
    ),
    (
        "README.md",
        "03_Documentation/Project_README.md",
        "Current project README",
    ),
    (
        "docs/data/resampling_v2_methodology.md",
        "03_Documentation/V2_Methodology.md",
        "Official V2 preprocessing methodology",
    ),
    (
        "reports/data_inspection/resampling_v2_methodology.md",
        "03_Documentation/V2_Sampling_Report.md",
        "V2 sampling evidence",
    ),
    (
        "reports/data_inspection/resampling_v2_preprocessing_summary.md",
        "03_Documentation/V2_Preprocessing_Summary.md",
        "V2 downstream preprocessing summary",
    ),
    (
        "reports/audits/stage_04f_independent_audit.md",
        "03_Documentation/Stage_04F_Independent_Audit.md",
        "Historical independent audit",
    ),
    (
        "reports/audits/stage_04f_schema_correction.md",
        "03_Documentation/Stage_04F_Schema_Correction.md",
        "Full-schema correction report",
    ),
    (
        "docs/data/v2_data_dictionary.md",
        "03_Documentation/V2_Data_Dictionary.md",
        "V2 field and model-input dictionary",
    ),
    (
        "docs/project_management/reproduction_instructions.md",
        "03_Documentation/Reproduction_Instructions.md",
        "V2 rebuild and verification instructions",
    ),
    (
        "docs/project_management/scope_change_decision.md",
        "03_Documentation/Academic_Scope_And_Approval_Status.md",
        "Scope decision, methodology status and academic approval requirements",
    ),
    (
        "reports/stage_04g_project_status_and_roadmap.md",
        "03_Documentation/Project_Status_and_Roadmap.md",
        "Plain-English project report",
    ),
    (
        "reports/audits/stage_04g_closure.md",
        "03_Documentation/Stage_04G_Closure_Audit.md",
        "Final Stage 04G PASS/FAIL closure checklist",
    ),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _inline_markdown(value: str) -> str:
    value = html.escape(value)
    value = re.sub(r"`([^`]+)`", r"<code>\1</code>", value)
    value = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", value)
    value = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"<a href=\"\2\">\1</a>", value)
    return value


def _markdown_to_html(markdown: str) -> str:
    lines = markdown.splitlines()
    output: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if not line.strip():
            index += 1
            continue
        if line.startswith("```"):
            index += 1
            code_lines = []
            while index < len(lines) and not lines[index].startswith("```"):
                code_lines.append(lines[index])
                index += 1
            index += 1
            output.append(
                "<pre><code>"
                + html.escape("\n".join(code_lines))
                + "</code></pre>"
            )
            continue
        heading = re.match(r"^(#{1,6})\s+(.*)$", line)
        if heading:
            level = len(heading.group(1))
            output.append(
                f"<h{level}>{_inline_markdown(heading.group(2))}</h{level}>"
            )
            index += 1
            continue
        if line.startswith("|"):
            table_lines = []
            while index < len(lines) and lines[index].startswith("|"):
                table_lines.append(lines[index])
                index += 1
            rows = []
            for table_line in table_lines:
                cells = [cell.strip() for cell in table_line.strip("|").split("|")]
                if all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
                    continue
                rows.append(cells)
            output.append("<table>")
            for row_index, row in enumerate(rows):
                element = "th" if row_index == 0 else "td"
                output.append("<tr>")
                output.extend(
                    f"<{element}>{_inline_markdown(cell)}</{element}>"
                    for cell in row
                )
                output.append("</tr>")
            output.append("</table>")
            continue
        if line.startswith("- "):
            items = []
            while index < len(lines) and lines[index].startswith("- "):
                items.append(lines[index][2:])
                index += 1
            output.append("<ul>")
            output.extend(f"<li>{_inline_markdown(item)}</li>" for item in items)
            output.append("</ul>")
            continue
        numbered = re.match(r"^\d+\.\s+(.*)$", line)
        if numbered:
            items = []
            while index < len(lines):
                match = re.match(r"^\d+\.\s+(.*)$", lines[index])
                if not match:
                    break
                items.append(match.group(1))
                index += 1
            output.append("<ol>")
            output.extend(f"<li>{_inline_markdown(item)}</li>" for item in items)
            output.append("</ol>")
            continue
        paragraph = [line.strip()]
        index += 1
        while (
            index < len(lines)
            and lines[index].strip()
            and not re.match(r"^(#{1,6}\s|```|\||- |\d+\.\s)", lines[index])
        ):
            paragraph.append(lines[index].strip())
            index += 1
        output.append(
            "<p>" + _inline_markdown(" ".join(paragraph)) + "</p>"
        )
    return "\n".join(output)


def _find_edge() -> Path:
    candidates = sorted(
        (Path("C:/Program Files (x86)/Microsoft/Edge/Application")).glob(
            "*/msedge.exe"
        )
    )
    default = Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")
    if default.is_file():
        return default
    if candidates:
        return candidates[-1]
    raise FileNotFoundError("Microsoft Edge was not found")


def _render_pdf(markdown_path: Path, pdf_path: Path) -> None:
    body = _markdown_to_html(markdown_path.read_text(encoding="utf-8"))
    document = (
        "<!doctype html><html><head><meta charset=\"utf-8\">"
        "<style>"
        "@page{size:A4;margin:16mm}"
        "body{font-family:Calibri,Arial,sans-serif;font-size:10.5pt;"
        "line-height:1.38;color:#1f2933}"
        "h1{font-size:20pt;color:#123b5d}h2{font-size:15pt;color:#175a78;"
        "border-bottom:1px solid #b9c7d0;padding-bottom:3px}"
        "h3{font-size:12pt;color:#234e70}table{border-collapse:collapse;"
        "width:100%;margin:8px 0;font-size:9pt}th,td{border:1px solid #aab7c4;"
        "padding:4px;vertical-align:top}th{background:#e8f0f5}"
        "code{font-family:Consolas,monospace;background:#f3f4f6;padding:1px 3px}"
        "pre{white-space:pre-wrap;background:#f3f4f6;padding:8px;border-left:3px solid #527a91}"
        "li{margin:2px 0}p{margin:5px 0}"
        "</style></head><body>"
        + body
        + "</body></html>"
    )
    with tempfile.TemporaryDirectory(prefix="cashflowai_pdf_") as temp_dir:
        html_path = Path(temp_dir) / "report.html"
        html_path.write_text(document, encoding="utf-8")
        edge = _find_edge()
        result = subprocess.run(
            [
                str(edge),
                "--headless",
                "--disable-gpu",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path}",
                html_path.resolve().as_uri(),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode != 0 or not pdf_path.is_file():
            raise RuntimeError(
                "PDF generation failed: "
                + (result.stderr or result.stdout or "no output")
            )
    if pdf_path.read_bytes()[:4] != b"%PDF":
        raise ValueError("Generated handover file is not a PDF")


def build_handover(destination: Path = DEFAULT_DESTINATION) -> dict[str, object]:
    if destination.exists():
        raise FileExistsError(
            f"Handover destination already exists and was not overwritten: {destination}"
        )
    destination.mkdir(parents=True)
    for folder in (
        "01_Model_Inputs",
        "02_Reference_Data",
        "03_Documentation",
        "04_Checksums",
    ):
        (destination / folder).mkdir()

    inventory = []
    for source_relative, destination_relative, role in HANDOVER_FILES:
        source = ROOT / source_relative
        target = destination / destination_relative
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copy2(source, target)
        source_hash = _sha256(source)
        destination_hash = _sha256(target)
        if source_hash != destination_hash:
            raise ValueError(f"Hash mismatch after copying {source_relative}")
        inventory.append(
            {
                "relative_path": destination_relative,
                "size_bytes": target.stat().st_size,
                "sha256": destination_hash,
                "role": role,
                "source_location": source_relative,
            }
        )

    pdf_path = destination / "03_Documentation" / PDF_NAME
    _render_pdf(REPORT, pdf_path)
    inventory.append(
        {
            "relative_path": f"03_Documentation/{PDF_NAME}",
            "size_bytes": pdf_path.stat().st_size,
            "sha256": _sha256(pdf_path),
            "role": "Plain-English PDF project status and roadmap",
            "source_location": "reports/stage_04g_project_status_and_roadmap.md",
        }
    )

    checksums_path = destination / "04_Checksums/SHA256SUMS"
    checksum_lines = [
        f"{item['sha256']}  {item['relative_path']}"
        for item in sorted(inventory, key=lambda value: value["relative_path"])
    ]
    checksums_path.write_text(
        "\n".join(checksum_lines) + "\n", encoding="utf-8", newline="\n"
    )

    manifest = {
        "schema_version": "1.0",
        "destination": str(destination),
        "files": inventory,
        "file_count_before_manifest": len(inventory),
        "total_size_bytes_before_manifest": sum(
            item["size_bytes"] for item in inventory
        ),
        "checksums_file": {
            "relative_path": "04_Checksums/SHA256SUMS",
            "size_bytes": checksums_path.stat().st_size,
            "sha256": _sha256(checksums_path),
        },
        "verification": {
            "source_destination_hashes_match": True,
            "pdf_created": pdf_path.is_file(),
            "raw_source_included": False,
            "historical_snapshot_included": False,
        },
    }
    manifest_path = destination / "04_Checksums/handover_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    all_files = sorted(path for path in destination.rglob("*") if path.is_file())
    return {
        "destination": str(destination),
        "file_count": len(all_files),
        "total_size_bytes": sum(path.stat().st_size for path in all_files),
        "pdf_size_bytes": pdf_path.stat().st_size,
        "manifest_sha256": _sha256(manifest_path),
        "checksums_sha256": _sha256(checksums_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION)
    args = parser.parse_args()
    summary = build_handover(args.destination)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
