#!/usr/bin/env python3
"""Capture rendered CashFlowAI dashboard pages for formal reports."""

from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright


EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
ROOT = Path(__file__).resolve().parents[1]
PAGES = (
    ("overview_current.png", "Overview", False),
    ("model_performance_current.png", "Model Performance", False),
    ("upload_transactions_current.png", "Upload Transactions", False),
    ("upload_transactions_results_current.png", "Upload Transactions", True),
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8517")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/figures/dashboard"),
    )
    args = parser.parse_args()
    if not EDGE.is_file():
        raise FileNotFoundError(EDGE)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=str(EDGE),
            headless=True,
            args=["--disable-gpu"],
        )
        page = browser.new_page(viewport={"width": 1440, "height": 1100})
        for filename, page_name, upload_sample in PAGES:
            page.goto(
                f"{args.base_url}/?page={page_name.replace(' ', '%20')}",
                wait_until="domcontentloaded",
                timeout=60_000,
            )
            page.wait_for_selector("h1", timeout=60_000)
            page.wait_for_timeout(8_000)
            if upload_sample:
                page.set_input_files(
                    'input[type="file"]',
                    str(ROOT / "cashflowai_sample_transactions.csv"),
                )
                page.wait_for_timeout(1_000)
                page.get_by_role(
                    "button", name="Validate and forecast"
                ).click()
                page.get_by_text(
                    "Forecast generated", exact=False
                ).wait_for(timeout=60_000)
                page.wait_for_timeout(5_000)
            page.screenshot(
                path=args.output_dir / filename,
                full_page=True,
            )
            print(f"Captured {page_name}: {args.output_dir / filename}")
        browser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
