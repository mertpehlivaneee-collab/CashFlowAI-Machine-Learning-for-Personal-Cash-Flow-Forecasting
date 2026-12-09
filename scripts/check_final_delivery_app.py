#!/usr/bin/env python3
"""Render every dashboard page from a copied final delivery."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from streamlit.testing.v1 import AppTest


PAGES = (
    "Overview",
    "Customer Forecast",
    "Model Performance",
    "Model Explainability",
    "About and Methodology",
    "Upload Transactions",
)


def check_delivery_app(delivery: Path) -> dict:
    delivery = delivery.resolve()
    app_path = delivery / "01_Application/app.py"
    if not app_path.is_file():
        raise FileNotFoundError(app_path)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["CASHFLOWAI_DELIVERY_ROOT"] = str(delivery)
    app = AppTest.from_file(app_path, default_timeout=60).run()
    results = []
    for index, page in enumerate(PAGES):
        if index:
            app.query_params["page"] = page
            app.run()
        if app.exception:
            raise RuntimeError(f"{page} raised: {app.exception}")
        results.append(page)
    return {
        "status": "PASS",
        "delivery": delivery.as_posix(),
        "pages": results,
        "page_count": len(results),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delivery", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(check_delivery_app(args.delivery), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
