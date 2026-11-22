"""Stage 04G active documentation and default-path checks."""

from __future__ import annotations

from pathlib import Path

from scripts import build_forecasting_features as features
from scripts import build_weekly_cashflow as weekly
from scripts import extract_sampled_transactions as extraction


ROOT = Path(__file__).resolve().parents[1]


def test_active_v2_documentation_exists() -> None:
    expected = (
        "README.md",
        "docs/data/resampling_v2_methodology.md",
        "docs/data/v2_data_dictionary.md",
        "docs/project_management/architecture_and_data_flow.md",
        "docs/project_management/reproduction_instructions.md",
        "reports/stage_04g_project_status_and_roadmap.md",
    )
    for relative_path in expected:
        assert (ROOT / relative_path).is_file(), relative_path


def test_active_preprocessing_defaults_are_v2() -> None:
    v2 = "data/interim/resampling_v2"
    assert v2 in extraction.PROFILE_PATH.as_posix()
    assert v2 in extraction.SAMPLE_MANIFEST.as_posix()
    assert v2 in extraction.TRANSACTION_OUTPUT.as_posix()
    assert v2 in weekly.TRANSACTIONS_PATH.as_posix()
    assert v2 in weekly.SAMPLE_MANIFEST_PATH.as_posix()
    assert v2 in weekly.SPLIT_MANIFEST_PATH.as_posix()
    assert v2 in weekly.PANEL_PATH.as_posix()
    assert v2 in features.FEATURES_PATH.as_posix()


def test_active_docs_mark_old_specs_as_historical() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "retained as historical evidence" in readme
    assert "V2 document is current" in readme
    assert "Model training and model evaluation have **not** been completed" in readme
