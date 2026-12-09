"""Integration check that upload features match the frozen training pipeline."""

from scripts.check_upload_feature_parity import run_check


def test_upload_feature_generation_matches_training_row() -> None:
    result = run_check(write_report=False)
    assert result["status"] == "PASS"
    assert result["features_compared"] == 20
    assert result["max_absolute_difference"] <= result["tolerance"]
