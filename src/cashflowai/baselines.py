"""Deterministic forecasting baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd


def zero_forecast(frame: pd.DataFrame) -> np.ndarray:
    return np.zeros(len(frame), dtype="float64")


def persistence_forecast(frame: pd.DataFrame) -> np.ndarray:
    return frame["lag_1_net_eur"].to_numpy(dtype="float64")


def rolling_mean_forecast(
    frame: pd.DataFrame,
    window: int,
) -> np.ndarray:
    if window not in (2, 4, 8):
        raise ValueError("Only approved rolling windows 2, 4 and 8 are supported")
    column = f"rolling_{window}_mean_eur"
    return frame[column].to_numpy(dtype="float64")


def baseline_predictions(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        "zero": zero_forecast(frame),
        "persistence": persistence_forecast(frame),
        "rolling_2": rolling_mean_forecast(frame, 2),
        "rolling_4": rolling_mean_forecast(frame, 4),
        "rolling_8": rolling_mean_forecast(frame, 8),
    }
