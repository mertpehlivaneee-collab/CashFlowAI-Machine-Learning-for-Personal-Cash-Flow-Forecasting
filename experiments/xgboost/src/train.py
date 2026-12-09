
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = ROOT / "data/interim/resampling_v2/forecasting_features.parquet"
BASE = Path(__file__).resolve().parents[1]

TARGET = "target_net_eur"

FEATURES = [
    "origin_week_index",
    "history_week_count",
    "lag_1_net_eur",
    "lag_2_net_eur",
    "lag_4_net_eur",
    "lag_8_net_eur",
    "rolling_2_mean_eur",
    "rolling_4_mean_eur",
    "rolling_8_mean_eur",
    "rolling_8_std_eur",
    "credit_sum_2_eur",
    "credit_sum_4_eur",
    "debit_sum_2_eur",
    "debit_sum_4_eur",
    "active_day_count_2w",
    "active_week_count_8w",
    "origin_week_of_year",
    "origin_month",
    "target_week_of_year",
    "target_month",
]


def calculate_metrics(y_true, y_pred):
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "signed_error": float(np.mean(y_pred - y_true)),
        "rows": int(len(y_true)),
    }


def main():
    start = time.time()

    print("Loading dataset...")
    df = pd.read_parquet(DATA_PATH)

    train = df[df["split"] == "train"]
    val = df[df["split"] == "validation"]
    test = df[df["split"] == "test"]

    X_train, y_train = train[FEATURES], train[TARGET]
    X_val, y_val = val[FEATURES], val[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]

    print(f"Training rows: {len(train):,}")
    print(f"Validation rows: {len(val):,}")
    print(f"Test rows: {len(test):,}")

    print("\nTraining XGBoost...")

    model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=1000,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        reg_lambda=5,
        reg_alpha=0.1,
        random_state=42,
        n_jobs=-1,
        eval_metric="mae",
        early_stopping_rounds=50,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=50,
    )

    print("\nEvaluating...")

    val_pred = model.predict(X_val)
    test_pred = model.predict(X_test)

    metrics = {
        "model": "XGBoost",
        "best_iteration": int(model.best_iteration),
        "validation": calculate_metrics(y_val, val_pred),
        "test": calculate_metrics(y_test, test_pred),
        "training_seconds": round(time.time() - start, 2),
        "features": FEATURES,
    }

    BASE.joinpath("models").mkdir(exist_ok=True)
    BASE.joinpath("results").mkdir(exist_ok=True)

    model.save_model(BASE / "models/xgboost_cashflow.json")

    with open(BASE / "results/xgboost_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    predictions = test[
        ["client_id", "origin_week_index", "target_week_index", TARGET]
    ].copy()

    predictions["xgboost_prediction"] = test_pred
    predictions["prediction_error"] = test_pred - y_test.to_numpy()

    predictions.to_csv(
        BASE / "results/xgboost_test_predictions.csv",
        index=False,
    )

    importance = pd.DataFrame({
        "feature": FEATURES,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)

    importance.to_csv(
        BASE / "results/xgboost_feature_importance.csv",
        index=False,
    )

    print("\n" + "=" * 50)
    print("XGBOOST TRAINING COMPLETED")
    print("=" * 50)
    print(json.dumps(metrics, indent=2))
    print(f"\nTraining time: {metrics['training_seconds']} seconds")


if __name__ == "__main__":
    main()
