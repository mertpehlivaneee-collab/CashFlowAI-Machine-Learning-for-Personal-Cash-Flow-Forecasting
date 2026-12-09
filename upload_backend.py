"""CSV validation, weekly feature engineering, and CatBoost inference for CashFlowAI."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from catboost import CatBoostRegressor

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "experiments" / "catboost" / "models" / "catboost_cashflow.cbm"
CALENDAR_START = pd.Timestamp("2024-01-01")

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

REQUIRED_COLUMNS = ["customer_id", "book_date", "amount_eur", "dc_indicator"]


@st.cache_resource
def load_catboost_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"CatBoost model not found: {MODEL_PATH}")
    model = CatBoostRegressor()
    model.load_model(str(MODEL_PATH))
    return model


def _normalise_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Accept friendly column names and the project's source transaction names."""
    aliases = {
        "client_id_fk": "customer_id",
        "client_id": "customer_id",
        "transaction_date": "book_date",
        "date": "book_date",
        "amount": "amount_eur",
        "direction": "dc_indicator",
    }
    frame = frame.rename(columns={c: aliases.get(c, c) for c in frame.columns})
    return frame


def validate_transactions(upload: pd.DataFrame) -> pd.DataFrame:
    df = _normalise_columns(upload.copy())
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            "Missing required columns: " + ", ".join(missing)
            + ". Required: customer_id, book_date, amount_eur, dc_indicator."
        )

    df = df[REQUIRED_COLUMNS].copy()
    if df.isna().any().any():
        raise ValueError("Required fields contain blank values. Please correct the CSV and upload it again.")

    df["customer_id"] = df["customer_id"].astype(str).str.strip()
    if (df["customer_id"] == "").any():
        raise ValueError("customer_id cannot be blank.")

    df["book_date"] = pd.to_datetime(
        df["book_date"], format="mixed", errors="coerce"
    )
    df["amount_eur"] = pd.to_numeric(df["amount_eur"], errors="coerce")
    df["dc_indicator"] = df["dc_indicator"].astype(str).str.strip().str.upper()

    if df["book_date"].isna().any():
        raise ValueError("book_date contains invalid dates. Use YYYY-MM-DD.")
    amounts = df["amount_eur"].to_numpy(dtype=float)
    if not np.isfinite(amounts).all() or (amounts <= 0).any():
        raise ValueError(
            "amount_eur must contain finite positive numeric EUR amounts."
        )
    invalid_direction = sorted(set(df["dc_indicator"]) - {"C", "D"})
    if invalid_direction:
        raise ValueError("dc_indicator must contain only C (credit) or D (debit).")

    # Monday-Sunday weeks; source project treats each transaction date as one active day.
    df["week_start"] = df["book_date"].dt.to_period("W-SUN").dt.start_time
    return df.sort_values(["customer_id", "book_date"]).reset_index(drop=True)


def build_customer_features(transactions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the 20 CatBoost input features from each customer's weekly history."""
    weekly = (
        transactions.assign(
            credit_eur=np.where(transactions["dc_indicator"].eq("C"), transactions["amount_eur"], 0.0),
            debit_eur=np.where(transactions["dc_indicator"].eq("D"), transactions["amount_eur"], 0.0),
        )
        .groupby(["customer_id", "week_start"], as_index=False)
        .agg(
            weekly_credit_eur=("credit_eur", "sum"),
            weekly_debit_eur=("debit_eur", "sum"),
            active_day_count=("book_date", lambda s: s.dt.normalize().nunique()),
        )
    )
    weekly["weekly_net_eur"] = weekly["weekly_credit_eur"] - weekly["weekly_debit_eur"]

    feature_rows = []
    skipped = []
    for customer, group in weekly.groupby("customer_id"):
        group = group.sort_values("week_start").set_index("week_start")
        # Only use complete Monday-Sunday weeks. A week ending after the last
        # Sunday represented in the upload is treated as incomplete.
        last_transaction_date = transactions.loc[
            transactions["customer_id"] == customer, "book_date"
        ].max().normalize()
        last_complete_sunday = last_transaction_date - pd.Timedelta(
            days=(last_transaction_date.weekday() + 1) % 7
        )
        last_complete_monday = last_complete_sunday - pd.Timedelta(days=6)
        first_week = group.index.min()
        if last_complete_monday < first_week:
            skipped.append({"customer_id": customer, "reason": "No complete week in uploaded data"})
            continue

        calendar = pd.date_range(first_week, last_complete_monday, freq="7D")
        panel = group.drop(columns=["customer_id"], errors="ignore").reindex(
            calendar, fill_value=0.0
        )
        panel.index.name = "week_start"
        panel["weekly_credit_eur"] = panel["weekly_credit_eur"].astype(float)
        panel["weekly_debit_eur"] = panel["weekly_debit_eur"].astype(float)
        panel["weekly_net_eur"] = panel["weekly_credit_eur"] - panel["weekly_debit_eur"]
        panel["active_day_count"] = panel["active_day_count"].astype(float)

        if len(panel) < 8:
            skipped.append({"customer_id": customer, "reason": f"Only {len(panel)} complete weeks; at least 8 required"})
            continue

        tail = panel.tail(8)
        net = tail["weekly_net_eur"].to_numpy(dtype=float)
        credits = tail["weekly_credit_eur"].to_numpy(dtype=float)
        debits = tail["weekly_debit_eur"].to_numpy(dtype=float)
        active_days = tail["active_day_count"].to_numpy(dtype=float)

        origin = panel.index[-1]
        target = origin + pd.Timedelta(days=7)
        origin_index = int((origin - CALENDAR_START).days // 7)
        history_week_count = int(len(panel))

        features = {
            "origin_week_index": origin_index,
            "history_week_count": history_week_count,
            "lag_1_net_eur": net[-1],
            "lag_2_net_eur": net[-2],
            "lag_4_net_eur": net[-4],
            "lag_8_net_eur": net[-8],
            "rolling_2_mean_eur": float(np.mean(net[-2:])),
            "rolling_4_mean_eur": float(np.mean(net[-4:])),
            "rolling_8_mean_eur": float(np.mean(net)),
            "rolling_8_std_eur": float(np.std(net, ddof=0)),
            "credit_sum_2_eur": float(np.sum(credits[-2:])),
            "credit_sum_4_eur": float(np.sum(credits[-4:])),
            "debit_sum_2_eur": float(np.sum(debits[-2:])),
            "debit_sum_4_eur": float(np.sum(debits[-4:])),
            "active_day_count_2w": float(np.sum(active_days[-2:])),
            "active_week_count_8w": int(np.count_nonzero((credits + debits) > 0)),
            "origin_week_of_year": int(origin.isocalendar().week),
            "origin_month": int(origin.month),
            "target_week_of_year": int(target.isocalendar().week),
            "target_month": int(target.month),
        }
        feature_rows.append({
            "customer_id": str(customer),
            "last_complete_week": origin.date().isoformat(),
            "forecast_week_start": target.date().isoformat(),
            **features,
        })

    features_df = pd.DataFrame(feature_rows)
    skipped_df = pd.DataFrame(skipped, columns=["customer_id", "reason"])
    if features_df.empty:
        raise ValueError(
            "No customer has at least 8 complete weeks of history. "
            "Upload more historical transactions."
        )
    return features_df, skipped_df


def predict_uploaded_transactions(upload: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    clean = validate_transactions(upload)
    feature_rows, skipped = build_customer_features(clean)
    model = load_catboost_model()
    predictions = model.predict(feature_rows[FEATURES])
    results = feature_rows[["customer_id", "last_complete_week", "forecast_week_start"]].copy()
    results["predicted_net_cash_flow_eur"] = np.round(predictions.astype(float), 2)
    return results, clean, skipped
