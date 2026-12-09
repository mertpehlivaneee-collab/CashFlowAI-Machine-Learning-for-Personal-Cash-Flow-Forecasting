"""CashFlowAI interactive Streamlit dashboard."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cashflowai.dashboard_data import (
    customer_forecast_detail,
    load_customer_forecast_rows,
    load_customer_rows,
    load_feature_importance,
    load_manifest,
    load_predictions,
    load_subgroup_metrics,
    load_test_metrics,
    resolve_paths,
)
from cashflowai.metrics import mae, rmse
from upload_backend import predict_uploaded_transactions


st.set_page_config(
    page_title="CashFlowAI",
    page_icon="€",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
    [data-testid="stMetricValue"] {font-size: 1.45rem;}
    .notice {padding: 0.8rem 1rem; border-left: 4px solid #2d6a8a;
             background: #eef6fa; margin: 0.6rem 0;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def _manifest() -> dict:
    return load_manifest()


@st.cache_data(show_spinner=False)
def _test_metrics():
    return load_test_metrics()


@st.cache_data(show_spinner=False)
def _subgroup_metrics():
    return load_subgroup_metrics()


@st.cache_data(show_spinner=False)
def _predictions(selected_only=False):
    return load_predictions(selected_only=selected_only)


@st.cache_data(show_spinner=False)
def _customer_rows():
    return load_customer_rows()


@st.cache_data(show_spinner=False)
def _customer_detail(pseudonym: str, origin: int):
    return customer_forecast_detail(pseudonym, origin)


@st.cache_data(show_spinner=False)
def _importance():
    return load_feature_importance()


def _money(value: float) -> str:
    return f"{value:,.2f} EUR"


def _population() -> dict:
    """Return population metadata, with fallbacks for older manifests."""
    manifest = _manifest()
    population = manifest.get("population") or {}
    predictor_contract = manifest.get("predictor_contract") or {}

    return {
        "eligible_customers": population.get("eligible_customers", 189608),
        "sample_customers": population.get("sample_customers", 5000),
        "approved_predictors": population.get(
            "approved_predictors",
            predictor_contract.get("feature_count", 18),
        ),
    }


def _sidebar() -> str:
    st.sidebar.title("CashFlowAI")
    st.sidebar.caption("Personal cash-flow forecasting")
    pages = (
        "Overview",
        "Customer Forecast",
        "Model Performance",
        "Model Explainability",
        "About and Methodology",
        "Upload Transactions",
    )
    requested = st.query_params.get("page", "Overview")
    if requested not in pages:
        requested = "Overview"
    page = st.sidebar.radio("Navigate", pages, index=pages.index(requested))
    st.sidebar.markdown("---")
    st.sidebar.info(
        "Synthetic-data academic prototype. Historical test predictions are "
        "retrospective demonstrations, not live financial advice."
    )
    return page


def overview() -> None:
    manifest = _manifest()
    metrics = _test_metrics()
    selected = manifest["selection_decision"]["chosen_candidate"]
    selected_row = metrics.loc[metrics["candidate"] == selected].iloc[0]
    best_baseline = metrics.loc[metrics["family"] == "baseline"].sort_values("mae").iloc[0]
    st.title("CashFlowAI")
    st.subheader("Personal cash-flow forecasting")
    st.markdown(
        "Forecast next-week net personal bank-transaction cash flow in EUR "
        "from past weekly credits and debits."
    )
    cols = st.columns(4)
    cols[0].metric("Test customers", f"{selected_row['customers']:,}")
    cols[1].metric("Test forecasts", f"{selected_row['rows']:,}")
    cols[2].metric("Final model MAE", _money(selected_row["mae"]))
    cols[3].metric("Final model RMSE", _money(selected_row["rmse"]))
    st.markdown(
        f"<div class='notice'><strong>Selected deployment candidate:</strong> "
        f"{selected}<br><strong>Strongest test baseline:</strong> "
        f"{best_baseline['candidate']} ({_money(best_baseline['mae'])} MAE)</div>",
        unsafe_allow_html=True,
    )
    st.subheader("Dataset and design")
    a, b, c = st.columns(3)
    population = _population()
    a.metric("Eligible population", f"{population['eligible_customers']:,}")
    b.metric("Fixed sample", f"{population['sample_customers']:,}")
    c.metric("Approved predictors", str(population["approved_predictors"]))
    st.write(
        "The LabX synthetic bank export contains 200,000 Private customers. "
        "The V2 sample is stratified by monetary volume and observed-week "
        "transaction frequency. Train, validation and test customers are disjoint."
    )
    st.subheader("Model comparison on the untouched test customers")
    chart = px.bar(
        metrics.sort_values("mae"),
        x="mae",
        y="candidate",
        orientation="h",
        labels={"mae": "MAE (EUR)", "candidate": "Method"},
        color="family",
        title="Test MAE by method",
    )
    st.plotly_chart(chart, width="stretch")
    st.caption(
        "MAE and RMSE are measured in EUR. Lower is better. The test split was "
        "opened only after model selection was frozen."
    )


def customer_forecast() -> None:
    rows = _customer_rows()
    customers = sorted(rows["pseudonym"].unique())
    st.title("Customer Forecast")
    st.caption("Retrospective held-out-test demonstration")
    pseudonym = st.selectbox("Customer", customers)
    selected_rows = rows.loc[rows["pseudonym"] == pseudonym].sort_values(
        "origin_week_index"
    )
    origins = selected_rows["origin_week_index"].tolist()
    origin = st.selectbox(
        "Forecast origin week",
        origins,
        index=len(origins) - 1,
        format_func=lambda value: (
            f"Week {value} ending "
            f"{selected_rows.loc[selected_rows['origin_week_index'] == value, 'origin_week_end'].iloc[0]}"
        ),
    )
    detail = _customer_detail(pseudonym, int(origin))
    selected = detail["selected"]
    history = detail["history"].tail(16)
    preds = detail["predictions"]
    st.markdown(
        f"**Origin:** {selected['origin_week_start']} to {selected['origin_week_end']}  \n"
        f"**Target:** {selected['target_week_start']} to {selected['target_week_end']}  \n"
        f"**Actual target:** {_money(selected['target_net_eur'])}  \n"
        f"**Final prediction:** {_money(selected['prediction'])}  \n"
        f"**Absolute error:** {_money(selected['absolute_error'])}"
    )
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=history["week_index"],
            y=history["weekly_credit_eur"],
            name="Credits",
            marker_color="#3b82a0",
        )
    )
    fig.add_trace(
        go.Bar(
            x=history["week_index"],
            y=-history["weekly_debit_eur"],
            name="Debits",
            marker_color="#d36b4b",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=history["week_index"],
            y=history["weekly_net_eur"],
            name="Net cash flow",
            mode="lines+markers",
            line={"color": "#173f5f", "width": 3},
        )
    )
    fig.add_vline(
        x=origin,
        line_dash="dash",
        annotation_text="Forecast origin",
    )
    fig.update_layout(
        title="Observed weekly history",
        xaxis_title="Week index",
        yaxis_title="EUR",
        barmode="relative",
        legend_orientation="h",
    )
    st.plotly_chart(fig, width="stretch")
    prediction_table = preds[
        ["model", "prediction", "absolute_error"]
    ].sort_values("prediction")
    st.subheader("Predictions for the same target row")
    st.dataframe(
        prediction_table.rename(
            columns={
                "model": "Method",
                "prediction": "Prediction (EUR)",
                "absolute_error": "Absolute error (EUR)",
            }
        ),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "This is an archived test-period forecast. It is not a live forecast "
        "and does not represent an account balance."
    )


def performance() -> None:
    metrics = _test_metrics()
    selected = _predictions(selected_only=True)
    subgroup = _subgroup_metrics()
    st.title("Model Performance")
    st.caption("Test-period results. Filters describe subsets; they do not rerun model selection.")
    left, right = st.columns(2)
    families = sorted(metrics["family"].unique())
    chosen_families = left.multiselect("Method family", families, default=families)
    filtered_metrics = metrics.loc[metrics["family"].isin(chosen_families)]
    chart = px.bar(
        filtered_metrics.sort_values("mae"),
        x="mae",
        y="candidate",
        orientation="h",
        color="rmse",
        labels={"mae": "MAE (EUR)", "rmse": "RMSE (EUR)"},
        title="Filtered test comparison",
    )
    left.plotly_chart(chart, width="stretch")
    strata = sorted(selected["stratum"].dropna().unique())
    chosen_strata = right.multiselect("Sampling stratum", strata, default=strata)
    subset = selected.loc[selected["stratum"].isin(chosen_strata)].copy()
    if subset.empty:
        right.warning("No rows match the selected filters.")
    else:
        filtered_mae = mae(subset["target_net_eur"], subset["prediction"])
        filtered_rmse = rmse(subset["target_net_eur"], subset["prediction"])
        right.metric("Filtered MAE", _money(filtered_mae))
        right.metric("Filtered RMSE", _money(filtered_rmse))
        right.write(f"Rows: {len(subset):,}; customers: {subset['client_id'].nunique():,}")
    st.subheader("Per-customer error distribution")
    customer_error = (
        selected.groupby("pseudonym")["absolute_error"].mean().reset_index()
    )
    st.plotly_chart(
        px.histogram(customer_error, x="absolute_error", nbins=40,
                     labels={"absolute_error": "Per-customer MAE (EUR)"}),
        width="stretch",
    )
    st.subheader("Error by sampling stratum")
    stratum_metrics = subgroup.loc[subgroup["dimension"] == "stratum"]
    st.plotly_chart(
        px.bar(
            stratum_metrics,
            x="value",
            y="mae",
            labels={"value": "Stratum", "mae": "MAE (EUR)"},
            title="MAE by stratum",
        ),
        width="stretch",
    )


def explainability() -> None:
    importance = _importance().sort_values("gain", ascending=True).tail(18)
    st.title("Model Explainability")
    st.caption(
        "Feature associations are descriptive. They do not establish causal "
        "effects on future cash flow."
    )
    st.plotly_chart(
        px.bar(
            importance,
            x="gain",
            y="feature",
            orientation="h",
            labels={"gain": "LightGBM gain", "feature": "Feature"},
            title="Feature importance by gain",
        ),
        width="stretch",
    )
    paths = resolve_paths()
    shap_png = paths.figures / "shap_summary.png"
    if shap_png.is_file():
        st.subheader("SHAP summary")
        st.image(str(shap_png), caption="SHAP values on a deterministic sample")
    else:
        st.info("SHAP summary image is unavailable; gain and split importance remain available.")
    try:
        shap_values = pd.read_csv(paths.shap_values)
        st.subheader("SHAP sample summary")
        mean_abs = (
            shap_values.drop(columns=["sample_row"])
            .abs()
            .mean()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
        )
        mean_abs.columns = ["feature", "mean_abs_shap"]
        st.plotly_chart(
            px.bar(
                mean_abs,
                x="mean_abs_shap",
                y="feature",
                orientation="h",
                labels={"mean_abs_shap": "Mean |SHAP|", "feature": "Feature"},
            ),
            width="stretch",
        )
    except FileNotFoundError:
        st.info("Saved SHAP values are unavailable.")
    st.warning(
        "SHAP values explain model associations in this synthetic evaluation. "
        "They do not show what would happen in real life."
    )


def about() -> None:
    manifest = _manifest()
    population = _population()
    st.title("About and Methodology")
    st.markdown(
        f"""
### Research question

How accurately can machine-learning models forecast the next week's net bank
transaction cash flow for individual banking customers compared with simple
forecasting methods?

### Dataset

The project uses a synthetic LabX banking export with 200,000 Private
customers. The frozen V2 design samples {population['sample_customers']:,}
eligible customers from {population['eligible_customers']:,}
eligible customer profiles.

### Weekly calculation

Weekly net cash flow is weekly credits minus weekly debits in EUR. It is not a
full accounting cash-flow statement and does not represent account balance.

### Evaluation

Train, validation and test customers are disjoint. The untouched test split is
used only after model selection. The primary metric is MAE in EUR; RMSE is
secondary.

### Responsible use

This is an academic prototype on synthetic data. It must not be used for
credit decisions, financial advice, overdraft detection or claims about
real-world customer behaviour.

### Team

Mekha Molly Raju, Mert Pehlivan, Rahul Ravi.
"""
    )



def upload_transactions() -> None:
    st.title("Upload Transactions")
    st.caption("Upload historical bank transactions to forecast next week's net cash flow.")
    st.info(
        "Upload transaction-level CSV data. This prototype aggregates transactions "
        "into Monday-Sunday weeks and uses the saved CatBoost experiment model."
    )

    with st.expander("CSV format and requirements", expanded=True):
        st.markdown(
            """
            Required columns:

            - `customer_id` — customer identifier (the source field `client_id_fk` is also accepted)
            - `book_date` — transaction date in `YYYY-MM-DD` format
            - `amount_eur` — positive transaction amount in EUR
            - `dc_indicator` — `C` for credit or `D` for debit

            Each customer needs at least **8 complete consecutive weeks** of transaction history.
            Weeks without transactions after the first observed week are treated as zero-activity weeks.
            """
        )
        st.caption(
            "Use synthetic or anonymised data only. Do not upload real personal banking information."
        )

    uploaded = st.file_uploader(
        "Choose a transaction CSV file",
        type=["csv"],
        key="transaction_upload",
    )
    if uploaded is None:
        st.write("No file uploaded yet.")
        return

    try:
        raw = pd.read_csv(uploaded)
        st.write(f"Uploaded **{len(raw):,} transaction rows**.")
        with st.expander("Preview uploaded CSV"):
            st.dataframe(raw.head(20), use_container_width=True, hide_index=True)

        if st.button("Validate and forecast", type="primary", use_container_width=True):
            with st.spinner("Validating transactions, building weekly features and running CatBoost..."):
                results, clean, skipped = predict_uploaded_transactions(raw)

            st.success(f"Forecast generated for {len(results):,} customer(s).")
            total = results["predicted_net_cash_flow_eur"].sum()
            avg = results["predicted_net_cash_flow_eur"].mean()
            positive = int((results["predicted_net_cash_flow_eur"] >= 0).sum())

            c1, c2, c3 = st.columns(3)
            c1.metric("Customers forecast", f"{len(results):,}")
            c2.metric("Total predicted net flow", f"€{total:,.2f}")
            c3.metric("Non-negative forecasts", f"{positive:,}")

            st.subheader("Customer-level forecast")
            st.dataframe(results, use_container_width=True, hide_index=True)

            fig = px.bar(
                results.sort_values("predicted_net_cash_flow_eur"),
                x="customer_id",
                y="predicted_net_cash_flow_eur",
                color="predicted_net_cash_flow_eur",
                color_continuous_scale=["#dc6262", "#e7b45b", "#27966f"],
                labels={
                    "customer_id": "Customer",
                    "predicted_net_cash_flow_eur": "Predicted net cash flow (EUR)",
                },
                title="Predicted net cash flow for the following week",
            )
            st.plotly_chart(fig, use_container_width=True)

            st.download_button(
                "Download forecast results",
                results.to_csv(index=False).encode("utf-8"),
                file_name="cashflowai_uploaded_forecasts.csv",
                mime="text/csv",
            )

            if not skipped.empty:
                st.warning(
                    f"{len(skipped)} customer(s) were skipped because they did not "
                    "have enough complete weekly history."
                )
                st.dataframe(skipped, use_container_width=True, hide_index=True)

            with st.expander("Validated transaction data"):
                st.dataframe(clean.head(30), use_container_width=True, hide_index=True)

            st.warning(
                "Research limitation: the CatBoost experiment's 20-feature input "
                "includes calendar/history fields. This upload adapter reconstructs "
                "those fields from the documented weekly rules. Its live-upload "
                "predictions should be treated as experimental until feature-by-feature "
                "parity with the training preprocessing script is tested."
            )
    except Exception as exc:
        st.error(f"Upload or forecasting failed: {exc}")

def main() -> None:
    page = _sidebar()
    try:
        if page == "Overview":
            overview()
        elif page == "Customer Forecast":
            customer_forecast()
        elif page == "Model Performance":
            performance()
        elif page == "Model Explainability":
            explainability()
        elif page == "Upload Transactions":
            upload_transactions()
        else:
            about()
    except FileNotFoundError as exc:
        st.error(f"Required dashboard artifact is missing: {exc}")
        st.info("Run the modeling pipeline and verify the delivery checksums.")
    except Exception as exc:
        st.error(f"Dashboard could not render this selection: {exc}")


if __name__ == "__main__":
    main()
