import base64
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import pyarrow.dataset as ds
from streamlit.errors import StreamlitSecretNotFoundError

from src.ai_assistant import GeminiAPIError, generate_reply, resolve_api_key

ROOT = Path(__file__).resolve().parent
logo_svg = base64.b64encode(
    (ROOT / "assets" / "nero-logo.svg").read_bytes()
).decode("ascii")

st.set_page_config(
    page_title="NERO Inventory Intelligence",
    page_icon=str(ROOT / "assets" / "nero-favicon.png"),
    layout="wide",
)

st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background: var(--background-color);
    color: var(--text-color);
}
[data-testid="stHeader"] { background: transparent; }
main .block-container { padding-top: 2rem; padding-bottom: 3rem; }
.nero-brand img { display: block; width: 100%; height: auto; margin-bottom: 12px; }
section[data-testid="stSidebar"] {
    border-right: 1px solid rgba(128, 128, 128, .2);
}
div[data-testid="stMetric"] {
    background: var(--secondary-background-color);
    color: var(--text-color);
    border: 1px solid rgba(128, 128, 128, .2);
    border-left: 3px solid var(--primary-color);
    border-radius: 12px;
    padding: 14px;
    box-shadow: 0 4px 14px rgba(0, 0, 0, .06);
}
.nero-title {
    color: var(--text-color);
    font-weight: 700;
    letter-spacing: -.025em;
}
.nero-note {
    background: var(--secondary-background-color);
    color: var(--text-color);
    border-left: 4px solid var(--primary-color);
    padding: 12px 16px;
    border-radius: 8px;
}
div[data-testid="stDataFrame"] {
    border: 1px solid rgba(128, 128, 128, .2);
    border-radius: 10px;
    overflow: hidden;
}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def read_parquet(
    relative_path: str, store_id: int | str | None = None
) -> pd.DataFrame:
    path = ROOT / relative_path
    if not path.exists():
        return pd.DataFrame()
    parquet_dataset = ds.dataset(str(path), format="parquet")
    filters = ds.field("store_id") == store_id if store_id is not None else None
    table = parquet_dataset.to_table(filter=filters)
    return table.to_pandas()


@st.cache_data
def read_json(relative_path: str) -> dict:
    path = ROOT / relative_path
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def download_csv(frame: pd.DataFrame, label: str, filename: str):
    st.download_button(
        label,
        data=frame.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
    )


def extract_probability(value):
    if isinstance(value, dict):
        for key in ("values", "2", "1"):
            if key in value:
                item = value[key]
                if isinstance(item, (list, np.ndarray)):
                    return float(item[-1])
                return float(item)
        return float(list(value.values())[-1])
    if isinstance(value, (list, np.ndarray, tuple)):
        values = list(value)
        return float(values[-1]) if values else np.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def get_google_api_key() -> str:
    try:
        secrets = st.secrets
    except StreamlitSecretNotFoundError:
        secrets = {}
    return resolve_api_key(secrets, os.environ)


stats = read_json("data/processing_stats.json")
dataset = read_json("data/dataset_report.json")
demand_metrics = read_json("models/demand_metrics.json")
stockout_metrics = read_json("models/stockout_metrics.json")
future_metrics = read_json("models/future_model_metrics.json")
eda_report = read_json("data/eda_report.json")
recommendation_report = read_json("data/recommendation_report.json")

agg = read_parquet("data/aggregated")
recommendations = read_parquet("data/inventory_recommendations")
demand_by_month = read_parquet("data/eda/demand_by_month")
demand_by_category = read_parquet("data/eda/demand_by_category")
store_options = (
    sorted(agg["store_id"].dropna().unique().tolist()) if not agg.empty else []
)

with st.sidebar:
    st.markdown(
        f'<div class="nero-brand"><img src="data:image/svg+xml;base64,{logo_svg}" '
        'alt="NERO Inventory and Demand Intelligence"></div>',
        unsafe_allow_html=True,
    )
    st.caption("Inventory Intelligence & Stock-Out Prediction")
    page = st.radio(
        "Navigation",
        [
            "Executive Overview",
            "Big Data Analytics",
            "Demand Analytics",
            "Stock-Out Risk",
            "Restocking",
            "Model Evaluation",
            "AI Assistant",
            "Dataset & Architecture",
        ],
    )
    st.divider()
    st.caption("FreshRetailNet-50K")
    st.caption("4.85 million real records")

if page == "Executive Overview":
    st.markdown('<h1 class="nero-title">Inventory Command Center</h1>', unsafe_allow_html=True)
    st.caption("Actual processed retail demand and stock availability")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Processed records", f"{stats.get('raw_rows', 0):,.0f}")
    c2.metric("Clean records", f"{stats.get('clean_rows', 0):,.0f}")
    c3.metric("Stores", f"{stats.get('stores', 0):,.0f}")
    c4.metric("Products", f"{stats.get('products', 0):,.0f}")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Cities", f"{stats.get('cities', 0):,.0f}")
    c6.metric("Stock-out rows", f"{stats.get('stockout_rows', 0):,.0f}")
    c7.metric("Stock-out rate", f"{100 * stats.get('stockout_rate', 0):.2f}%")
    c8.metric("Product/store pairs", f"{len(recommendations):,.0f}")

    if not agg.empty:
        left, right = st.columns([3, 2])
        with left:
            top = agg.nlargest(20, "total_sales")
            fig = px.bar(
                top, x="product_id", y="total_sales", color="stockout_rate",
                title="Top 20 Product/Store Pairs by Total Sales",
                color_continuous_scale="RdYlGn_r",
                labels={"product_id": "Product ID", "total_sales": "Total Sales"},
            )
            st.plotly_chart(fig, width="stretch")
        with right:
            fig = px.histogram(
                agg, x="stockout_rate", nbins=40,
                title="Stock-Out Rate Distribution",
                labels={"stockout_rate": "Stock-out Rate"},
            )
            fig.update_traces(marker_color="#cf5c36")
            st.plotly_chart(fig, width="stretch")

elif page == "Big Data Analytics":
    st.markdown('<h1 class="nero-title">Big Data Analytics</h1>', unsafe_allow_html=True)
    st.caption("Apache Spark and PySpark processing evidence")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Training records", f"{stats.get('train_rows', 0):,.0f}")
    c2.metric("Evaluation records", f"{stats.get('eval_rows', 0):,.0f}")
    c3.metric("Unioned raw records", f"{stats.get('raw_rows', 0):,.0f}")
    c4.metric("Dropped records", f"{stats.get('dropped_rows', 0):,.0f}")

    verification = stats.get("parquet_verification", {})
    parquet_df = pd.DataFrame([
        {"Dataset": "Cleaned", "Verified rows": verification.get("cleaned", 0)},
        {"Dataset": "Transformed", "Verified rows": verification.get("transformed", 0)},
        {"Dataset": "Final", "Verified rows": verification.get("final", 0)},
        {"Dataset": "Aggregated", "Verified rows": verification.get("aggregated", 0)},
    ])
    left, right = st.columns([3, 2])
    with left:
        fig = px.bar(
            parquet_df, x="Dataset", y="Verified rows",
            title="Verified Parquet Output Row Counts",
            text_auto=",",
        )
        st.plotly_chart(fig, width="stretch")
    with right:
        st.markdown("**Verified date range**")
        st.metric("From", stats.get("date_min", "-"))
        st.metric("Through", stats.get("date_max", "-"))
        st.markdown("**Spark operations**")
        st.markdown("- DataFrame union and deduplication\n- Null validation and cleaning\n- Spark SQL aggregations\n- Lag and rolling windows\n- Parquet partitioned outputs")

    st.subheader("Spark Processing Statistics")
    stats_table = pd.DataFrame({
        "Statistic": stats.keys(),
        "Value": [
            json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else str(value)
            for value in stats.values()
        ],
    })
    st.dataframe(stats_table, width="stretch", hide_index=True)

elif page == "Demand Analytics":
    st.markdown('<h1 class="nero-title">Demand Analytics</h1>', unsafe_allow_html=True)
    st.subheader("Historical Demand Analysis")
    if agg.empty:
        st.warning("Aggregated Parquet data is unavailable.")
    else:
        store_options = sorted(agg["store_id"].dropna().unique().tolist())
        store = st.selectbox("Store", store_options)

        store_df = agg[agg["store_id"] == store]
        store_df = store_df.nlargest(30, "avg_demand")

        fig = px.bar(
            store_df, x="product_id", y="avg_demand", error_y="demand_stddev",
            title=f"Highest Average Demand - Store {store}",
            labels={"product_id": "Product ID", "avg_demand": "Average Demand"},
        )
        st.plotly_chart(fig, width="stretch")

        if not demand_by_month.empty:
            month_fig = px.line(
                demand_by_month, x="month", y="avg_demand",
                color="year", markers=True,
                title="Average Demand by Month",
                labels={"month": "Month", "avg_demand": "Average Demand"},
            )
            st.plotly_chart(month_fig, width="stretch")
        if not demand_by_category.empty:
            category_fig = px.bar(
                demand_by_category.nlargest(20, "total_demand"),
                x="first_category_id", y="total_demand",
                title="Demand by Product Category",
                labels={"first_category_id": "Category ID", "total_demand": "Total Demand"},
            )
            st.plotly_chart(category_fig, width="stretch")

        table = store_df[["product_id", "avg_demand", "demand_stddev", "total_sales", "observations"]]
        st.dataframe(table, width="stretch")
        download_csv(table, "Download demand table", "nero_demand.csv")

    if (ROOT / "data/demand_predictions").exists() and store_options:
        st.subheader("Existing Baseline Prediction — Same-Day Target")
        st.warning(
            "This preserved random-split baseline predicts same-row sales; "
            "it is not a future forecast."
        )
        baseline_store = st.selectbox(
            "Baseline test store", store_options, key="baseline_demand_store"
        )
        baseline_rows = read_parquet(
            "data/demand_predictions", store_id=baseline_store
        ).head(2000)
        if not baseline_rows.empty:
            baseline_fig = px.scatter(
                baseline_rows, x="sale_amount", y="prediction",
                title=f"Same-Day Baseline: Actual vs Predicted — Store {baseline_store}",
                labels={
                    "sale_amount": "Actual same-day sales",
                    "prediction": "Predicted same-day sales",
                },
                opacity=0.55,
            )
            st.plotly_chart(baseline_fig, width="stretch")
            download_csv(
                baseline_rows,
                "Download same-day baseline predictions",
                "nero_baseline_demand_predictions.csv",
            )
    else:
        st.info("Same-day baseline prediction Parquet output is unavailable.")

    st.divider()
    st.subheader("Future-Oriented 7-Day Demand Forecast")
    if not future_metrics:
        st.info("Future-horizon model outputs are not available.")
    elif not (ROOT / "data/future_demand_predictions").exists():
        st.warning("Future demand prediction Parquet output is unavailable.")
    elif not store_options:
        st.warning("Aggregated Parquet data is unavailable for store filtering.")
    else:
        fm = future_metrics["demand"]
        served_metrics = fm.get("nonnegative_forecast_metrics", fm)
        c1, c2, c3 = st.columns(3)
        c1.metric("7-day test RMSE", f"{served_metrics['rmse']:.4f}")
        c2.metric("7-day test MAE", f"{served_metrics['mae']:.4f}")
        c3.metric("7-day test R²", f"{served_metrics['r2']:.4f}")
        st.caption(
            "Target: sum of sales on the seven days after each origin date. "
            "Forecast origins: 2024-06-19 through 2024-06-25."
        )
        forecast_store = st.selectbox(
            "Forecast store", store_options, key="future_demand_store"
        )
        forecast_store_rows = read_parquet(
            "data/future_demand_predictions", store_id=forecast_store
        ).copy()
        if "prediction_nonnegative" not in forecast_store_rows:
            forecast_store_rows["prediction_nonnegative"] = (
                forecast_store_rows["prediction"].clip(lower=0)
            )
        forecast_plot = (
            forecast_store_rows.groupby("origin_date", as_index=False)
            .agg(
                actual_7_day_demand=("future_demand_7d", "sum"),
                predicted_7_day_demand=("prediction_nonnegative", "sum"),
            )
            .sort_values("origin_date")
        )
        forecast_long = forecast_plot.melt(
            id_vars="origin_date",
            value_vars=["actual_7_day_demand", "predicted_7_day_demand"],
            var_name="Series",
            value_name="Seven-day demand",
        )
        fig = px.line(
            forecast_long, x="origin_date", y="Seven-day demand",
            color="Series", markers=True,
            title=f"Actual and Predicted 7-Day Demand — Store {forecast_store}",
        )
        st.plotly_chart(fig, width="stretch")
        if fm.get("negative_raw_predictions", 0):
            st.caption(
                f"The unconstrained linear model produced {fm['negative_raw_predictions']} "
                "negative values; the displayed and exported operational forecast clips these to zero."
            )
        st.caption("Evaluation is chronological, but this test contains only seven origin dates.")
        download_csv(
            forecast_store_rows,
            "Download future demand predictions",
            "nero_future_demand_predictions.csv",
        )

elif page == "Stock-Out Risk":
    st.markdown('<h1 class="nero-title">Stock-Out Risk</h1>', unsafe_allow_html=True)
    st.subheader("Historical Stock-Out Analysis")
    if agg.empty:
        st.warning("Aggregated Parquet data is unavailable.")
    else:
        threshold = st.slider("Minimum stock-out rate", 0.0, 1.0, 0.10, 0.01)
        risk = agg[agg["stockout_rate"] >= threshold].sort_values("stockout_rate", ascending=False)
        c1, c2, c3 = st.columns(3)
        c1.metric("Pairs at/above threshold", f"{len(risk):,.0f}")
        c2.metric(
            "Maximum observed rate",
            f"{100 * risk['stockout_rate'].max():.2f}%"
            if not risk.empty else "N/A",
        )
        c3.metric(
            "Average stock count",
            f"{risk['avg_stock_count'].mean():.2f}"
            if not risk.empty else "N/A",
        )
        if risk.empty:
            st.info("No product/store pairs meet the selected stock-out threshold.")

        if not risk.empty:
            fig = px.scatter(
                risk.head(1000), x="avg_stock_count", y="stockout_rate",
                size="avg_demand", color="store_id",
                title="Stock Availability vs. Observed Stock-Out Risk",
                labels={"avg_stock_count": "Average Stock Count", "stockout_rate": "Stock-out Rate"},
            )
            st.plotly_chart(fig, width="stretch")

        table = risk.nlargest(200, "stockout_rate")
        st.dataframe(table, width="stretch")
        download_csv(table, "Download stock-out risk table", "nero_stockout_risk.csv")
    if (ROOT / "data/stockout_predictions").exists() and store_options:
        st.subheader("Existing Baseline Prediction — Same-Day Target")
        st.warning(
            "This preserved random-split baseline predicts a same-row stock-out label. "
            "It is not a future stock-out prediction."
        )
        baseline_stock_store = st.selectbox(
            "Baseline stock-out store",
            store_options,
            key="baseline_stockout_store",
        )
        baseline_stock_rows = read_parquet(
            "data/stockout_predictions", store_id=baseline_stock_store
        ).head(3000).copy()
        baseline_stock_rows["probability_positive"] = baseline_stock_rows[
            "probability"
        ].apply(extract_probability)
        baseline_stock_fig = px.histogram(
            baseline_stock_rows,
            x="probability_positive",
            color="label",
            nbins=25,
            barmode="overlay",
            title="Same-Day Baseline Stock-Out Scores",
            labels={
                "probability_positive": "Model score",
                "label": "Same-day actual label",
            },
        )
        st.plotly_chart(baseline_stock_fig, width="stretch")
        download_csv(
            baseline_stock_rows.drop(columns=["probability"]),
            "Download same-day stock-out baseline",
            "nero_baseline_stockout_predictions.csv",
        )
    else:
        st.info("Same-day baseline stock-out Parquet output is unavailable.")
    st.divider()
    st.subheader("Future Stock-Out Prediction — Next Seven Days")
    if not future_metrics:
        st.info("Future-horizon model outputs are not available.")
    elif not (ROOT / "data/future_stockout_predictions").exists():
        st.warning("Future stock-out prediction Parquet output is unavailable.")
    elif not store_options:
        st.warning("Aggregated Parquet data is unavailable for store filtering.")
    else:
        fm = future_metrics["stockout"]
        c1, c2, c3 = st.columns(3)
        c1.metric("ROC-AUC", f"{fm['roc_auc']:.4f}")
        c2.metric("Recall", f"{100 * fm['recall']:.2f}%")
        c3.metric("Precision", f"{100 * fm['precision']:.2f}%")
        st.caption(
            f"Target: any stock-out from origin + 1 through origin + 7 days. "
            f"Operating threshold {fm['validation']['threshold']:.2f}, selected on validation by F2."
        )
        st.warning(
            f"Class imbalance: {100 * fm['positive_test_rate']:.2f}% of held-out future targets "
            "are positive. At the selected threshold the model predicts every test case as a "
            "stock-out (recall 100%, specificity 0%). Accuracy equals the always-positive "
            "baseline; inspect ROC-AUC and precision before interpreting this as useful alerting."
        )
        st.caption(
            "The model score is not calibrated as a real-world probability. "
            "Historical stock-out rates above are descriptive, not future probabilities."
        )
        prediction_store = st.selectbox(
            "Future prediction store", store_options, key="future_stockout_store"
        )
        future_store_rows = read_parquet(
            "data/future_stockout_predictions", store_id=prediction_store
        ).copy()
        future_store_rows["actual_label"] = future_store_rows["label"].map(
            {0: "No stock-out", 1: "Stock-out"}
        )
        score_fig = px.histogram(
            future_store_rows,
            x="probability_positive",
            color="actual_label",
            nbins=25,
            barmode="overlay",
            title=f"Future Stock-Out Model Scores — Store {prediction_store}",
            labels={"probability_positive": "Model score (not calibrated)", "actual_label": "Actual future outcome"},
        )
        st.plotly_chart(score_fig, width="stretch")
        st.dataframe(future_store_rows.head(100), width="stretch")
        download_csv(
            future_store_rows,
            "Download future stock-out predictions",
            "nero_future_stockout_predictions.csv",
        )

elif page == "Restocking":
    st.markdown('<h1 class="nero-title">Restocking Recommendations</h1>', unsafe_allow_html=True)
    if recommendations.empty:
        st.warning("Inventory recommendation Parquet data is unavailable.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Recommendations", f"{len(recommendations):,.0f}")
        c2.metric("High priority", f"{(recommendations.priority == 'High').sum():,.0f}")
        c3.metric("High priority share", f"{100 * (recommendations.priority == 'High').mean():.2f}%")

        lead_time = st.number_input("Lead time (days)", 1, 30, 7)
        safety_factor = st.slider("Safety stock factor", 0.5, 3.0, 1.5, 0.1)
        priority_filter = st.multiselect("Priority", ["High", "Medium", "Low"], ["High", "Medium", "Low"])
        store_filter = st.multiselect(
            "Store",
            sorted(recommendations["store_id"].unique().tolist()),
            default=[],
        )

        rec = recommendations.copy()
        if store_filter:
            rec = rec[rec["store_id"].isin(store_filter)]
        rec["recommended_reorder_recalculated"] = (
            rec["avg_demand"].fillna(0) * lead_time
            + rec["demand_stddev"].fillna(0) * safety_factor
            - rec["avg_stock_count"].fillna(0)
        ).clip(lower=0).round(2)
        rec = rec[rec["priority"].isin(priority_filter)]

        fig = px.histogram(
            rec, x="recommended_reorder_recalculated", color="priority",
            barmode="overlay", nbins=40,
            title="Recalculated Reorder Quantities",
        )
        st.plotly_chart(fig, width="stretch")

        table = rec.nlargest(500, "recommended_reorder_recalculated")
        st.dataframe(table, width="stretch")
        download_csv(table, "Download restocking recommendations", "nero_restocking.csv")

        st.caption("Lead time and safety factor are project assumptions, not values supplied by the dataset.")
        st.markdown('<div class="nero-note"><b>Why 97.82% is High:</b> 48,910 of 50,000 pairs have stock-out rate greater than 0.20. The formula is unchanged; the threshold is applied by the existing Spark recommendation output.</div>', unsafe_allow_html=True)

elif page == "Model Evaluation":
    st.markdown('<h1 class="nero-title">Model Evaluation</h1>', unsafe_allow_html=True)

    st.subheader("AI Results Explainer")
    st.caption("Get a plain-language explanation grounded in the metrics shown below.")
    if st.button("Explain the project results", key="explain_project_results"):
        st.session_state.pop("project_results_explanation", None)
        api_key = get_google_api_key()
        result_context = {
            "processing": stats,
            "same_period_demand_metrics": demand_metrics,
            "same_period_stockout_metrics": stockout_metrics,
            "future_metrics": future_metrics,
            "recommendations": recommendation_report,
            "recommendation_methodology": {
                "reorder_formula": (
                    "max(0, average daily demand * lead time days + "
                    "demand standard deviation * safety factor - average stock count)"
                ),
                "default_lead_time_days": 7,
                "default_safety_factor": 1.5,
                "priority_basis": "Historical stock-out-rate thresholds in the Spark output.",
            },
        }
        try:
            with st.spinner("Explaining the model results..."):
                st.session_state["project_results_explanation"] = generate_reply(
                    api_key,
                    [{
                        "role": "user",
                        "content": (
                            "Explain the project's demand and stock-out model results in "
                            "plain language. Compare the same-period baselines with the "
                            "future-oriented models, describe what the metrics mean, and "
                            "highlight the most important limitations and practical cautions."
                        ),
                    }],
                    result_context,
                )
        except GeminiAPIError as error:
            st.error(str(error))
    if st.session_state.get("project_results_explanation"):
        st.markdown(st.session_state["project_results_explanation"])

    st.subheader("Existing Same-Period Baselines")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Demand RMSE", f"{demand_metrics.get('rmse', 0):.4f}")
    c2.metric("Demand MAE", f"{demand_metrics.get('mae', 0):.4f}")
    c3.metric("Demand R²", f"{demand_metrics.get('r2', 0):.4f}")
    c4.metric("Stock-out AUC", f"{stockout_metrics.get('area_under_roc', 0):.4f}")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Stock-out Accuracy", f"{100 * stockout_metrics.get('accuracy', 0):.2f}%")
    c6.metric("Stock-out F1", f"{stockout_metrics.get('f1', 0):.4f}")
    c7.metric("Demand test rows", f"{demand_metrics.get('test_rows', 0):,.0f}")
    c8.metric("Stock-out test rows", f"{stockout_metrics.get('test_rows', 0):,.0f}")

    st.markdown(
        '<div class="nero-note"><b>Interpretation warning:</b> '
        'These are baseline random-split test results. The demand target is same-period '
        '<code>sale_amount</code>, not a future-period forecast. The stock-out model also '
        'uses same-period <code>sale_amount</code> and does not establish genuinely future '
        'stock-out prediction.</div>',
        unsafe_allow_html=True,
    )

    if future_metrics:
        st.divider()
        st.subheader("New Future-Oriented Models — 7-Day Horizon")
        future_demand = future_metrics["demand"]
        future_demand_served = future_demand.get(
            "nonnegative_forecast_metrics", future_demand
        )
        future_stockout = future_metrics["stockout"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Future demand RMSE", f"{future_demand_served['rmse']:.4f}")
        m2.metric("Future demand MAE", f"{future_demand_served['mae']:.4f}")
        m3.metric("Future demand R²", f"{future_demand_served['r2']:.4f}")
        m4.metric("Future stock-out ROC-AUC", f"{future_stockout['roc_auc']:.4f}")
        m5, m6, m7, m8 = st.columns(4)
        m5.metric("Future stock-out recall", f"{100 * future_stockout['recall']:.2f}%")
        m6.metric("Future stock-out precision", f"{100 * future_stockout['precision']:.2f}%")
        m7.metric("Future stock-out F1", f"{future_stockout['f1']:.4f}")
        m8.metric("Future stock-out accuracy", f"{100 * future_stockout['accuracy']:.2f}%")

        st.caption(
            "Chronological test origins: 2024-06-19 to 2024-06-25. "
            "Labels cover the next seven dates and end by 2024-07-02. "
            "Stock-out threshold was selected on an earlier validation period using F2."
        )
        comparison = pd.DataFrame([
            {
                "Model": "Demand",
                "Method": "Same-period random split",
                "Horizon": "Same date",
                "RMSE": demand_metrics.get("rmse"),
                "MAE": demand_metrics.get("mae"),
                "R²": demand_metrics.get("r2"),
                "ROC-AUC": None,
                "Precision": None,
                "Recall": None,
                "F1": None,
                "Test rows": demand_metrics.get("test_rows"),
            },
            {
                "Model": "Demand",
                "Method": "Chronological future",
                "Horizon": "Next 7 days summed",
                "RMSE": future_demand_served.get("rmse"),
                "MAE": future_demand_served.get("mae"),
                "R²": future_demand_served.get("r2"),
                "ROC-AUC": None,
                "Precision": None,
                "Recall": None,
                "F1": None,
                "Test rows": future_demand.get("test_rows"),
            },
            {
                "Model": "Stock-Out",
                "Method": "Same-period random split",
                "Horizon": "Same date label",
                "RMSE": None,
                "MAE": None,
                "R²": None,
                "ROC-AUC": stockout_metrics.get("area_under_roc"),
                "Precision": stockout_metrics.get("precision"),
                "Recall": stockout_metrics.get("recall"),
                "F1": stockout_metrics.get("f1"),
                "Test rows": stockout_metrics.get("test_rows"),
            },
            {
                "Model": "Stock-Out",
                "Method": "Chronological future",
                "Horizon": "Any event next 7 days",
                "RMSE": None,
                "MAE": None,
                "R²": None,
                "ROC-AUC": future_stockout.get("roc_auc"),
                "Precision": future_stockout.get("precision"),
                "Recall": future_stockout.get("recall"),
                "F1": future_stockout.get("f1"),
                "Test rows": future_stockout.get("test_rows"),
            },
        ])
        st.dataframe(comparison, width="stretch")
        st.warning(
            "Baseline and future metrics are not directly comparable: the target definitions, "
            "horizons, class prevalence, and split methodology differ."
        )
        st.markdown(
            f"Future stock-out test prevalence: **{100 * future_stockout['positive_test_rate']:.2f}%**. "
            f"Validation-selected threshold: **{future_stockout['validation']['threshold']:.2f}** "
            f"(F2={future_stockout['validation']['f2']:.4f}; validation recall "
            f"{100 * future_stockout['validation']['recall']:.2f}%)."
        )
        with st.expander("Future model features and split details"):
            st.markdown("**Demand features:** " + ", ".join(future_demand["features"]))
            st.markdown("**Stock-out features:** " + ", ".join(future_stockout["features"]))
            st.json(future_metrics["date_ranges"])
            st.caption(future_metrics["feature_availability"])
        future_cm = pd.DataFrame(
            [
                [future_stockout["true_negative"], future_stockout["false_positive"]],
                [future_stockout["false_negative"], future_stockout["true_positive"]],
            ],
            index=["Actual: No Stock-Out", "Actual: Stock-Out"],
            columns=["Predicted: No Stock-Out", "Predicted: Stock-Out"],
        )
        st.subheader("Future Stock-Out Confusion Matrix")
        st.dataframe(future_cm, width="stretch")

    cm = stockout_metrics.get("confusion_matrix", {})
    if cm:
        st.subheader("Stock-Out Confusion Matrix")
        matrix = pd.DataFrame(
            [
                [cm.get("true_negative", 0), cm.get("false_positive", 0)],
                [cm.get("false_negative", 0), cm.get("true_positive", 0)],
            ],
            index=["Actual: No Stock-Out", "Actual: Stock-Out"],
            columns=["Predicted: No Stock-Out", "Predicted: Stock-Out"],
        )
        st.dataframe(matrix, width="stretch")
        p1, p2 = st.columns(2)
        p1.metric("Precision", f"{stockout_metrics.get('precision', 0):.4f}")
        p2.metric("Recall", f"{stockout_metrics.get('recall', 0):.4f}")

    sample_store = None
    if store_options:
        sample_store = st.selectbox(
            "Prediction sample store", store_options, key="evaluation_prediction_store"
        )

    left, right = st.columns(2)
    with left:
        st.subheader("Demand Forecast Test Predictions")
        if sample_store is not None:
            sample = read_parquet(
                "data/demand_predictions", store_id=sample_store
            ).head(3000).copy()
        else:
            sample = pd.DataFrame()
        if not sample.empty:
            fig = px.scatter(
                sample, x="sale_amount", y="prediction",
                title="Actual vs. Predicted Demand",
                labels={"sale_amount": "Actual Demand", "prediction": "Predicted Demand"},
                opacity=.55,
            )
            fig.add_scatter(
                x=[sample["sale_amount"].min(), sample["sale_amount"].max()],
                y=[sample["sale_amount"].min(), sample["sale_amount"].max()],
                mode="lines", name="Perfect Prediction",
                line={"dash": "dash", "color": "#697386"},
            )
            st.plotly_chart(fig, width="stretch")
            download_csv(sample, "Download demand prediction sample", "nero_demand_predictions.csv")
        else:
            st.info("Demand prediction Parquet output is unavailable.")
    with right:
        st.subheader("Stock-Out Classification Test Predictions")
        if sample_store is not None:
            sample = read_parquet(
                "data/stockout_predictions", store_id=sample_store
            ).head(3000).copy()
        else:
            sample = pd.DataFrame()
        if not sample.empty:
            sample["probability_positive"] = sample["probability"].apply(extract_probability)
            fig = px.histogram(
                sample, x="probability_positive", color="label", barmode="overlay",
                nbins=30, title="Predicted Stock-Out Probability",
                labels={"probability_positive": "Predicted Probability", "label": "Actual Label"},
            )
            st.plotly_chart(fig, width="stretch")
            download_csv(sample.drop(columns=["probability"]), "Download stock-out prediction sample", "nero_stockout_predictions.csv")
        else:
            st.info("Stock-out prediction Parquet output is unavailable.")

    st.subheader("Saved MLlib Model Artifacts")
    model_status = pd.DataFrame([
        {"Model": "Demand Linear Regression", "Artifact": str(ROOT / "models/demand_model"), "Available": (ROOT / "models/demand_model").exists()},
        {"Model": "Stock-Out Logistic Regression", "Artifact": str(ROOT / "models/stockout_model"), "Available": (ROOT / "models/stockout_model").exists()},
        {"Model": "Future Demand Linear Regression", "Artifact": str(ROOT / "models/future_demand_model"), "Available": (ROOT / "models/future_demand_model").exists()},
        {"Model": "Future Stock-Out Logistic Regression", "Artifact": str(ROOT / "models/future_stockout_model"), "Available": (ROOT / "models/future_stockout_model").exists()},
    ])
    st.dataframe(model_status, width="stretch")

elif page == "AI Assistant":
    st.markdown('<h1 class="nero-title">AI Assistant</h1>', unsafe_allow_html=True)
    st.caption(
        "Ask about project results, inventory recommendations, or general questions. "
        "Project-specific answers use the dashboard's verified summary metrics."
    )
    st.caption("Your prompt and these summary metrics are sent to Google's Gemini API.")
    st.info(
        "AI suggestions are decision support, not guarantees. Verify important actions "
        "against current inventory and business constraints."
    )

    project_context = {
        "project": "NERO inventory intelligence and stock-out prediction",
        "dataset": dataset,
        "processing": stats,
        "eda_summary": eda_report,
        "same_period_demand_metrics": demand_metrics,
        "same_period_stockout_metrics": stockout_metrics,
        "future_metrics": future_metrics,
        "inventory_recommendations": recommendation_report,
        "recommendation_methodology": {
            "reorder_formula": (
                "max(0, average daily demand * lead time days + "
                "demand standard deviation * safety factor - average stock count)"
            ),
            "default_lead_time_days": 7,
            "default_safety_factor": 1.5,
            "priority_basis": "Historical stock-out-rate thresholds in the Spark output.",
        },
    }
    chat_messages = st.session_state.setdefault("ai_chat_messages", [])
    for message in chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input("Ask about the results or recommendations...")
    if prompt:
        chat_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        api_key = get_google_api_key()
        try:
            with st.spinner("Thinking..."):
                answer = generate_reply(api_key, chat_messages, project_context)
            chat_messages.append({"role": "assistant", "content": answer})
            with st.chat_message("assistant"):
                st.markdown(answer)
        except GeminiAPIError as error:
            st.error(str(error))

else:
    st.markdown('<h1 class="nero-title">Dataset & Architecture</h1>', unsafe_allow_html=True)
    st.subheader("Dataset Source")
    st.write("FreshRetailNet-50K")
    st.write("https://huggingface.co/datasets/ghfjkhukki/FreshRetailNet-50K")

    if dataset:
        st.dataframe(
            pd.DataFrame([
                {"File": name, "Rows": details["rows"], "Size bytes": details["size_bytes"]}
                for name, details in dataset.get("files", {}).items()
            ]),
            width="stretch",
        )
        dataset_summary = {
            "source": dataset.get("source"),
            "total_rows": dataset.get("total_rows"),
            "files": {
                name: {
                    key: value
                    for key, value in details.items()
                    if key != "path"
                }
                for name, details in dataset.get("files", {}).items()
            },
        }
        st.json(dataset_summary)

    st.subheader("Pipeline Architecture")
    st.markdown("""
```text
Raw Hugging Face Parquet
 -> PySpark ingestion and union
 -> Cleaning and deduplication
 -> Spark SQL / DataFrame transformations
 -> Lag and rolling feature engineering
 -> Parquet storage
 -> Spark MLlib training
 -> Prediction and inventory outputs
 -> Streamlit dashboard
```
""")
    st.subheader("Limitations")
    st.markdown("""
- Spark runs in local mode and depends on the student's laptop memory and CPU.
- The stock-out label is derived as `stock_hour6_22_cnt == 0`; operational use should confirm this semantics with the dataset owner.
- The MLlib baseline models are reproducible academic baselines, not guaranteed production forecasters.
- Dashboard visualizations use aggregated outputs or test-prediction samples while keeping the complete processed datasets available in Parquet.
""")
