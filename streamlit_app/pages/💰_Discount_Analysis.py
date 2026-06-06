"""Discount anomaly and pattern analysis page."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
project_root_str = str(PROJECT_ROOT)
if project_root_str not in sys.path:
    sys.path.insert(0, project_root_str)

from config import LOGS_DIR, REPORTS_DIR
from src.logger import LoggerFactory
from src.visualization import Visualizer
from streamlit_app.utils import apply_theme, dataset_uploader, show_export_figure_button

st.set_page_config(page_title="Discount Analysis", page_icon="💰", layout="wide")

apply_theme()
st.title("💰 Discount Pattern Analysis & Anomaly Detection")

run_btn = st.sidebar.button("Run Discount Analysis")
df = dataset_uploader()
logger = LoggerFactory.get_logger("streamlit.discount", LOGS_DIR)
vis = Visualizer(logger)

if run_btn:
    from src.pipeline import RetailPricePipeline
    import pandas as pd

    with st.spinner("Running anomaly detection and insight extraction..."):
        pipe = RetailPricePipeline()
        temp_file = "/tmp/streamlit_discount_input.csv"
        df.to_csv(temp_file, index=False)
        output = pipe.run_training_pipeline(temp_file)

    anomaly_df = pd.read_csv(REPORTS_DIR / "anomaly_results.csv")
    insights = output["insights"]

    st.subheader("Anomaly Summary")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Records", len(anomaly_df))
    c2.metric("Detected Anomalies", int(anomaly_df["anomaly_flag"].sum()))
    c3.metric("Fake Discounts", int(anomaly_df["fake_discount_flag"].sum()))

    top_anom = anomaly_df.sort_values("anomaly_score").head(50)
    st.dataframe(top_anom[["product_name", "main_category", "discount_percentage", "anomaly_score", "anomaly_flag"]], use_container_width=True)

    fig_cat = vis.category_wise_analysis(anomaly_df)
    st.plotly_chart(fig_cat, use_container_width=True)
    show_export_figure_button(fig_cat, "category_analysis.html", "Export Category Analysis")

    fig_season = vis.seasonal_analysis(anomaly_df)
    st.plotly_chart(fig_season, use_container_width=True)
    show_export_figure_button(fig_season, "seasonal_analysis.html", "Export Seasonal Analysis")

    st.subheader("Business Insights")
    st.json(insights)

    st.download_button(
        "Download Anomaly Results CSV",
        data=anomaly_df.to_csv(index=False),
        file_name="anomaly_results.csv",
        mime="text/csv",
    )
else:
    st.info("Click 'Run Discount Analysis' to detect fake discounts and abnormal price patterns.")
