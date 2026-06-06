"""Data analysis page."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
project_root_str = str(PROJECT_ROOT)
if project_root_str not in sys.path:
    sys.path.insert(0, project_root_str)

from config import LOGS_DIR
from src.logger import LoggerFactory
from src.visualization import Visualizer
from streamlit_app.utils import apply_theme, dataset_uploader, show_export_figure_button

st.set_page_config(page_title="Data Analysis", page_icon="📊", layout="wide")

apply_theme()
st.title("📊 Dataset Exploration & Correlation Analysis")

df = dataset_uploader()
logger = LoggerFactory.get_logger("streamlit.data_analysis", LOGS_DIR)
vis = Visualizer(logger)

st.subheader("Basic Profiling")
st.write(df.describe(include="all").transpose().head(30))

if "retail_price" in df.columns and "discounted_price" in df.columns:
    from src.data_preprocessing import DataPreprocessor
    from src.feature_engineering import FeatureEngineer

    pre = DataPreprocessor(logger)
    fe = FeatureEngineer(logger)
    clean = pre.preprocess(df)
    feat = fe.engineer(clean)

    c1, c2 = st.columns(2)
    fig_price = vis.price_trend(feat)
    fig_discount = vis.discount_trend(feat)

    with c1:
        st.plotly_chart(fig_price, use_container_width=True)
        show_export_figure_button(fig_price, "price_trend.html", "Export Price Trend")
    with c2:
        st.plotly_chart(fig_discount, use_container_width=True)
        show_export_figure_button(fig_discount, "discount_trend.html", "Export Discount Trend")

    fig_corr = vis.correlation_heatmap(feat)
    st.plotly_chart(fig_corr, use_container_width=True)
    show_export_figure_button(fig_corr, "correlation_heatmap.html", "Export Correlation Heatmap")
else:
    st.warning("Uploaded data must contain retail_price and discounted_price columns.")
