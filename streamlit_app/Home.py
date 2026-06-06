"""Home page for streamlit app."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
project_root_str = str(PROJECT_ROOT)
if project_root_str not in sys.path:
    sys.path.insert(0, project_root_str)

from streamlit_app.utils import apply_theme, dataset_uploader

st.set_page_config(page_title="Retail Price Forecasting", page_icon="🛍️", layout="wide")

apply_theme()
st.title("🛍️ Retail Price Forecasting and Discount Pattern Analysis")
st.caption("Production-grade AI/ML dashboard for Flipkart e-commerce price intelligence")

df = dataset_uploader()

st.subheader("Dataset Overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", f"{len(df):,}")
c2.metric("Columns", len(df.columns))
c3.metric("Missing Values", int(df.isna().sum().sum()))
c4.metric("Unique Brands", int(df['brand'].nunique()) if 'brand' in df.columns else 0)

st.markdown("### Quick Peek")
st.dataframe(df.head(20), use_container_width=True)

st.info(
    "Use the sidebar/pages to explore data analysis, forecasting, discount anomalies, and model performance insights."
)
