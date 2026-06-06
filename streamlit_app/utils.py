"""Shared Streamlit helpers for the retail forecasting app."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Tuple

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
project_root_str = str(PROJECT_ROOT)
if project_root_str not in sys.path:
    sys.path.insert(0, project_root_str)

from config import DEFAULT_DATA_PATH, REPORTS_DIR
from src.pipeline import RetailPricePipeline


@st.cache_resource
def get_pipeline() -> RetailPricePipeline:
    return RetailPricePipeline()


@st.cache_data
def load_default_dataset() -> pd.DataFrame:
    return pd.read_csv(DEFAULT_DATA_PATH)


def apply_theme() -> None:
    if "dark_mode" not in st.session_state:
        st.session_state.dark_mode = True

    st.sidebar.toggle("Dark mode", key="dark_mode")
    if st.session_state.dark_mode:
        st.markdown(
            """
            <style>
            .stApp { background-color: #0f172a; color: #e2e8f0; }
            .stMarkdown, .stText, p, h1, h2, h3, h4 { color: #e2e8f0 !important; }
            </style>
            """,
            unsafe_allow_html=True,
        )


def dataset_uploader() -> pd.DataFrame:
    uploaded = st.sidebar.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        return pd.read_csv(uploaded)
    return load_default_dataset()


def run_training(dataframe: pd.DataFrame) -> Tuple[dict, dict, pd.DataFrame, pd.DataFrame]:
    pipeline = get_pipeline()
    tmp_path = REPORTS_DIR / "_streamlit_temp_input.csv"
    dataframe.to_csv(tmp_path, index=False)
    result = pipeline.run_training_pipeline(str(tmp_path))

    metrics = result["metrics"]
    insights = result["insights"]
    forecast_df = pd.read_csv(REPORTS_DIR / "forecast_results.csv")
    anomaly_df = pd.read_csv(REPORTS_DIR / "anomaly_results.csv")
    return metrics, insights, forecast_df, anomaly_df


def download_json_button(data: dict, name: str, label: str) -> None:
    st.download_button(
        label=label,
        data=json.dumps(data, indent=2),
        file_name=name,
        mime="application/json",
    )


def show_export_figure_button(fig, filename: str, label: str) -> None:
    html_data = fig.to_html(full_html=True, include_plotlyjs="cdn")
    st.download_button(
        label=label,
        data=html_data,
        file_name=filename,
        mime="text/html",
    )
