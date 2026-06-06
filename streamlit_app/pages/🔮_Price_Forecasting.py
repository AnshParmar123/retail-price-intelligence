"""Price forecasting page."""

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

st.set_page_config(page_title="Price Forecasting", page_icon="🔮", layout="wide")

apply_theme()
st.title("🔮 Price Forecasting")

horizon = st.sidebar.selectbox("Forecast horizon", options=[7, 30, 90], index=1)
run_btn = st.sidebar.button("Run Forecast Pipeline")

df = dataset_uploader()
logger = LoggerFactory.get_logger("streamlit.forecasting", LOGS_DIR)
vis = Visualizer(logger)

if run_btn:
    from src.pipeline import RetailPricePipeline

    with st.spinner("Training models and generating forecasts..."):
        pipe = RetailPricePipeline()
        temp_file = "/tmp/streamlit_forecast_input.csv"
        df.to_csv(temp_file, index=False)
        pipe.run_training_pipeline(temp_file)

    import pandas as pd

    forecast_df = pd.read_csv(REPORTS_DIR / "forecast_results.csv")
    selected = forecast_df[forecast_df["horizon_days"] == horizon].copy()

    st.success("Forecast generated successfully")
    st.dataframe(selected.head(50), use_container_width=True)

    fig = vis.forecast_chart(selected)
    st.plotly_chart(fig, use_container_width=True)
    show_export_figure_button(fig, f"forecast_{horizon}d.html", "Export Forecast Chart")

    st.download_button(
        "Download Forecast CSV",
        data=selected.to_csv(index=False),
        file_name=f"forecast_{horizon}d.csv",
        mime="text/csv",
    )
else:
    st.info("Set horizon and click 'Run Forecast Pipeline'.")
