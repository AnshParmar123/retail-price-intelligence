"""Model performance page."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
project_root_str = str(PROJECT_ROOT)
if project_root_str not in sys.path:
    sys.path.insert(0, project_root_str)

from config import LOGS_DIR, REPORTS_DIR
from src.logger import LoggerFactory
from src.visualization import Visualizer
from streamlit_app.utils import apply_theme, dataset_uploader, download_json_button, show_export_figure_button

st.set_page_config(page_title="Model Performance", page_icon="📈", layout="wide")

apply_theme()
st.title("📈 Model Performance & Feature Insights")

run_btn = st.sidebar.button("Run Model Benchmark")
df = dataset_uploader()
logger = LoggerFactory.get_logger("streamlit.performance", LOGS_DIR)
vis = Visualizer(logger)

if run_btn:
    from src.pipeline import RetailPricePipeline

    with st.spinner("Training and evaluating Random Forest vs XGBoost..."):
        pipe = RetailPricePipeline()
        temp_file = "/tmp/streamlit_perf_input.csv"
        df.to_csv(temp_file, index=False)
        output = pipe.run_training_pipeline(temp_file)

    metrics = output["metrics"]
    st.subheader("Performance Metrics")
    st.json(metrics)
    download_json_button(metrics, "model_metrics.json", "Download Metrics JSON")

    fi_path = REPORTS_DIR / "feature_importance.csv"
    if fi_path.exists():
        fi_df = pd.read_csv(fi_path)
        fig_fi = vis.feature_importance_plot(fi_df)
        st.plotly_chart(fig_fi, use_container_width=True)
        show_export_figure_button(fig_fi, "feature_importance.html", "Export Feature Importance Plot")

        st.download_button(
            "Download Feature Importance CSV",
            data=fi_df.to_csv(index=False),
            file_name="feature_importance.csv",
            mime="text/csv",
        )

    report_path = REPORTS_DIR / "analysis_report.md"
    if report_path.exists():
        st.subheader("Generated Markdown Report")
        report_text = report_path.read_text(encoding="utf-8")
        st.code(report_text[:3500], language="markdown")
        st.download_button("Download Full Report", report_text, "analysis_report.md", "text/markdown")
else:
    st.info("Click 'Run Model Benchmark' to evaluate models and view feature importances.")
