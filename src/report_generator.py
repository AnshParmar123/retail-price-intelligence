"""Markdown report generation utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import pandas as pd


class ReportGenerator:
    """Export model, forecast, anomaly and insight reports to markdown."""

    def __init__(self, logger) -> None:
        self.logger = logger

    def create_markdown_report(
        self,
        output_path: Path,
        preprocessing_report: Dict,
        metrics: Dict,
        insights: Dict,
        forecast_df: pd.DataFrame,
        anomaly_df: pd.DataFrame,
    ) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)

        top_anomalies = anomaly_df.sort_values("anomaly_score").head(10)[
            ["product_name", "main_category", "discounted_price", "discount_percentage", "anomaly_score"]
        ]

        lines = [
            "# Retail Price Forecasting and Discount Pattern Analysis Report",
            "",
            "## 1) Preprocessing Summary",
            "```json",
            json.dumps(preprocessing_report, indent=2),
            "```",
            "",
            "## 2) Model Performance",
            "```json",
            json.dumps(metrics, indent=2),
            "```",
            "",
            "## 3) Business Insights",
            "```json",
            json.dumps(insights, indent=2),
            "```",
            "",
            "## 4) Forecast Snapshot (Top 15)",
            "",
            forecast_df.head(15).to_markdown(index=False),
            "",
            "## 5) Top Anomalies",
            "",
            top_anomalies.to_markdown(index=False),
        ]

        output_path.write_text("\n".join(lines), encoding="utf-8")
        self.logger.info("Markdown report generated at %s", output_path)
        return output_path
