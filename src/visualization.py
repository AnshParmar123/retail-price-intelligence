"""Visualization utilities using Plotly and Seaborn."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


class Visualizer:
    """Build interactive analytics charts."""

    def __init__(self, logger) -> None:
        self.logger = logger

    def price_trend(self, df: pd.DataFrame):
        daily = df.groupby("event_date", as_index=False)["discounted_price"].mean()
        return px.line(daily, x="event_date", y="discounted_price", title="Average Discounted Price Trend")

    def discount_trend(self, df: pd.DataFrame):
        daily = df.groupby("event_date", as_index=False)["discount_percentage"].mean()
        return px.line(daily, x="event_date", y="discount_percentage", title="Average Discount Trend (%)")

    def correlation_heatmap(self, df: pd.DataFrame):
        corr = df.select_dtypes(include=["number"]).corr().round(2)
        fig = px.imshow(corr, text_auto=True, title="Feature Correlation Heatmap", aspect="auto")
        return fig

    def forecast_chart(self, forecast_df: pd.DataFrame):
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=forecast_df["event_date"], y=forecast_df["forecast"], mode="lines", name="Forecast"))
        fig.add_trace(
            go.Scatter(
                x=forecast_df["event_date"],
                y=forecast_df["upper_ci"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                name="Upper CI",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=forecast_df["event_date"],
                y=forecast_df["lower_ci"],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(0,100,80,0.2)",
                name="95% Confidence Band",
            )
        )
        fig.update_layout(title="Forecast with Confidence Interval", xaxis_title="Date", yaxis_title="Price")
        return fig

    def category_wise_analysis(self, df: pd.DataFrame):
        temp = (
            df.groupby("main_category", as_index=False)
            .agg(avg_price=("discounted_price", "mean"), avg_discount=("discount_percentage", "mean"))
            .sort_values("avg_price", ascending=False)
            .head(20)
        )
        return px.bar(temp, x="main_category", y="avg_price", color="avg_discount", title="Category Wise Price and Discount")

    def seasonal_analysis(self, df: pd.DataFrame):
        seasonal = df.groupby("month", as_index=False)["discount_percentage"].mean()
        return px.bar(seasonal, x="month", y="discount_percentage", title="Seasonal Discount Analysis")

    def feature_importance_plot(self, importance_df: pd.DataFrame):
        top = importance_df.head(20)
        return px.bar(top, x="importance", y="feature", orientation="h", title="Top Feature Importances")
