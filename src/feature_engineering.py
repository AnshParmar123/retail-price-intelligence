"""Feature engineering module."""

from __future__ import annotations

from typing import List

import holidays
import numpy as np
import pandas as pd


class FeatureEngineer:
    """Build temporal and statistical features for price forecasting."""

    SALE_MONTH_EVENTS = {
        "republic_day_sale": [1],
        "independence_day_sale": [8],
        "diwali_sale": [10, 11],
        "year_end_sale": [12],
        "new_year_sale": [1],
    }

    def __init__(self, logger) -> None:
        self.logger = logger
        self.india_holidays = holidays.India(years=range(2015, 2031))

    def _add_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df["day"] = df["event_date"].dt.day
        df["week"] = df["event_date"].dt.isocalendar().week.astype(int)
        df["month"] = df["event_date"].dt.month
        df["quarter"] = df["event_date"].dt.quarter
        df["day_of_week"] = df["event_date"].dt.dayofweek
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
        return df

    def _add_holiday_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df["is_indian_holiday"] = df["event_date"].dt.date.astype("object").isin(self.india_holidays).astype(int)
        for event, months in self.SALE_MONTH_EVENTS.items():
            df[event] = df["month"].isin(months).astype(int)
        return df

    @staticmethod
    def _add_group_features(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
        df = df.sort_values([group_col, "event_date"]).copy()
        grp = df.groupby(group_col)["discounted_price"]

        df[f"hist_avg_price_by_{group_col}"] = grp.transform(lambda s: s.expanding().mean().shift(1))

        for window in (7, 30):
            df[f"rolling_mean_{window}d_by_{group_col}"] = grp.transform(
                lambda s: s.shift(1).rolling(window=window, min_periods=1).mean()
            )
            df[f"rolling_std_{window}d_by_{group_col}"] = grp.transform(
                lambda s: s.shift(1).rolling(window=window, min_periods=2).std()
            )

        for lag in (1, 7, 30):
            df[f"lag_{lag}d_by_{group_col}"] = grp.shift(lag)

        df[f"price_velocity_by_{group_col}"] = grp.transform(lambda s: s.diff())
        df[f"price_pct_change_by_{group_col}"] = grp.transform(lambda s: s.pct_change())
        return df

    def engineer(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate all model-ready features."""
        self.logger.info("Starting feature engineering")
        data = df.copy()
        data["event_date"] = pd.to_datetime(data["event_date"], errors="coerce")

        data = self._add_temporal_features(data)
        data = self._add_holiday_features(data)

        group_cols: List[str] = []
        if "product_name" in data.columns:
            group_cols.append("product_name")
        if "main_category" in data.columns:
            group_cols.append("main_category")

        for col in group_cols:
            data = self._add_group_features(data, col)

        # Business-driven synthetic features
        data["price_gap"] = data["retail_price"] - data["discounted_price"]
        data["discount_intensity"] = data["discount_percentage"] / 100.0

        numeric_cols = data.select_dtypes(include=["number"]).columns
        data[numeric_cols] = data[numeric_cols].replace([np.inf, -np.inf], np.nan)
        data[numeric_cols] = data[numeric_cols].fillna(data[numeric_cols].median())

        self.logger.info("Feature engineering complete. Shape: %s", data.shape)
        return data
