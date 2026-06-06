"""Anomaly detection module for suspicious discounts and price spikes."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


class DiscountAnomalyDetector:
    """Isolation Forest based anomaly detection."""

    def __init__(self, logger, params: dict) -> None:
        self.logger = logger
        self.model = IsolationForest(**params)

    def detect(self, df: pd.DataFrame) -> pd.DataFrame:
        """Detect anomalies and return score + flags."""
        self.logger.info("Running anomaly detection")
        data = df.copy()
        feature_cols = [
            col
            for col in [
                "retail_price",
                "discounted_price",
                "discount_percentage",
                "price_gap",
                "discount_intensity",
            ]
            if col in data.columns
        ]
        feature_df = data[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(data[feature_cols].median())

        self.model.fit(feature_df)
        preds = self.model.predict(feature_df)
        scores = self.model.decision_function(feature_df)

        data["anomaly_flag"] = (preds == -1).astype(int)
        data["anomaly_score"] = scores

        # Tag business anomaly types
        data["fake_discount_flag"] = (
            (data["discount_percentage"] > 80)
            & (data["price_gap"] < data["retail_price"] * 0.2)
        ).astype(int)
        data["price_spike_flag"] = (
            data["discounted_price"] > (data["discounted_price"].median() + 3 * data["discounted_price"].std())
        ).astype(int)

        self.logger.info(
            "Anomaly detection done. Total anomalies: %s",
            int(data["anomaly_flag"].sum()),
        )
        return data
