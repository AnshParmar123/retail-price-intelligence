"""Data preprocessing module for Flipkart e-commerce dataset."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


@dataclass
class DataPreprocessingArtifacts:
    """Store preprocessing artifacts."""

    encoders: Dict[str, LabelEncoder] = field(default_factory=dict)
    report: Dict[str, float] = field(default_factory=dict)


class DataPreprocessor:
    """Handles data loading, cleaning and initial feature preparation."""

    def __init__(self, logger) -> None:
        self.logger = logger
        self.artifacts = DataPreprocessingArtifacts()

    @staticmethod
    def _extract_numeric(value: object) -> float:
        """Extract numeric value from mixed string such as ₹1,234 or 45%."""
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return np.nan
        text = str(value).strip()
        if text.lower() in {"nan", "none", "", "no rating available"}:
            return np.nan
        text = re.sub(r"[^0-9.\-]", "", text)
        if text in {"", ".", "-"}:
            return np.nan
        try:
            return float(text)
        except ValueError:
            return np.nan

    @staticmethod
    def _extract_primary_category(category_tree: object) -> str:
        if category_tree is None or (isinstance(category_tree, float) and np.isnan(category_tree)):
            return "Unknown"
        text = str(category_tree)
        text = text.replace("[", "").replace("]", "").replace('"', "")
        parts = [p.strip() for p in text.split(">>") if p.strip()]
        return parts[0] if parts else "Unknown"

    def load_data(self, file_path: str) -> pd.DataFrame:
        """Load CSV dataset with robust fallback parser."""
        self.logger.info("Loading dataset from %s", file_path)
        try:
            df = pd.read_csv(file_path)
        except Exception:
            df = pd.read_csv(file_path, sep="|", engine="python")
            df.columns = [c.strip() for c in df.columns]
        df.columns = [str(col).strip() for col in df.columns]
        self.logger.info("Dataset loaded successfully with shape %s", df.shape)
        return df

    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run complete preprocessing pipeline."""
        self.logger.info("Starting preprocessing pipeline")
        raw_shape = df.shape

        df = df.copy()
        df.drop_duplicates(inplace=True)

        for price_col in ["retail_price", "discounted_price"]:
            if price_col in df.columns:
                df[price_col] = df[price_col].apply(self._extract_numeric)

        if "discount_percentage" in df.columns:
            df["discount_percentage"] = df["discount_percentage"].apply(self._extract_numeric)
        else:
            df["discount_percentage"] = np.where(
                (df["retail_price"] > 0) & (df["discounted_price"].notna()),
                100 * (df["retail_price"] - df["discounted_price"]) / df["retail_price"],
                np.nan,
            )

        for col in ["retail_price", "discounted_price", "discount_percentage"]:
            df[col] = df[col].replace([np.inf, -np.inf], np.nan)

        # Missing value handling
        df["brand"] = df["brand"].fillna("Unknown") if "brand" in df.columns else "Unknown"
        df["retail_price"] = df["retail_price"].fillna(df["retail_price"].median())
        df["discounted_price"] = df["discounted_price"].fillna(df["discounted_price"].median())
        df["discount_percentage"] = df["discount_percentage"].fillna(df["discount_percentage"].median())

        # Timestamp/date parsing
        if "crawl_timestamp" in df.columns:
            df["event_date"] = pd.to_datetime(df["crawl_timestamp"], errors="coerce", utc=True).dt.tz_localize(None)
        else:
            df["event_date"] = pd.NaT

        if df["event_date"].isna().all():
            self.logger.warning("No valid date detected. Creating synthetic date sequence.")
            start_date = pd.Timestamp("2024-01-01")
            df = df.sort_values("uniq_id" if "uniq_id" in df.columns else df.columns[0]).reset_index(drop=True)
            df["event_date"] = start_date + pd.to_timedelta(df.index % 365, unit="D")
        else:
            df["event_date"] = df["event_date"].fillna(df["event_date"].median())

        # Category extraction + encoding
        df["main_category"] = df["product_category_tree"].apply(self._extract_primary_category)

        for col in ["main_category", "brand"]:
            encoder = LabelEncoder()
            df[f"{col}_encoded"] = encoder.fit_transform(df[col].astype(str))
            self.artifacts.encoders[col] = encoder

        # Clean outliers using IQR clipping
        for col in ["retail_price", "discounted_price", "discount_percentage"]:
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            df[col] = df[col].clip(lower=lower, upper=upper)

        if "product_rating" in df.columns:
            df["product_rating_num"] = df["product_rating"].apply(self._extract_numeric)
        if "overall_rating" in df.columns:
            df["overall_rating_num"] = df["overall_rating"].apply(self._extract_numeric)

        self.artifacts.report = {
            "raw_rows": float(raw_shape[0]),
            "clean_rows": float(df.shape[0]),
            "dropped_rows": float(raw_shape[0] - df.shape[0]),
            "missing_after_clean": float(df.isna().sum().sum()),
            "median_retail_price": float(df["retail_price"].median()),
            "median_discounted_price": float(df["discounted_price"].median()),
        }
        self.logger.info("Preprocessing complete. Clean shape: %s", df.shape)
        return df
