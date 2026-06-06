"""ML model training module."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor


class ModelTrainer:
    """Train, evaluate, select and persist ML models."""

    def __init__(self, logger, rf_params: Dict, xgb_params: Dict) -> None:
        self.logger = logger
        self.rf_params = rf_params
        self.xgb_params = xgb_params
        self.models = {
            "RandomForest": RandomForestRegressor(**rf_params),
            "XGBoost": XGBRegressor(**xgb_params),
        }
        self.best_model_name = ""
        self.best_model = None
        self.metrics: Dict[str, Dict[str, float]] = {}

    @staticmethod
    def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        mse = mean_squared_error(y_true, y_pred)
        return {
            "MAE": float(mean_absolute_error(y_true, y_pred)),
            "MSE": float(mse),
            "RMSE": float(np.sqrt(mse)),
            "R2": float(r2_score(y_true, y_pred)),
        }

    def _split_data(self, df: pd.DataFrame, target_col: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, List[str]]:
        data = df.sort_values("event_date").reset_index(drop=True)
        numeric_cols = data.select_dtypes(include=["number"]).columns.tolist()
        feature_cols = [c for c in numeric_cols if c != target_col]

        cutoff = int(len(data) * 0.8)
        X_train = data.loc[: cutoff - 1, feature_cols]
        y_train = data.loc[: cutoff - 1, target_col]
        X_test = data.loc[cutoff:, feature_cols]
        y_test = data.loc[cutoff:, target_col]
        return X_train, X_test, y_train, y_test, feature_cols

    def train(self, df: pd.DataFrame, target_col: str = "discounted_price") -> Dict[str, Dict[str, float]]:
        """Train RF and XGBoost and auto-select best by RMSE."""
        self.logger.info("Training models with target=%s", target_col)
        X_train, X_test, y_train, y_test, feature_cols = self._split_data(df, target_col)

        best_rmse = float("inf")
        for name, model in self.models.items():
            self.logger.info("Training %s", name)
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            metric = self._metrics(y_test.to_numpy(), preds)
            self.metrics[name] = metric
            self.logger.info("%s metrics: %s", name, metric)
            if metric["RMSE"] < best_rmse:
                best_rmse = metric["RMSE"]
                self.best_model_name = name
                self.best_model = model

        self.metrics["best_model"] = {"name": self.best_model_name, "RMSE": best_rmse}
        self.metrics["feature_columns"] = {"count": float(len(feature_cols))}
        self.logger.info("Best model selected: %s", self.best_model_name)
        return self.metrics

    def get_feature_importance(self, feature_columns: List[str]) -> pd.DataFrame:
        """Return sorted feature importance dataframe from best model."""
        if self.best_model is None:
            raise RuntimeError("Best model not available. Train models first.")

        if hasattr(self.best_model, "feature_importances_"):
            scores = self.best_model.feature_importances_
        else:
            scores = np.zeros(len(feature_columns))

        importance_df = pd.DataFrame({"feature": feature_columns, "importance": scores})
        return importance_df.sort_values("importance", ascending=False)

    def save(self, model_path: Path, metrics_path: Path, feature_columns: List[str]) -> None:
        """Persist model bundle and metrics."""
        if self.best_model is None:
            raise RuntimeError("No trained model to save.")

        model_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)

        joblib.dump({"model": self.best_model, "name": self.best_model_name, "features": feature_columns}, model_path)
        with metrics_path.open("w", encoding="utf-8") as fp:
            json.dump(self.metrics, fp, indent=2)
        self.logger.info("Saved model to %s and metrics to %s", model_path, metrics_path)

    @staticmethod
    def load(model_path: Path):
        """Load model bundle from disk."""
        bundle = joblib.load(model_path)
        return bundle["model"], bundle["name"], bundle["features"]
