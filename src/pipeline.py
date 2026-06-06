"""End-to-end pipeline orchestration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from config import ANOMALY_PARAMS, DEFAULT_ANOMALY_PATH, DEFAULT_FORECAST_PATH, DEFAULT_METRICS_PATH, DEFAULT_MODEL_PATH, LOGS_DIR, RF_PARAMS, REPORTS_DIR, XGB_PARAMS
from src.anomaly_detection import DiscountAnomalyDetector
from src.business_insights import BusinessInsights
from src.data_preprocessing import DataPreprocessor
from src.feature_engineering import FeatureEngineer
from src.forecasting import PriceForecaster
from src.logger import LoggerFactory
from src.ml_models import ModelTrainer
from src.report_generator import ReportGenerator


class RetailPricePipeline:
    """Train models, forecast prices, detect anomalies and generate reports."""

    def __init__(self) -> None:
        self.logger = LoggerFactory.get_logger("RetailPricePipeline", LOGS_DIR)
        self.preprocessor = DataPreprocessor(self.logger)
        self.feature_engineer = FeatureEngineer(self.logger)
        self.model_trainer = ModelTrainer(self.logger, RF_PARAMS, XGB_PARAMS)
        self.forecaster = PriceForecaster(self.logger)
        self.anomaly_detector = DiscountAnomalyDetector(self.logger, ANOMALY_PARAMS)
        self.insights_engine = BusinessInsights(self.logger)
        self.report_generator = ReportGenerator(self.logger)

    def run_training_pipeline(self, data_path: str) -> Dict[str, object]:
        """Execute complete training + analysis pipeline."""
        raw = self.preprocessor.load_data(data_path)
        clean = self.preprocessor.preprocess(raw)
        features = self.feature_engineer.engineer(clean)

        metrics = self.model_trainer.train(features, target_col="discounted_price")
        feature_cols = [c for c in features.select_dtypes(include=["number"]).columns if c != "discounted_price"]
        self.model_trainer.save(DEFAULT_MODEL_PATH, DEFAULT_METRICS_PATH, feature_cols)

        importance_df = self.model_trainer.get_feature_importance(feature_cols)
        importance_df.to_csv(REPORTS_DIR / "feature_importance.csv", index=False)

        forecast_results = self.forecaster.forecast(features, horizons=[7, 30, 90])
        forecast_df = pd.concat([v.forecast for v in forecast_results.values()], ignore_index=True)
        forecast_df.to_csv(DEFAULT_FORECAST_PATH, index=False)

        anomaly_df = self.anomaly_detector.detect(features)
        anomaly_df.to_csv(DEFAULT_ANOMALY_PATH, index=False)

        insights = self.insights_engine.generate(features)
        with (REPORTS_DIR / "business_insights.json").open("w", encoding="utf-8") as fp:
            json.dump(insights, fp, indent=2)

        self.report_generator.create_markdown_report(
            output_path=REPORTS_DIR / "analysis_report.md",
            preprocessing_report=self.preprocessor.artifacts.report,
            metrics=metrics,
            insights=insights,
            forecast_df=forecast_df,
            anomaly_df=anomaly_df,
        )

        return {
            "metrics": metrics,
            "insights": insights,
            "forecast_path": str(DEFAULT_FORECAST_PATH),
            "anomaly_path": str(DEFAULT_ANOMALY_PATH),
        }

    def run_prediction(self, input_df: pd.DataFrame) -> pd.DataFrame:
        """Predict discounted price for new records using saved best model."""
        model, name, feature_cols = self.model_trainer.load(DEFAULT_MODEL_PATH)
        data = self.preprocessor.preprocess(input_df)
        data = self.feature_engineer.engineer(data)

        missing_cols = [c for c in feature_cols if c not in data.columns]
        for col in missing_cols:
            data[col] = 0.0

        preds = model.predict(data[feature_cols])
        out = data.copy()
        out["predicted_discounted_price"] = preds
        out["model_used"] = name
        return out
