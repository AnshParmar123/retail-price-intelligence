"""Global configuration for retail price forecasting project."""

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
LOGS_DIR = BASE_DIR / "logs"

DEFAULT_DATA_PATH = DATA_DIR / "flipkart_com-ecommerce_sample.csv"
DEFAULT_MODEL_PATH = MODELS_DIR / "best_model.joblib"
DEFAULT_METRICS_PATH = REPORTS_DIR / "model_metrics.json"
DEFAULT_FORECAST_PATH = REPORTS_DIR / "forecast_results.csv"
DEFAULT_ANOMALY_PATH = REPORTS_DIR / "anomaly_results.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.2

RF_PARAMS = {
    "n_estimators": 400,
    "max_depth": 24,
    "min_samples_split": 4,
    "min_samples_leaf": 2,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

XGB_PARAMS = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 8,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "objective": "reg:squarederror",
    "random_state": RANDOM_STATE,
}

ANOMALY_PARAMS = {
    "n_estimators": 300,
    "contamination": 0.03,
    "random_state": RANDOM_STATE,
}

for path in [DATA_DIR, MODELS_DIR, REPORTS_DIR, LOGS_DIR, SRC_DIR]:
    path.mkdir(parents=True, exist_ok=True)
