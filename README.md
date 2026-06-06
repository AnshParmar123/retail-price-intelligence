# Retail Price Forecasting and Discount Pattern Analysis Using E-Commerce Data

A production-grade Python AI/ML system for retail price intelligence using Flipkart e-commerce product data.

## 🚀 Features

- End-to-end **data preprocessing** for real-world noisy e-commerce data
- Advanced **feature engineering** (temporal, lag, rolling, seasonality, holiday flags)
- Dual-model training:
  - Random Forest Regressor
  - XGBoost Regressor
- Automatic best model selection based on RMSE
- **Time-series forecasting** (7, 30, 90 days) with confidence intervals
- **Anomaly detection** using Isolation Forest:
  - fake discount patterns
  - price spikes
- Rich **interactive visualizations** with Plotly
- Actionable **business insights** and markdown report generation
- Multi-page **Streamlit dashboard** with upload, controls, dark mode, and export/download options
- CLI-driven workflow for training and prediction

---

## 📁 Project Structure

```bash
retail_price_forecasting/
├── config.py
├── main.py
├── install.sh
├── setup.py
├── requirements.txt
├── README.md
├── data/
│   └── flipkart_com-ecommerce_sample.csv
├── logs/
├── models/
├── reports/
├── src/
│   ├── __init__.py
│   ├── logger.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── ml_models.py
│   ├── forecasting.py
│   ├── anomaly_detection.py
│   ├── visualization.py
│   ├── business_insights.py
│   ├── report_generator.py
│   └── pipeline.py
└── streamlit_app/
    ├── __init__.py
    ├── Home.py
    ├── utils.py
    └── pages/
        ├── 📊_Data_Analysis.py
        ├── 🔮_Price_Forecasting.py
        ├── 💰_Discount_Analysis.py
        └── 📈_Model_Performance.py
```

---

## ⚙️ Installation

### Option 1: One-command setup

```bash
chmod +x install.sh
./install.sh
```

### Option 2: Manual setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🧠 Run ML Pipeline (CLI)

### Train + Evaluate + Forecast + Detect anomalies

```bash
python main.py train --data data/flipkart_com-ecommerce_sample.csv
```

Generates:
- `models/best_model.joblib`
- `reports/model_metrics.json`
- `reports/feature_importance.csv`
- `reports/forecast_results.csv`
- `reports/anomaly_results.csv`
- `reports/business_insights.json`
- `reports/analysis_report.md`

### Predict on new input file

```bash
python main.py predict --input data/flipkart_com-ecommerce_sample.csv --output reports/prediction_results.csv
```

---

## 📊 Run Streamlit Web App

```bash
streamlit run streamlit_app/Home.py
```

Pages:
1. **Home** – introduction, dataset overview, quick stats
2. **📊 Data Analysis** – distributions, trends, correlations
3. **🔮 Price Forecasting** – run forecasting and download outputs
4. **💰 Discount Analysis** – anomalies + discount behavior + insights
5. **📈 Model Performance** – model comparison and feature importance

Dashboard supports:
- CSV upload/reload
- Interactive horizon controls
- Download results (CSV/JSON)
- Export plots (HTML)
- Dark mode toggle

---

## 🧪 Model & Data Pipeline Notes

- Dataset analyzed: Flipkart sample CSV (20,000 rows, 15 raw columns)
- Handles missing values, noisy strings, invalid numerics, and outliers
- Creates synthetic date sequence if valid date missing
- Extracts and encodes product categories/brand labels
- Builds lag/rolling/statistical and seasonal features for forecasting
- Best model is auto-selected via RMSE on temporal split

---

## 📌 Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn
- XGBoost
- LightGBM (dependency included)
- Plotly, Matplotlib, Seaborn
- Streamlit
- Joblib
- Holidays

---

## 🔐 Production-readiness considerations

- Modular OOP architecture
- Type hints and docstrings
- Logging with rotating file handler
- Defensive preprocessing and parsing
- Automated report generation
- Easy setup scripts

---

## 📄 License

For internal/demo usage. Add your preferred OSS/commercial license before external distribution.
