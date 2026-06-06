from setuptools import find_packages, setup

setup(
    name="retail_price_forecasting",
    version="1.0.0",
    description="Retail Price Forecasting and Discount Pattern Analysis Using E-Commerce Data",
    packages=find_packages(include=["src", "src.*"]),
    install_requires=[
        "pandas==2.2.2",
        "numpy==1.26.4",
        "scikit-learn==1.5.1",
        "xgboost==2.1.1",
        "plotly==5.24.1",
        "streamlit==1.39.0",
        "joblib==1.4.2",
        "holidays==0.58",
        "tabulate==0.9.0",
    ],
    python_requires=">=3.10",
)
