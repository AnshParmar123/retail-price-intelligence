#!/usr/bin/env bash
set -euo pipefail

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

echo "✅ Setup complete"
echo "Run training: python main.py train --data data/flipkart_com-ecommerce_sample.csv"
echo "Run streamlit: streamlit run streamlit_app/Home.py"
