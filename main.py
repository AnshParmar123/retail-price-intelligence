"""CLI entry point for retail price forecasting project."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from config import DEFAULT_DATA_PATH, REPORTS_DIR
from src.pipeline import RetailPricePipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Retail Price Forecasting and Discount Pattern Analysis")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Run end-to-end training pipeline")
    train_parser.add_argument("--data", type=str, default=str(DEFAULT_DATA_PATH), help="Path to input CSV dataset")

    pred_parser = subparsers.add_parser("predict", help="Predict discounted prices on new data")
    pred_parser.add_argument("--input", type=str, required=True, help="Path to input CSV")
    pred_parser.add_argument(
        "--output",
        type=str,
        default=str(REPORTS_DIR / "prediction_results.csv"),
        help="Path to save prediction output",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    pipeline = RetailPricePipeline()

    if args.command == "train":
        result = pipeline.run_training_pipeline(args.data)
        print("Training pipeline completed.")
        print(result)

    elif args.command == "predict":
        input_df = pd.read_csv(args.input)
        out_df = pipeline.run_prediction(input_df)
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_path, index=False)
        print(f"Predictions saved to: {out_path}")


if __name__ == "__main__":
    main()
