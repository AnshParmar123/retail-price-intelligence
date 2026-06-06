"""Business insights module."""

from __future__ import annotations

from typing import Dict

import pandas as pd


class BusinessInsights:
    """Generate actionable retail insights from transformed data."""

    def __init__(self, logger) -> None:
        self.logger = logger

    def generate(self, df: pd.DataFrame) -> Dict[str, object]:
        self.logger.info("Generating business insights")

        month_discount = df.groupby("month")["discount_percentage"].mean()
        month_price = df.groupby("month")["discounted_price"].mean()
        cat_vol = df.groupby("main_category")["discounted_price"].std().sort_values(ascending=False)

        best_buying_month = int(month_price.idxmin()) if not month_price.empty else None
        highest_discount_month = int(month_discount.idxmax()) if not month_discount.empty else None

        cat_eff = (
            df.groupby("main_category")
            .apply(
                lambda x: (x["discount_percentage"].mean() / (x["discounted_price"].mean() + 1e-9))
                * 1000
            )
            .sort_values(ascending=False)
        )

        insights = {
            "best_buying_month": best_buying_month,
            "highest_discount_month": highest_discount_month,
            "most_volatile_categories": cat_vol.head(10).round(2).to_dict(),
            "discount_effectiveness_score": cat_eff.head(10).round(4).to_dict(),
            "avg_discount_pct": float(df["discount_percentage"].mean()),
            "avg_discounted_price": float(df["discounted_price"].mean()),
        }
        return insights
