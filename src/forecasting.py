"""Forecasting module for future price prediction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
from xgboost import XGBRegressor


@dataclass
class ForecastResult:
    horizon_days: int
    forecast: pd.DataFrame


class PriceForecaster:
    """Generate 7/30/90 day forecasts using XGBoost + moving average baselines."""

    def __init__(self, logger, random_state: int = 42) -> None:
        self.logger = logger
        self.random_state = random_state
        self.model = XGBRegressor(
            n_estimators=350,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=random_state,
        )

    @staticmethod
    def _prepare_daily_data(df: pd.DataFrame) -> pd.DataFrame:
        daily = (
            df.groupby("event_date", as_index=False)["discounted_price"]
            .mean()
            .sort_values("event_date")
            .reset_index(drop=True)
        )
        return daily

    def _create_time_features(self, data: pd.DataFrame) -> pd.DataFrame:
        out = data.copy()
        out["day"] = out["event_date"].dt.day
        out["week"] = out["event_date"].dt.isocalendar().week.astype(int)
        out["month"] = out["event_date"].dt.month
        out["quarter"] = out["event_date"].dt.quarter
        out["day_of_week"] = out["event_date"].dt.dayofweek
        out["lag_1"] = out["discounted_price"].shift(1)
        out["lag_7"] = out["discounted_price"].shift(7)
        out["lag_30"] = out["discounted_price"].shift(30)
        out["roll_mean_7"] = out["discounted_price"].shift(1).rolling(7, min_periods=1).mean()
        out["roll_std_7"] = out["discounted_price"].shift(1).rolling(7, min_periods=2).std()
        out["roll_mean_30"] = out["discounted_price"].shift(1).rolling(30, min_periods=1).mean()
        out["roll_std_30"] = out["discounted_price"].shift(1).rolling(30, min_periods=2).std()
        out = out.bfill().ffill()
        return out

    @staticmethod
    def _moving_average_forecast(series: pd.Series, horizon: int, window: int = 14) -> np.ndarray:
        values = series.tolist()
        preds: List[float] = []
        for _ in range(horizon):
            base = values[-window:] if len(values) >= window else values
            pred = float(np.mean(base)) if base else 0.0
            preds.append(pred)
            values.append(pred)
        return np.array(preds)

    def forecast(self, df: pd.DataFrame, horizons: List[int] | None = None) -> Dict[int, ForecastResult]:
        """Generate forecasts for requested horizons."""
        horizons = horizons or [7, 30, 90]
        daily = self._prepare_daily_data(df)
        feat = self._create_time_features(daily)
        feature_cols = [
            "day",
            "week",
            "month",
            "quarter",
            "day_of_week",
            "lag_1",
            "lag_7",
            "lag_30",
            "roll_mean_7",
            "roll_std_7",
            "roll_mean_30",
            "roll_std_30",
        ]

        self.model.fit(feat[feature_cols], feat["discounted_price"])
        residual_std = float(np.std(feat["discounted_price"] - self.model.predict(feat[feature_cols])))
        ma_preds = self._moving_average_forecast(daily["discounted_price"], max(horizons), window=14)

        results: Dict[int, ForecastResult] = {}
        working = daily.copy()

        for horizon in sorted(horizons):
            needed = horizon - (len(working) - len(daily))
            if needed > 0:
                for _ in range(needed):
                    next_date = working["event_date"].max() + pd.Timedelta(days=1)
                    temp = pd.concat(
                        [working, pd.DataFrame({"event_date": [next_date], "discounted_price": [np.nan]})],
                        ignore_index=True,
                    )
                    temp_feat = self._create_time_features(temp)
                    pred = float(self.model.predict(temp_feat.tail(1)[feature_cols])[0])
                    working.loc[len(working)] = [next_date, pred]

            fc = working.tail(horizon).copy().reset_index(drop=True)
            fc.rename(columns={"discounted_price": "xgb_forecast"}, inplace=True)
            fc["ma_forecast"] = ma_preds[:horizon]
            fc["forecast"] = (fc["xgb_forecast"] * 0.7) + (fc["ma_forecast"] * 0.3)
            fc["lower_ci"] = fc["forecast"] - 1.96 * residual_std
            fc["upper_ci"] = fc["forecast"] + 1.96 * residual_std
            fc["horizon_days"] = horizon
            results[horizon] = ForecastResult(horizon_days=horizon, forecast=fc)

        self.logger.info("Forecasting complete for horizons: %s", horizons)
        return results
