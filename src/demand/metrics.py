"""Forecast accuracy metrics (Day 5 Task 5).

MAE   mean absolute error (pickups)
RMSE  root mean squared error (penalises large misses)
WAPE  sum |error| / sum actual  (a percentage that works with zero hours)
MASE  MAE / scale, where scale = in-sample MAE of the seasonal-naive forecast
      (same hour last week, 168 h) on the TRAINING data. < 1 = better than
      seasonal naive usually is.
MAPE  mean |error| / actual - shown only to demonstrate why it breaks with zeros.
"""

import numpy as np
import pandas as pd

SEASON = 168


def mae(y, yhat) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(yhat))))


def rmse(y, yhat) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2)))


def wape(y, yhat) -> float:
    y, yhat = np.asarray(y, dtype=float), np.asarray(yhat, dtype=float)
    return float(np.abs(y - yhat).sum() / np.abs(y).sum())


def mape(y, yhat) -> float:
    """Mean absolute percentage error. Infinite if any actual is 0 (on purpose)."""
    y, yhat = np.asarray(y, dtype=float), np.asarray(yhat, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.mean(np.abs(y - yhat) / np.abs(y)))


def seasonal_scale(train_y: pd.Series, season: int = SEASON) -> float:
    """In-sample MAE of the seasonal naive forecast (denominator of MASE)."""
    y = np.asarray(train_y, dtype=float)
    return float(np.mean(np.abs(y[season:] - y[:-season])))


def mase(y, yhat, scale: float) -> float:
    return mae(y, yhat) / scale


def score(df: pd.DataFrame, scales: dict, pred: str = "yhat") -> dict:
    """All metrics for rows with columns zone_id, y, `pred`.

    MASE is computed per zone (each zone's own scale) and averaged, so every zone
    counts equally; MAE/RMSE/WAPE pool all rows.
    """
    per_zone = [mase(g["y"], g[pred], scales[z]) for z, g in df.groupby("zone_id")]
    return {"MAE": mae(df["y"], df[pred]), "RMSE": rmse(df["y"], df[pred]),
            "WAPE": wape(df["y"], df[pred]), "MASE": float(np.mean(per_zone))}
