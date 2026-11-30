"""Rolling-origin backtest framework, baselines and leakage-safe features (Day 5).

Forecast setup (used by every method):
  * A forecast is made once a day at 00:00 for the next 24 hours.
  * The ORIGIN of a target hour t is the last observed hour before that day:
    origin(t) = midnight(t) - 1 h. Only data up to the origin may be used.
  * Backtest: 4 folds = the 4 weeks starting June 2, 9, 16, 23 (2024). For each
    fold, models train on everything before the fold start and forecast each of
    the 7 days (re-using actuals up to each day's origin, as in daily operation).
  * Tuning (Task 6) uses separate folds in May, so June stays untouched.
"""

import numpy as np
import pandas as pd

from demand.data import us_holidays

FOLD_STARTS = [pd.Timestamp(d) for d in ("2024-06-02", "2024-06-09", "2024-06-16", "2024-06-23")]
TUNING_FOLD_STARTS = [pd.Timestamp(d) for d in ("2024-05-05", "2024-05-12", "2024-05-19")]
FOLD_DAYS = 7

LAG_FEATURES = ["lag_24", "lag_48", "lag_168", "lag_336"]
ORIGIN_FEATURES = ["last_obs", "last_obs_2", "roll_mean_24", "roll_std_24",
                   "roll_mean_168", "roll_std_168"]
CALENDAR_FEATURES = ["hour", "day_of_week", "is_weekend", "is_holiday"]
FEATURES = ["zone_id", *LAG_FEATURES, *ORIGIN_FEATURES, "same_hour_mean_4w",
            *CALENDAR_FEATURES]
CATEGORICAL = ["zone_id"]


def fold_windows(starts=FOLD_STARTS, days: int = FOLD_DAYS) -> list[tuple]:
    return [(s, s + pd.Timedelta(days=days)) for s in starts]


def origin_of(ts: pd.Series) -> pd.Series:
    """Last observed hour before the forecast is made: midnight of the target day - 1 h."""
    return ts.dt.normalize() - pd.Timedelta(hours=1)


def build_features(demand: pd.DataFrame) -> pd.DataFrame:
    """One row per zone x hour with target `y` and features known at the origin.

    Target-relative lags (24, 48, 168, 336 h) are always at or before the origin
    for a 24-hour horizon. 'last_obs' / 'last_obs_2' are lag 1 and lag 2 relative to
    the ORIGIN (true lag 1/2 of a 6 pm target is unknown at midnight). Rolling
    statistics are taken over windows that END at the origin.
    """
    out = []
    holidays = us_holidays()
    for zone_id, g in demand.sort_values("hour_ts").groupby("zone_id"):
        s = g.set_index("hour_ts")["pickups"].astype(float)
        f = pd.DataFrame({"zone_id": zone_id, "hour_ts": s.index, "y": s.to_numpy()})
        for lag in (24, 48, 168, 336):
            f[f"lag_{lag}"] = s.shift(lag).to_numpy()
        f["same_hour_mean_4w"] = np.mean([s.shift(168 * k).to_numpy() for k in (1, 2, 3, 4)],
                                         axis=0)
        origin = origin_of(f["hour_ts"])
        at_origin = {
            "last_obs": s,
            "last_obs_2": s.shift(1),
            "roll_mean_24": s.rolling(24).mean(),
            "roll_std_24": s.rolling(24).std(),
            "roll_mean_168": s.rolling(168).mean(),
            "roll_std_168": s.rolling(168).std(),
        }
        for name, series in at_origin.items():
            f[name] = series.reindex(origin).to_numpy()   # value AT the origin, never later
        f["hour"] = f["hour_ts"].dt.hour
        f["day_of_week"] = f["hour_ts"].dt.day_of_week
        f["is_weekend"] = (f["day_of_week"] >= 5).astype(int)
        f["is_holiday"] = f["hour_ts"].dt.normalize().isin(holidays).astype(int)
        out.append(f)
    feats = pd.concat(out, ignore_index=True)
    feats["zone_id"] = feats["zone_id"].astype("category")
    return feats


def baseline_forecasts(feats: pd.DataFrame) -> pd.DataFrame:
    """The 4 baselines, all made at the origin for a 24-hour horizon."""
    return pd.DataFrame({
        "naive": feats["last_obs"],                     # last observed hour, repeated
        "seasonal_naive": feats["lag_168"],             # same hour last week
        "moving_average_24h": feats["roll_mean_24"],    # mean of the last 24 h, flat
        "seasonal_ma_4w": feats["same_hour_mean_4w"],   # same hour, last 4 weeks
    }, index=feats.index)


def zone_scales(demand: pd.DataFrame, before: pd.Timestamp) -> dict:
    """MASE denominators per zone, from data strictly before `before` (the fold start)."""
    from demand.metrics import seasonal_scale
    train = demand[demand["hour_ts"] < before].sort_values("hour_ts")
    return {z: seasonal_scale(g["pickups"]) for z, g in train.groupby("zone_id")}


def in_window(feats: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    return (feats["hour_ts"] >= start) & (feats["hour_ts"] < end)
