import numpy as np
import pandas as pd
import pytest

from demand.backtest import (
    LAG_FEATURES,
    ORIGIN_FEATURES,
    baseline_forecasts,
    build_features,
    fold_windows,
    origin_of,
)
from demand.metrics import mape, mase, seasonal_scale, wape


def increasing_demand(days: int = 40) -> pd.DataFrame:
    """pickups = hours since start: the value tells you WHEN it was observed."""
    ts = pd.date_range("2024-01-01", periods=24 * days, freq="h")
    return pd.DataFrame({"zone_id": 7, "hour_ts": ts, "pickups": np.arange(len(ts), dtype=float)})


def test_no_feature_uses_data_after_the_forecast_origin():
    feats = build_features(increasing_demand()).dropna()
    value_at_origin = (origin_of(feats["hour_ts"]) - pd.Timestamp("2024-01-01")) \
        / pd.Timedelta(hours=1)
    for col in [*LAG_FEATURES, *ORIGIN_FEATURES, "same_hour_mean_4w"]:
        if col.startswith("roll_std"):
            continue                       # a spread, not a level
        assert (feats[col] <= value_at_origin + 1e-9).all(), f"{col} looks ahead"
    assert (feats["last_obs"] == value_at_origin).all()   # exactly the origin hour


def test_origin_is_the_last_hour_of_the_previous_day():
    ts = pd.Series(pd.to_datetime(["2024-06-10 00:00", "2024-06-10 18:00"]))
    assert (origin_of(ts) == pd.Timestamp("2024-06-09 23:00")).all()


def test_baselines():
    feats = build_features(increasing_demand()).dropna()
    b = baseline_forecasts(feats)
    hours = (feats["hour_ts"] - pd.Timestamp("2024-01-01")) / pd.Timedelta(hours=1)
    assert (b["seasonal_naive"] == hours - 168).all()
    assert (b["naive"] == feats["last_obs"]).all()


def test_folds_are_four_consecutive_weeks():
    w = fold_windows()
    assert len(w) == 4
    assert all((end - start) == pd.Timedelta(days=7) for start, end in w)
    assert all(w[i][1] == w[i + 1][0] for i in range(3))


def test_mape_breaks_on_zero_but_wape_does_not():
    y, yhat = np.array([0.0, 10.0]), np.array([1.0, 10.0])
    assert np.isinf(mape(y, yhat))
    assert wape(y, yhat) == pytest.approx(0.1)


def test_mase_scale_is_in_sample_seasonal_naive_error():
    y = pd.Series(np.tile([1.0, 3.0], 200))          # period-2 pattern
    assert seasonal_scale(y, season=2) == 0.0
    assert seasonal_scale(pd.Series(np.arange(10.0)), season=2) == 2.0
    assert mase([1, 2], [2, 3], scale=2.0) == 0.5
