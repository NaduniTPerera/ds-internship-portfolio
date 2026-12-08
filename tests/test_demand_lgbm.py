import numpy as np
import pandas as pd

from demand.backtest import build_features
from demand.lgbm import DEFAULT_PARAMS, backtest, training_rows


def fake_demand(days: int = 70) -> pd.DataFrame:
    ts = pd.date_range("2024-04-01", periods=24 * days, freq="h")
    rng = np.random.default_rng(0)
    rows = []
    for zone, level in [(1, 50), (2, 10)]:
        hour = np.asarray(ts.hour)        # a plain array (an Index has no .clip)
        y = level * (1 + np.sin(2 * np.pi * hour / 24)) + rng.normal(0, 1, len(ts))
        rows.append(pd.DataFrame({"zone_id": zone, "hour_ts": ts, "pickups": y.clip(0)}))
    return pd.concat(rows, ignore_index=True)


def test_training_rows_end_before_the_fold():
    feats = build_features(fake_demand())
    cut = pd.Timestamp("2024-05-20")
    rows = training_rows(feats, cut)
    assert rows["hour_ts"].max() < cut
    assert rows["lag_168"].notna().all()


def test_backtest_predicts_every_hour_of_every_fold_without_negatives():
    feats = build_features(fake_demand())
    starts = [pd.Timestamp("2024-05-27"), pd.Timestamp("2024-06-03")]
    preds, models = backtest(feats, {**DEFAULT_PARAMS, "n_estimators": 30}, starts=starts)
    assert len(models) == 2
    assert len(preds) == 2 * 2 * 7 * 24            # folds x zones x days x hours
    assert (preds["yhat"] >= 0).all()
    # a learnable daily pattern: the model must beat a flat forecast
    flat = np.abs(preds["y"] - preds["y"].mean()).mean()
    assert np.abs(preds["y"] - preds["yhat"]).mean() < flat
