import numpy as np
import pandas as pd
import pytest

from delivery_model.evaluate import (
    baseline_costs,
    best_threshold,
    classification_metrics,
    cost_curve,
)
from delivery_model.features import CATEGORICAL_FEATURES, FEATURES, TARGET, TIME_COLUMN
from delivery_model.pipeline import make_pipeline, to_xy
from delivery_model.split import time_split


def fake_orders(n: int, start: str, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({TIME_COLUMN: pd.date_range(start, periods=n, freq="D")})
    for col in FEATURES:
        df[col] = rng.normal(5, 1, n).clip(0)
    for col in CATEGORICAL_FEATURES:
        df[col] = rng.choice(["a", "b"], n)
    df["same_state"] = rng.integers(0, 2, n)
    df[TARGET] = (df["promised_days"] + rng.normal(0, 1, n) < 4.5).astype(int)
    return df


def test_time_split_is_ordered_and_complete():
    df = fake_orders(800, "2017-06-01")
    parts = time_split(df)
    assert sum(len(p) for p in parts.values()) == len(df)
    assert parts["train"][TIME_COLUMN].max() < parts["val"][TIME_COLUMN].min()
    assert parts["val"][TIME_COLUMN].max() < parts["test"][TIME_COLUMN].min()


def test_cost_curve_and_best_threshold_by_hand():
    y = np.array([1, 1, 0, 0, 0])
    p = np.array([0.9, 0.3, 0.4, 0.2, 0.1])
    curve = cost_curve(y, p).set_index("threshold")
    # t = 0.35: flag 0.9 and 0.4 -> 1 FN (0.3) and 1 FP (0.4) -> 30 + 5
    assert curve.loc[0.35, "cost"] == 35
    # t = 0.25: flag 0.9, 0.3, 0.4 -> 0 FN, 1 FP -> 5 (the minimum)
    t, cost = best_threshold(y, p)
    assert cost == 5 and 0.2 < t <= 0.3
    assert baseline_costs(y) == {"no_model": 60, "flag_everyone": 15}


def test_metrics_at_threshold():
    m = classification_metrics([1, 1, 0, 0], [0.9, 0.2, 0.6, 0.1], threshold=0.5)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (1, 1, 1, 1)
    assert m["precision"] == 0.5 and m["recall"] == 0.5


@pytest.mark.parametrize("name", ["logistic_regression", "lightgbm"])
def test_pipeline_handles_unseen_category(name):
    train = fake_orders(400, "2017-01-01", seed=1)
    X, y = to_xy(train)
    pipe = make_pipeline(name).fit(X, y)
    new = fake_orders(5, "2018-06-01", seed=2)
    new.loc[0, "category"] = "never_seen_before"
    X_new, _ = to_xy(new)
    p = pipe.predict_proba(X_new)[:, 1]
    assert p.shape == (5,) and ((p >= 0) & (p <= 1)).all()
