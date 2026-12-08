"""Shared fixtures for serving tests: a valid order, a fake model, a small snapshot."""

import numpy as np
import pandas as pd

from serving.app import Services
from serving.features import build_snapshot
from serving.model import ModelBundle
from serving.store import MemoryPredictionLogger

ZIPS = {"01000": (-23.55, -46.63), "20000": (-22.90, -43.17)}

VALID_ORDER = {
    "order_id": "abc123",
    "purchase_ts": "2018-05-10T09:30:00",
    "approved_ts": "2018-05-10T09:50:00",
    "estimated_delivery_date": "2018-05-28",
    "seller_id": "s1",
    "seller_state": "SP",
    "customer_state": "RJ",
    "seller_zip_prefix": "01000",
    "customer_zip_prefix": "20000",
    "category": "housewares",
    "price": 89.9,
    "freight": 15.2,
    "n_items": 2,
    "n_products": 1,
    "n_sellers": 1,
    "weight_g": 800,
    "volume_cm3": 4000,
}


class FakeModel:
    """Risk rises as the slack (promise minus usual route time) shrinks."""

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = 1 / (1 + np.exp(X["slack_days"].fillna(0).to_numpy() / 3))
        return np.column_stack([1 - p, p])


def small_snapshot():
    t0 = pd.Timestamp("2018-03-01")
    history = pd.DataFrame({
        "seller_id": ["s1", "s1", "s2"],
        "seller_state": ["SP", "SP", "SP"],
        "customer_state": ["RJ", "RJ", "RJ"],
        "prediction_ts": [t0, t0 + pd.Timedelta(days=3), t0],
        "delivered_ts": [t0 + pd.Timedelta(days=8), t0 + pd.Timedelta(days=20),
                         t0 + pd.Timedelta(days=9)],
        "is_late": [0, 1, 0],
    })
    return build_snapshot(history, ZIPS, as_of="2018-05-01")


def make_services(threshold: float = 0.4) -> Services:
    bundle = ModelBundle(model=FakeModel(), name="late_delivery_model", alias="champion",
                         version="7", run_id="run-test", threshold=threshold)
    return Services(bundle, small_snapshot(), MemoryPredictionLogger())
