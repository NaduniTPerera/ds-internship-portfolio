import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from serving.model import single_threaded
from serving.store import json_safe


def test_json_safe_turns_nan_and_inf_into_null():
    safe = json_safe({"distance_km": float("nan"), "x": float("inf"), "ok": 1.5,
                      "state": "SP", "n": 2, "ts": pd.Timestamp("2018-05-01")})
    assert safe == {"distance_km": None, "x": None, "ok": 1.5, "state": "SP", "n": 2,
                    "ts": "2018-05-01T00:00:00"}
    json.dumps(safe, allow_nan=False)          # strictly valid JSON (Postgres accepts it)


def test_single_threaded_sets_every_n_jobs_to_one():
    model = Pipeline([
        ("prep", ColumnTransformer([("s", StandardScaler(), [0])], n_jobs=-1)),
        ("model", RandomForestClassifier(n_estimators=5, n_jobs=-1)),
    ]).fit(np.random.default_rng(0).normal(size=(20, 1)), [0, 1] * 10)
    single_threaded(model)
    assert model.named_steps["prep"].n_jobs == 1
    assert model.named_steps["model"].n_jobs == 1


def test_order_payloads_are_valid_api_requests():
    from serving.schemas import OrderIn
    from serving.store import order_payloads
    from tests.serving_fixtures import VALID_ORDER

    row = VALID_ORDER | {"purchase_ts": pd.Timestamp("2018-05-10 09:30"),
                         "approved_ts": pd.NaT, "weight_g": np.nan,
                         "estimated_delivery_date": pd.Timestamp("2018-05-28").date()}
    body = order_payloads(pd.DataFrame([row]))[0]
    assert body["purchase_ts"] == "2018-05-10T09:30:00"
    assert body["approved_ts"] is None and body["weight_g"] is None
    json.dumps(body)                                     # JSON-ready
    OrderIn.model_validate(body)                         # accepted by the API schema


def test_memory_logger_and_performance_summary():
    from serving.monitor_prep import performance
    from serving.store import LogRecord, MemoryPredictionLogger

    log = MemoryPredictionLogger()
    log.write([LogRecord.__new__(LogRecord)])
    assert len(log.records) == 1
    df = pd.DataFrame({"is_late": [0, 0, 1, 1], "prediction": [0.1, 0.4, 0.35, 0.8]})
    perf = performance(df)
    assert perf["orders"] == 4 and perf["late_rate"] == 0.5
    assert perf["roc_auc"] == 0.75
