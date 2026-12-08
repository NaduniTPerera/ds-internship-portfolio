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
