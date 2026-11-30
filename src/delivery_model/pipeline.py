"""scikit-learn pipelines for the late-delivery model (Day 4 Task 4).

One ColumnTransformer prepares the data for every model:
  - skewed numbers (distance, price, weight, ...): median impute -> log1p -> scale
  - other numbers: median impute -> scale
  - categories: most-frequent impute -> one-hot (rare levels grouped as 'infrequent';
    levels never seen in training are ignored instead of crashing)
  - binary flags: passed through
Because preprocessing lives INSIDE the pipeline, it is fitted on training data
only and applied identically at prediction time (no leakage from val/test).
"""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from delivery_model.features import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    TARGET,
)

LOG_FEATURES = ["distance_km", "price", "freight", "weight_g", "volume_cm3",
                "seller_hist_orders", "freight_price_ratio"]
PLAIN_NUMERIC = [f for f in NUMERIC_FEATURES if f not in LOG_FEATURES]
MODEL_NAMES = ["dummy", "logistic_regression", "random_forest", "lightgbm"]
SEED = 42


def build_preprocessor() -> ColumnTransformer:
    log_numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30)),
    ])
    return ColumnTransformer([
        ("log_num", log_numeric, LOG_FEATURES),
        ("num", numeric, PLAIN_NUMERIC),
        ("cat", categorical, CATEGORICAL_FEATURES),
        ("bin", "passthrough", BINARY_FEATURES),
    ])


def make_model(name: str, weighted: bool):
    """weighted=True -> class_weight='balanced' (late orders count ~15x more)."""
    class_weight = "balanced" if weighted else None
    if name == "dummy":
        return DummyClassifier(strategy="prior")
    if name == "logistic_regression":
        return LogisticRegression(max_iter=3000, C=1.0, class_weight=class_weight)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=20,
                                      max_features="sqrt", class_weight=class_weight,
                                      n_jobs=-1, random_state=SEED)
    if name == "lightgbm":
        return LGBMClassifier(n_estimators=500, learning_rate=0.03, num_leaves=31,
                              min_child_samples=50, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, class_weight=class_weight,
                              random_state=SEED, verbose=-1)
    raise ValueError(f"unknown model {name}")


def make_pipeline(name: str, weighted: bool = False) -> Pipeline:
    return Pipeline([("prep", build_preprocessor()), ("model", make_model(name, weighted))])


def to_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Model inputs (only the allowed FEATURES) and target."""
    X = df[FEATURES].copy()
    X[CATEGORICAL_FEATURES] = X[CATEGORICAL_FEATURES].astype(object)
    return X, df[TARGET].astype(int)
