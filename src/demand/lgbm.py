"""Global LightGBM for all 20 zones (Day 5 Task 4).

One model learns from every zone; zone_id is a categorical feature so zone-specific
patterns can still be learned. Features come from demand.backtest.build_features and
are all known at the forecast origin (00:00) for a 24-hour horizon.

Usage:
    uv run python -m demand.lgbm        # default settings, June backtest, MLflow
"""

import argparse
import logging
import sys

import lightgbm as lgb
import mlflow
import pandas as pd

from demand.backtest import FEATURES, FOLD_STARTS, build_features, fold_windows, in_window
from demand.data import load_demand
from demand.evaluate import log_method, save_predictions, setup_mlflow, write_report

logger = logging.getLogger(__name__)

DEFAULT_PARAMS = {"objective": "regression", "random_state": 42, "verbose": -1}


def training_rows(feats: pd.DataFrame, before: pd.Timestamp) -> pd.DataFrame:
    """Rows strictly before `before` that have at least one week of history."""
    return feats[(feats["hour_ts"] < before) & feats["lag_168"].notna()]


def fit(feats: pd.DataFrame, before: pd.Timestamp, params: dict) -> lgb.LGBMRegressor:
    train = training_rows(feats, before)
    model = lgb.LGBMRegressor(**params)
    model.fit(train[FEATURES], train["y"], categorical_feature=["zone_id"])
    return model


def predict(model: lgb.LGBMRegressor, rows: pd.DataFrame) -> pd.Series:
    return pd.Series(model.predict(rows[FEATURES]), index=rows.index).clip(lower=0)


def backtest(feats: pd.DataFrame, params: dict, starts=FOLD_STARTS,
             days: int = 7) -> tuple[pd.DataFrame, list]:
    """Refit at each fold start, forecast that fold's days. Returns (predictions, models)."""
    parts, models = [], []
    for fold, (start, end) in enumerate(fold_windows(starts, days)):
        model = fit(feats, start, params)
        rows = feats[in_window(feats, start, end)]
        parts.append(rows[["zone_id", "hour_ts", "y"]].assign(fold=fold,
                                                              yhat=predict(model, rows)))
        models.append(model)
    preds = pd.concat(parts, ignore_index=True)
    preds["zone_id"] = preds["zone_id"].astype(int)
    return preds, models


def run(method: str, params: dict) -> pd.DataFrame:
    demand = load_demand()
    feats = build_features(demand)
    preds, models = backtest(feats, params)
    save_predictions(method, preds)
    scores = log_method(method, preds, demand,
                        {f"lgbm__{k}": v for k, v in params.items()})
    # attach the last fold's model to the same MLflow run
    run_id = mlflow.search_runs(experiment_names=["taxi_demand_forecast"],
                                filter_string=f"tags.mlflow.runName = '{method}'",
                                order_by=["start_time DESC"], max_results=1)["run_id"][0]
    with mlflow.start_run(run_id=run_id):
        mlflow.lightgbm.log_model(models[-1].booster_, name="model")
    logger.info("%s: MAE %.2f  WAPE %.3f  MASE %.3f", method, scores["MAE"].mean(),
                scores["WAPE"].mean(), scores["MASE"].mean())
    return scores


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description="Global LightGBM backtest.").parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    for noisy in ("mlflow", "alembic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    setup_mlflow()
    run("lightgbm_default", DEFAULT_PARAMS)
    write_report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
