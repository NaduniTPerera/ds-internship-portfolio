"""Prepare monitoring data for the late-delivery model (Day 7 Task 7, step 1 of 2).

Runs in the project environment. Writes, for the isolated Evidently step
(monitoring/drift_report.py):
  data/processed/monitoring/reference.parquet  training data (2016-09 .. 2017-12)
  data/processed/monitoring/current.parquet    the "new" months (2018-05 .. 2018-08)
  data/processed/monitoring/performance.json   feature lists, validation baseline and
                                               per-month performance (labels have arrived)
Both parquet files hold the model's 25 features, its predicted probability (the
champion, loaded from the MLflow server) and the label.

Usage:
    uv run python -m serving.monitor_prep
"""

import argparse
import json
import logging
import os
import sys

import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.metrics import average_precision_score, roc_auc_score

from delivery_model.features import CATEGORICAL_FEATURES, FEATURES, load_features
from delivery_model.pipeline import to_xy
from delivery_model.split import VAL_START
from ds_intern.config import PROCESSED_DATA_DIR
from serving.model import load_from_registry

logger = logging.getLogger(__name__)

OUT_DIR = PROCESSED_DATA_DIR / "monitoring"
NEW_MONTHS_START = pd.Timestamp("2018-05-01")


def with_predictions(df: pd.DataFrame, bundle) -> pd.DataFrame:
    X, y = to_xy(df)
    out = X.copy()
    out["prediction"] = bundle.predict_proba(X)
    out["is_late"] = y.to_numpy()
    out["month"] = df["prediction_ts"].dt.strftime("%Y-%m").to_numpy()
    return out


def performance(df: pd.DataFrame) -> dict:
    return {"orders": len(df), "late_rate": float(df["is_late"].mean()),
            "mean_prediction": float(df["prediction"].mean()),
            "pr_auc": float(average_precision_score(df["is_late"], df["prediction"])),
            "roc_auc": float(roc_auc_score(df["is_late"], df["prediction"]))}


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description="Prepare monitoring data.").parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    logging.getLogger("mlflow").setLevel(logging.WARNING)
    uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001")
    bundle = load_from_registry(os.getenv("MODEL_NAME", "late_delivery_model"),
                                os.getenv("MODEL_ALIAS", "champion"), uri)
    run_metrics = MlflowClient().get_run(bundle.run_id).data.metrics

    feats = load_features()
    reference = with_predictions(feats[feats["prediction_ts"] < VAL_START], bundle)
    current = with_predictions(feats[feats["prediction_ts"] >= NEW_MONTHS_START], bundle)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    reference.to_parquet(OUT_DIR / "reference.parquet", index=False)
    current.to_parquet(OUT_DIR / "current.parquet", index=False)
    summary = {
        "model": {"name": bundle.name, "version": bundle.version, "threshold": bundle.threshold},
        "numerical_features": [f for f in FEATURES if f not in CATEGORICAL_FEATURES],
        "categorical_features": CATEGORICAL_FEATURES,
        "baseline": {"source": "validation (Jan-Apr 2018), from the training run",
                     "pr_auc": run_metrics.get("val_pr_auc"),
                     "roc_auc": run_metrics.get("val_roc_auc"),
                     "late_rate": float(feats.loc[(feats["prediction_ts"] >= VAL_START)
                                                  & (feats["prediction_ts"] < NEW_MONTHS_START),
                                                  "is_late"].mean())},
        "reference": performance(reference),
        "current_all": performance(current),
        "current_by_month": {m: performance(g) for m, g in current.groupby("month")},
    }
    (OUT_DIR / "performance.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("reference %d rows, current %d rows; baseline PR-AUC %.3f; months %s",
                len(reference), len(current), summary["baseline"]["pr_auc"],
                {m: round(p["pr_auc"], 3) for m, p in summary["current_by_month"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
