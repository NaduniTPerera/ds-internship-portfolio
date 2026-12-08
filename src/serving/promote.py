"""Promote the champion model from the local Day 4 registry to the MLflow server (Day 7).

The Day 4 registry (sqlite:///mlflow.db) stores artifacts under Windows paths, which a
container cannot read. In production, models live on a tracking server. This script
copies `late_delivery_model@champion` to the server's registry, with the training
metrics needed at serving time (val_threshold), and points the server's 'champion'
alias at it. Run it whenever a new champion is chosen.

Usage:
    uv run python -m serving.promote                       # to http://localhost:5001
    uv run python -m serving.promote --target http://host:5000
"""

import argparse
import logging
import sys

import mlflow
import skops.io as skops_io
from mlflow.tracking import MlflowClient

from delivery_model.train import REGISTERED_NAME
from delivery_model.train import TRACKING_URI as LOCAL_URI

logger = logging.getLogger(__name__)

EXPERIMENT = "late_delivery_serving"
COPIED_METRICS = ("val_threshold", "val_roc_auc", "val_pr_auc", "val_cost",
                  "test_roc_auc", "test_pr_auc", "test_cost")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Promote the champion to an MLflow server.")
    parser.add_argument("--target", default="http://localhost:5001")
    parser.add_argument("--alias", default="champion")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s - %(message)s")

    # 1. read the champion from the local registry
    mlflow.set_tracking_uri(LOCAL_URI)
    local = MlflowClient()
    src = local.get_model_version_by_alias(REGISTERED_NAME, args.alias)
    src_run = local.get_run(src.run_id)
    model = mlflow.sklearn.load_model(f"models:/{REGISTERED_NAME}@{args.alias}")
    signature = mlflow.models.get_model_info(
        f"models:/{REGISTERED_NAME}@{args.alias}").signature

    # 2. log it to the server and register it
    mlflow.set_tracking_uri(args.target)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"promote_v{src.version}") as run:
        mlflow.log_params({k: v for k, v in src_run.data.params.items()})
        mlflow.log_metrics({k: src_run.data.metrics[k] for k in COPIED_METRICS
                            if k in src_run.data.metrics})
        mlflow.set_tags({"source_registry": LOCAL_URI, "source_version": src.version,
                         "source_run_id": src.run_id,
                         "source_run_name": src_run.data.tags.get("mlflow.runName", "")})
        trusted = skops_io.get_untrusted_types(data=skops_io.dumps(model))
        info = mlflow.sklearn.log_model(model, name="model", signature=signature,
                                        skops_trusted_types=trusted,
                                        registered_model_name=REGISTERED_NAME)
    version = info.registered_model_version
    MlflowClient().set_registered_model_alias(REGISTERED_NAME, args.alias, version)
    logger.info("Promoted local %s v%s (%s) -> %s version %s @%s (run %s)", REGISTERED_NAME,
                src.version, src_run.data.tags.get("mlflow.runName"), args.target, version,
                args.alias, run.info.run_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
