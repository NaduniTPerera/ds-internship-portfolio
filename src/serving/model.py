"""Load the model from the MLflow Model Registry by alias (never from a file path)."""

from dataclasses import dataclass, field
from datetime import UTC, datetime

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

DEFAULT_THRESHOLD = 0.5


@dataclass
class ModelBundle:
    model: object                      # anything with predict_proba(DataFrame)
    name: str
    alias: str
    version: str
    run_id: str
    threshold: float
    loaded_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def predict_proba(self, features: pd.DataFrame) -> list[float]:
        return [float(p) for p in self.model.predict_proba(features)[:, 1]]


def load_from_registry(name: str, alias: str, tracking_uri: str) -> ModelBundle:
    """models:/<name>@<alias>; the decision threshold comes from the training run."""
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    version = client.get_model_version_by_alias(name, alias)
    model = mlflow.sklearn.load_model(f"models:/{name}@{alias}")
    run = client.get_run(version.run_id)
    threshold = run.data.metrics.get("val_threshold", DEFAULT_THRESHOLD)
    return ModelBundle(model=model, name=name, alias=alias, version=str(version.version),
                       run_id=version.run_id, threshold=float(threshold))
