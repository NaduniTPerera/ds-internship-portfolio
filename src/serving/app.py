"""Late-delivery risk API (Day 7 Task 1).

    GET  /health        liveness + whether the model and feature snapshot are loaded
    GET  /model-info    registry name / alias / version, threshold, features
    POST /predict       one order
    POST /predict/batch up to 1000 orders

The model is loaded from the MLflow Model Registry by alias (models:/<name>@<alias>).
Every prediction is logged to Postgres (predictions_log) after the response is sent.

Run locally:
    uv run uvicorn serving.app:app --port 8000
Configuration (environment variables): MLFLOW_TRACKING_URI, MODEL_NAME, MODEL_ALIAS,
OLIST_DB, SNAPSHOT_AS_OF, plus the POSTGRES_* settings from .env.
"""

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass

from anyio import to_thread
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request

from delivery_model.features import FEATURES
from serving.features import FeatureSnapshot, order_features, to_frame
from serving.model import ModelBundle, load_from_registry
from serving.schemas import (
    BatchIn,
    BatchResponse,
    Health,
    ModelInfo,
    OrderIn,
    PredictionOut,
    PredictResponse,
)
from serving.store import LogRecord, PostgresPredictionLogger, PredictionLogger, load_snapshot

logger = logging.getLogger("serving")


@dataclass
class Services:
    bundle: ModelBundle
    snapshot: FeatureSnapshot
    prediction_logger: PredictionLogger


def services_from_env() -> Services:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    name = os.getenv("MODEL_NAME", "late_delivery_model")
    alias = os.getenv("MODEL_ALIAS", "champion")
    uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001")
    dbname = os.getenv("OLIST_DB", "olist")
    bundle = load_from_registry(name, alias, uri)
    snapshot = load_snapshot(dbname, os.getenv("SNAPSHOT_AS_OF", "2018-05-01"))
    logger.info("Loaded %s@%s (version %s); feature snapshot as of %s", name, alias,
                bundle.version, snapshot.as_of)
    return Services(bundle, snapshot, PostgresPredictionLogger(dbname))


def create_app(services: Services | None = None) -> FastAPI:
    """services=None loads everything from the environment at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Sync endpoints run in a thread pool (40 threads by default). Predictions are
        # CPU-bound and Python runs one thread at a time per process, so 40 threads only
        # fight each other and starve the event loop (uvicorn then kills the worker as
        # unresponsive). A few threads per worker; extra requests wait their turn.
        to_thread.current_default_thread_limiter().total_tokens = int(
            os.getenv("PREDICT_THREADS", "4"))
        app.state.services = services or services_from_env()
        yield

    app = FastAPI(title="Late-delivery risk API", version="1.0.0", lifespan=lifespan)

    def svc(request: Request) -> Services:
        s = getattr(request.app.state, "services", None)
        if s is None:
            raise HTTPException(status_code=503, detail="model not loaded")
        return s

    def score(s: Services, orders: list[OrderIn], request_id: str,
              background: BackgroundTasks) -> list[PredictionOut]:
        started = time.perf_counter()
        feats = [order_features(o.model_dump(), s.snapshot) for o in orders]
        probs = s.bundle.predict_proba(to_frame(feats))
        latency_ms = (time.perf_counter() - started) * 1000
        b = s.bundle
        out = [PredictionOut(order_id=o.order_id, late_probability=p, high_risk=p >= b.threshold)
               for o, p in zip(orders, probs, strict=True)]
        per_order_ms = latency_ms / len(orders)
        records = [LogRecord(request_id, o.order_id, b.name, b.version, f, p.late_probability,
                             p.high_risk, b.threshold, per_order_ms, s.snapshot.as_of)
                   for o, f, p in zip(orders, feats, out, strict=True)]
        background.add_task(s.prediction_logger.write, records)
        return out

    @app.get("/health", response_model=Health)
    def health(request: Request) -> Health:
        s = getattr(request.app.state, "services", None)
        return Health(status="ok" if s else "starting", model_loaded=s is not None,
                      model_version=s.bundle.version if s else None,
                      feature_snapshot_as_of=s.snapshot.as_of if s else None)

    @app.get("/model-info", response_model=ModelInfo)
    def model_info(request: Request) -> ModelInfo:
        s = svc(request)
        b = s.bundle
        return ModelInfo(model_name=b.name, model_alias=b.alias, model_version=b.version,
                         run_id=b.run_id, threshold=b.threshold, features=FEATURES,
                         loaded_at=b.loaded_at, feature_snapshot_as_of=s.snapshot.as_of)

    @app.post("/predict", response_model=PredictResponse)
    def predict(order: OrderIn, request: Request, background: BackgroundTasks,
                x_request_id: str | None = Header(default=None)) -> PredictResponse:
        s = svc(request)
        request_id = x_request_id or str(uuid.uuid4())
        p = score(s, [order], request_id, background)[0]
        return PredictResponse(**p.model_dump(), request_id=request_id,
                               model_name=s.bundle.name, model_version=s.bundle.version,
                               threshold=s.bundle.threshold)

    @app.post("/predict/batch", response_model=BatchResponse)
    def predict_batch(batch: BatchIn, request: Request, background: BackgroundTasks,
                      x_request_id: str | None = Header(default=None)) -> BatchResponse:
        s = svc(request)
        request_id = x_request_id or str(uuid.uuid4())
        return BatchResponse(request_id=request_id, model_name=s.bundle.name,
                             model_version=s.bundle.version, threshold=s.bundle.threshold,
                             predictions=score(s, batch.orders, request_id, background))

    return app


# Creating the app is cheap: the model and snapshot load only when the server starts.
app = create_app()
