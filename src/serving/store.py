"""Postgres access for serving: the feature snapshot and the prediction log."""

import json
import logging
from dataclasses import dataclass
from typing import Protocol

import pandas as pd
from psycopg.types.json import Jsonb

from ds_intern import db
from ds_intern.config import PROJECT_ROOT
from olist.order_table import query_df
from serving.features import FeatureSnapshot, build_snapshot

logger = logging.getLogger(__name__)

HISTORY_SQL = PROJECT_ROOT / "sql" / "olist" / "003_model_base.sql"
GEO_SQL = PROJECT_ROOT / "sql" / "serving" / "001_geo_centroids.sql"
LOG_DDL = PROJECT_ROOT / "sql" / "serving" / "002_predictions_log.sql"
NEW_ORDERS_SQL = PROJECT_ROOT / "sql" / "serving" / "003_new_orders.sql"


def load_new_orders(dbname: str, start, end) -> pd.DataFrame:
    """Raw orders approved in [start, end) - what a production system would receive."""
    with db.connect(dbname) as conn:
        cur = conn.execute(NEW_ORDERS_SQL.read_text(encoding="utf-8"),
                           {"start": pd.Timestamp(start).to_pydatetime(),
                            "end": pd.Timestamp(end).to_pydatetime()})
        return pd.DataFrame(cur.fetchall(), columns=[c.name for c in cur.description])


def order_payloads(orders: pd.DataFrame) -> list[dict]:
    """DataFrame rows -> JSON-ready request bodies for the API."""
    payloads = []
    for row in orders.to_dict("records"):
        body = {k: (None if pd.isna(v) else v) for k, v in row.items()}
        for key in ("purchase_ts", "approved_ts"):
            body[key] = pd.Timestamp(body[key]).isoformat() if body[key] is not None else None
        body["estimated_delivery_date"] = str(body["estimated_delivery_date"])
        payloads.append(body)
    return payloads


def load_snapshot(dbname: str, as_of) -> FeatureSnapshot:
    """Build the feature snapshot from the olist database as of `as_of`."""
    with db.connect(dbname) as conn:
        history = query_df(conn, HISTORY_SQL.read_text(encoding="utf-8"))
        geo = query_df(conn, GEO_SQL.read_text(encoding="utf-8"))
    zips = {z: (float(lat), float(lng)) for z, lat, lng in geo.itertuples(index=False)}
    return build_snapshot(history, zips, pd.Timestamp(as_of))


@dataclass
class LogRecord:
    request_id: str
    order_id: str | None
    model_name: str
    model_version: str
    features: dict
    late_probability: float
    high_risk: bool
    threshold: float
    latency_ms: float
    snapshot_as_of: pd.Timestamp


class PredictionLogger(Protocol):
    def write(self, records: list[LogRecord]) -> None: ...


class PostgresPredictionLogger:
    """Writes prediction records to predictions_log (created if missing)."""

    def __init__(self, dbname: str):
        self.dbname = dbname
        with db.connect(dbname) as conn:
            db.run_sql_file(conn, LOG_DDL)

    def write(self, records: list[LogRecord]) -> None:
        rows = [(r.request_id, r.order_id, r.model_name, r.model_version,
                 Jsonb(json.loads(json.dumps(r.features, default=str))), r.late_probability,
                 r.high_risk, r.threshold, r.latency_ms, r.snapshot_as_of.to_pydatetime())
                for r in records]
        try:
            with db.connect(self.dbname) as conn, conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO predictions_log (request_id, order_id, model_name, "
                    "model_version, features, late_probability, high_risk, threshold, "
                    "latency_ms, snapshot_as_of) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                    rows)
        except Exception:                           # never fail a prediction because of logging
            logger.exception("could not write %d prediction log rows", len(rows))


class MemoryPredictionLogger:
    """For tests and local runs without a database."""

    def __init__(self):
        self.records: list[LogRecord] = []

    def write(self, records: list[LogRecord]) -> None:
        self.records.extend(records)
