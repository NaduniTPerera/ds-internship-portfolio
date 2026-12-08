"""Daily batch scoring job (Day 7 Task 6).

Scores the orders approved YESTERDAY (relative to --run-date) and writes them to
batch_predictions; one audit row per run goes to batch_runs. Re-running a day replaces
it (delete + insert in one transaction). Steps that can fail temporarily (MLflow
server, database) are retried with exponential back-off.

Features use the SAME code as the API (serving.features.order_features), with history
known at 00:00 of the scored day.

Usage:
    uv run python -m serving.batch                          # yesterday
    uv run python -m serving.batch --run-date 2018-06-15    # scores 2018-06-14
    uv run python -m serving.batch --backfill 2018-05-01 2018-08-31

Schedule (cron, every day at 02:00):
    0 2 * * *  cd /opt/ds_intern && uv run python -m serving.batch >> batch.log 2>&1
Windows Task Scheduler:
    schtasks /create /tn late_delivery_batch /sc daily /st 02:00 ^
      /tr "cmd /c cd /d D:\\DS_Intern && uv run python -m serving.batch"
Exit code 1 if any day still fails after the retries, so the scheduler can alert.
"""

import argparse
import logging
import os
import sys
import time
import uuid
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta

import pandas as pd

from ds_intern import db
from ds_intern.config import PROJECT_ROOT
from olist.order_table import query_df
from serving.features import FeatureSnapshot, build_snapshot, order_features, to_frame
from serving.model import ModelBundle, load_from_registry
from serving.store import GEO_SQL, HISTORY_SQL, load_new_orders

logger = logging.getLogger("serving.batch")

DDL = PROJECT_ROOT / "sql" / "serving" / "004_batch_predictions.sql"


def with_retries[T](fn: Callable[[], T], what: str, attempts: int = 3,
                    base_delay: float = 2.0, sleep: Callable[[float], None] = time.sleep) -> T:
    """Call fn(); on failure wait base_delay * 2**k seconds and try again."""
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            if attempt == attempts:
                logger.error("%s failed after %d attempts: %s", what, attempts, exc)
                raise
            delay = base_delay * 2 ** (attempt - 1)
            logger.warning("%s failed (attempt %d/%d): %s - retrying in %.0f s", what,
                           attempt, attempts, exc, delay)
            sleep(delay)
    raise AssertionError("unreachable")


def score_orders(orders: pd.DataFrame, snapshot: FeatureSnapshot,
                 bundle: ModelBundle) -> pd.DataFrame:
    """Pure scoring step (no I/O): raw orders -> probabilities and high-risk flags."""
    if orders.empty:
        return pd.DataFrame(columns=["order_id", "late_probability", "high_risk"])
    feats = [order_features(row, snapshot) for row in orders.to_dict("records")]
    probs = bundle.predict_proba(to_frame(feats))
    return pd.DataFrame({"order_id": orders["order_id"].to_numpy(), "late_probability": probs,
                         "high_risk": [p >= bundle.threshold for p in probs]})


def write_day(dbname: str, day: date, scored: pd.DataFrame, bundle: ModelBundle,
              snapshot: FeatureSnapshot, run_id: str) -> None:
    rows = [(day, r.order_id, float(r.late_probability), bool(r.high_risk), bundle.threshold,
             bundle.version, snapshot.as_of.to_pydatetime(), run_id)
            for r in scored.itertuples(index=False)]
    with db.connect(dbname) as conn, conn.transaction(), conn.cursor() as cur:
        cur.execute("DELETE FROM batch_predictions WHERE scored_date = %s", (day,))
        cur.executemany(
            "INSERT INTO batch_predictions (scored_date, order_id, late_probability, high_risk, "
            "threshold, model_version, snapshot_as_of, run_id) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s)", rows)


def write_audit(dbname: str, run: dict) -> None:
    with db.connect(dbname) as conn:
        conn.execute(
            "INSERT INTO batch_runs (run_id, scored_date, status, orders, high_risk, attempts, "
            "seconds, error, started_at) VALUES (%(run_id)s, %(scored_date)s, %(status)s, "
            "%(orders)s, %(high_risk)s, %(attempts)s, %(seconds)s, %(error)s, %(started_at)s)",
            run)


def run_days(days: list[date], dbname: str, tracking_uri: str, name: str, alias: str) -> int:
    """Score each day; returns the number of days that failed."""
    with db.connect(dbname) as conn:
        db.run_sql_file(conn, DDL)
    bundle = with_retries(lambda: load_from_registry(name, alias, tracking_uri), "load model")

    def load_history():
        with db.connect(dbname) as conn:
            return (query_df(conn, HISTORY_SQL.read_text(encoding="utf-8")),
                    query_df(conn, GEO_SQL.read_text(encoding="utf-8")))
    history, geo = with_retries(load_history, "load history")
    zips = {z: (float(lat), float(lng)) for z, lat, lng in geo.itertuples(index=False)}

    failed = 0
    for day in days:
        run = {"run_id": str(uuid.uuid4()), "scored_date": day, "status": "failed",
               "orders": None, "high_risk": None, "attempts": 1, "seconds": None,
               "error": None, "started_at": datetime.now(UTC)}
        started = time.perf_counter()
        try:
            snapshot = build_snapshot(history, zips, pd.Timestamp(day))
            orders = with_retries(lambda d=day: load_new_orders(dbname, d, d + timedelta(days=1)),
                                  f"load orders {day}")
            scored = score_orders(orders, snapshot, bundle)
            with_retries(lambda d=day, sc=scored, sn=snapshot, rid=run["run_id"]:
                         write_day(dbname, d, sc, bundle, sn, rid), f"write {day}")
            run.update(status="success", orders=len(scored),
                       high_risk=int(scored["high_risk"].sum()))
            logger.info("%s: scored %d orders, %d high risk (model v%s)", day, len(scored),
                        run["high_risk"], bundle.version)
        except Exception as exc:
            failed += 1
            run["error"] = str(exc)[:500]
            logger.exception("%s: batch scoring failed", day)
        run["seconds"] = time.perf_counter() - started
        with_retries(lambda r=run: write_audit(dbname, r), f"audit {day}")
    return failed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score yesterday's orders.")
    parser.add_argument("--run-date", type=date.fromisoformat, default=date.today(),
                        help="the job's 'today'; scores the day before (default: today)")
    parser.add_argument("--backfill", nargs=2, type=date.fromisoformat, metavar=("FIRST", "LAST"),
                        help="score every day from FIRST to LAST (inclusive) instead")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    for noisy in ("mlflow", "alembic", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if args.backfill:
        first, last = args.backfill
        days = [first + timedelta(days=i) for i in range((last - first).days + 1)]
    else:
        days = [args.run_date - timedelta(days=1)]
    failed = run_days(days, os.getenv("OLIST_DB", "olist"),
                      os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001"),
                      os.getenv("MODEL_NAME", "late_delivery_model"),
                      os.getenv("MODEL_ALIAS", "champion"))
    logger.info("Done: %d day(s), %d failed", len(days), failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
