"""Hourly demand data for the 20 busiest zones (Day 5).

The series is built in SQL (sql/005_zone_hourly_demand.sql) with a full hour
grid, then cached as Parquet for fast reuse.

Usage:
    uv run python -m demand.data      # rebuild the SQL table + Parquet cache
"""

import argparse
import logging
import sys

import holidays
import pandas as pd

from ds_intern import db
from ds_intern.config import PROCESSED_DATA_DIR, PROJECT_ROOT
from olist.order_table import query_df

logger = logging.getLogger(__name__)

BUILD_SQL = PROJECT_ROOT / "sql" / "005_zone_hourly_demand.sql"
PARQUET_PATH = PROCESSED_DATA_DIR / "zone_hourly_demand.parquet"
EXAMPLE_ZONES = {161: "Midtown Center", 132: "JFK Airport", 79: "East Village"}


def us_holidays(start: str = "2023-12-01", end: str = "2024-12-31") -> set:
    """US federal holiday dates (known in advance, so safe as a forecast feature)."""
    years = range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1)
    return {pd.Timestamp(d) for d in holidays.US(years=years)}


def build() -> pd.DataFrame:
    with db.connect() as conn:
        db.run_sql_file(conn, BUILD_SQL)
        df = query_df(conn, "SELECT zone_id, zone, borough, hour_ts, pickups "
                            "FROM zone_hourly_demand ORDER BY zone_id, hour_ts")
    df["hour_ts"] = pd.to_datetime(df["hour_ts"])
    df["pickups"] = df["pickups"].astype(float)
    return df


def load_demand() -> pd.DataFrame:
    """zone_id, zone, borough, hour_ts, pickups (from the Parquet cache, built if missing)."""
    if not PARQUET_PATH.exists():
        save(build())
    return pd.read_parquet(PARQUET_PATH)


def save(df: pd.DataFrame) -> None:
    PARQUET_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PARQUET_PATH, index=False)
    logger.info("Saved %s (%d rows)", PARQUET_PATH, len(df))


def check_grid(df: pd.DataFrame) -> None:
    """Every zone must have every hour exactly once (zeros present, nothing missing)."""
    hours = pd.date_range(df["hour_ts"].min(), df["hour_ts"].max(), freq="h")
    per_zone = df.groupby("zone_id")["hour_ts"].agg(["count", "nunique"])
    if not ((per_zone["count"] == len(hours)) & (per_zone["nunique"] == len(hours))).all():
        raise ValueError("hour grid is incomplete or has duplicates")


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description="Build the hourly demand series.").parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    df = build()
    check_grid(df)
    save(df)
    return 0


if __name__ == "__main__":
    sys.exit(main())
