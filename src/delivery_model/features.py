"""Feature engineering for the late-delivery model (Day 4 Task 2).

Every feature is something known at the prediction moment (order approval).
The model may only use the columns in FEATURES; LEAKAGE lists columns that
must never be used, and a test checks the two lists never overlap.

Usage:
    uv run python -m delivery_model.features
    -> data/processed/model_features.parquet, reports/day4/features.md
"""

import argparse
import logging
import sys

import numpy as np
import pandas as pd

from ds_intern import db
from ds_intern.config import PROCESSED_DATA_DIR, PROJECT_ROOT
from olist.load import DBNAME
from olist.order_table import query_df
from quality.profile import profile_dataframe, to_markdown

logger = logging.getLogger(__name__)

BASE_SQL = PROJECT_ROOT / "sql" / "olist" / "003_model_base.sql"
FEATURES_PATH = PROCESSED_DATA_DIR / "model_features.parquet"
REPORT_PATH = PROJECT_ROOT / "reports" / "day4" / "features.md"

TARGET = "is_late"
TIME_COLUMN = "prediction_ts"
SMOOTHING = 10          # pseudo-orders that pull a seller's rate toward the overall rate

NUMERIC_FEATURES = [
    "distance_km", "promised_days", "freight_price_ratio", "price", "freight",
    "weight_g", "volume_cm3", "n_items", "n_products", "n_sellers",
    "seller_hist_orders", "seller_hist_late_rate", "purchase_hour",
]
CATEGORICAL_FEATURES = [
    "category", "seller_state", "customer_state", "purchase_weekday", "purchase_month",
]
BINARY_FEATURES = ["same_state", "seller_is_new", "distance_missing"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES

# Known only after the prediction moment: never a model input.
LEAKAGE = [
    "delivered_ts", "days_late", "delivery_days", "is_late", "review_score",
    "order_delivered_carrier_date", "order_status",
]

EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1, lng1, lat2, lng2):
    """Great-circle distance in km between points given in degrees (vectorised)."""
    lat1, lng1, lat2, lng2 = (np.radians(np.asarray(v, dtype=float))
                              for v in (lat1, lng1, lat2, lng2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2)
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def seller_history(orders: pd.DataFrame, smoothing: float = SMOOTHING) -> pd.DataFrame:
    """Point-in-time seller late rate for every order.

    For each order, counts the seller's orders whose DELIVERY happened strictly
    before this order's prediction time (only those outcomes are known then).
    The rate is smoothed toward the overall late rate of all deliveries known at
    that moment: (late + k * prior) / (n + k).

    orders needs: order_id, seller_id, prediction_ts, delivered_ts, is_late.
    Returns: order_id, seller_hist_orders, seller_hist_late_rate, seller_is_new.
    """
    deliveries = orders[["seller_id", "delivered_ts", "is_late"]].sort_values("delivered_ts")
    deliveries = deliveries.assign(
        seller_done=deliveries.groupby("seller_id").cumcount() + 1,
        seller_late=deliveries.groupby("seller_id")["is_late"].cumsum(),
        all_done=np.arange(1, len(deliveries) + 1),
        all_late=deliveries["is_late"].cumsum(),
    )
    queries = orders[["order_id", "seller_id", "prediction_ts"]].sort_values("prediction_ts")

    # seller's running totals at the last delivery strictly before prediction_ts
    by_seller = pd.merge_asof(
        queries, deliveries[["seller_id", "delivered_ts", "seller_done", "seller_late"]],
        left_on="prediction_ts", right_on="delivered_ts", by="seller_id",
        direction="backward", allow_exact_matches=False)
    # overall running totals (for the prior) at the same moment
    overall = pd.merge_asof(
        queries[["order_id", "prediction_ts"]],
        deliveries[["delivered_ts", "all_done", "all_late"]],
        left_on="prediction_ts", right_on="delivered_ts",
        direction="backward", allow_exact_matches=False)

    n = by_seller["seller_done"].fillna(0).to_numpy()
    late = by_seller["seller_late"].fillna(0).to_numpy()
    all_done = overall["all_done"].fillna(0).to_numpy()
    prior = np.where(all_done > 0, overall["all_late"].fillna(0).to_numpy()
                     / np.maximum(all_done, 1), 0.0)
    return pd.DataFrame({
        "order_id": by_seller["order_id"].to_numpy(),
        "seller_hist_orders": n,
        "seller_hist_late_rate": (late + smoothing * prior) / (n + smoothing),
        "seller_is_new": (n == 0).astype(int),
    })


def build_features(base: pd.DataFrame) -> pd.DataFrame:
    """Add all engineered features to the base facts (one row per order)."""
    df = base.copy()
    for col in ["purchase_ts", "prediction_ts", "estimated_date", "delivered_ts"]:
        df[col] = pd.to_datetime(df[col])
    df["is_late"] = df["is_late"].astype(int)

    df["distance_km"] = haversine_km(df["seller_lat"], df["seller_lng"],
                                     df["customer_lat"], df["customer_lng"])
    df["distance_missing"] = df["distance_km"].isna().astype(int)
    df["promised_days"] = (df["estimated_date"] - df["prediction_ts"]).dt.total_seconds() / 86400
    df["freight_price_ratio"] = df["freight"] / df["price"]
    df["same_state"] = (df["seller_state"] == df["customer_state"]).astype(int)
    df["purchase_hour"] = df["purchase_ts"].dt.hour
    df["purchase_weekday"] = df["purchase_ts"].dt.day_name().str[:3]
    df["purchase_month"] = df["purchase_ts"].dt.month.astype(str).str.zfill(2)

    history = seller_history(df[["order_id", "seller_id", "prediction_ts",
                                 "delivered_ts", "is_late"]])
    df = df.merge(history, on="order_id", how="left", validate="one_to_one")
    return df.sort_values([TIME_COLUMN, "order_id"]).reset_index(drop=True)


def load_base() -> pd.DataFrame:
    with db.connect(DBNAME) as conn:
        return query_df(conn, BASE_SQL.read_text(encoding="utf-8"))


def load_features() -> pd.DataFrame:
    """The feature table (from the Parquet cache, built if missing)."""
    if not FEATURES_PATH.exists():
        save(build_features(load_base()))
    return pd.read_parquet(FEATURES_PATH)


def save(df: pd.DataFrame) -> None:
    keep = ["order_id", "seller_id", "purchase_ts", TIME_COLUMN, TARGET, *FEATURES]
    FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    df[keep].to_parquet(FEATURES_PATH, index=False)
    logger.info("Saved %s (%d rows, %d features)", FEATURES_PATH, len(df), len(FEATURES))


def write_report(df: pd.DataFrame) -> None:
    by_hist = df.groupby(pd.cut(df["seller_hist_late_rate"], [0, 0.04, 0.07, 0.1, 0.2, 1],
                                include_lowest=True),
                         observed=True)["is_late"].agg(["size", "mean"])
    lines = [
        "# Day 4 - Features",
        "",
        f"{len(df):,} delivered orders, {len(FEATURES)} features, target `{TARGET}` "
        f"({df[TARGET].mean():.1%} late). Code: `src/delivery_model/features.py`, "
        "`sql/olist/003_model_base.sql`.",
        "",
        "| Feature | Type | Definition |",
        "|---|---|---|",
        "| `distance_km` | numeric | Haversine distance between seller and customer zip "
        "centroids (geolocation points outside Brazil removed) |",
        "| `distance_missing` | binary | 1 if a zip has no coordinates "
        f"({df['distance_missing'].mean():.2%} of orders) |",
        "| `promised_days` | numeric | Estimated delivery date - approval time, in days |",
        "| `freight_price_ratio` | numeric | Freight / price of the order |",
        "| `price`, `freight` | numeric | Order totals (BRL) |",
        "| `weight_g`, `volume_cm3` | numeric | Sum over the order's items (product "
        "dimensions) |",
        "| `n_items`, `n_products`, `n_sellers` | numeric | Size of the order |",
        "| `seller_hist_orders` | numeric | Seller's orders delivered *before* this "
        "approval |",
        f"| `seller_hist_late_rate` | numeric | Late rate of those orders, smoothed toward "
        f"the overall known late rate with {SMOOTHING} pseudo-orders |",
        "| `seller_is_new` | binary | 1 if the seller has no delivered history yet "
        f"({df['seller_is_new'].mean():.1%} of orders) |",
        "| `same_state` | binary | Seller and customer in the same state |",
        "| `purchase_hour` | numeric | Hour of purchase (0-23) |",
        "| `purchase_weekday`, `purchase_month` | categorical | Day of week, month |",
        "| `category` | categorical | Category of the most expensive item (English) |",
        "| `seller_state`, `customer_state` | categorical | States |",
        "",
        "## Why the seller history is computed point-in-time",
        "",
        "A seller's late rate over the *whole* dataset would include orders delivered after "
        "the order being predicted, which is information from the future. The model would "
        "look better in testing than it can ever be in production. Here, each order only "
        "sees the seller's orders whose **delivery date is before the order's approval "
        "time**. Orders that were bought earlier but still in transit are excluded too, "
        "because their outcome was not known yet.",
        "",
        "Sanity check: does the point-in-time seller history relate to lateness?",
        "",
        "| Seller historical late rate | Orders | Actual late rate |",
        "|---|---:|---:|",
        *[f"| {row.Index} | {row.size:,} | {row.mean:.1%} |" for row in by_hist.itertuples()],
        "",
        "The relationship is real but weak (about 6% to 8%). Lateness depends strongly on "
        "*when* an order is placed (the late rate ranged from 1% to 19% per month), and those "
        "surges hit all sellers at once. The model shows how much the feature adds.",
        "",
        f"Note: {int((df['promised_days'] < 0).sum())} orders have negative `promised_days` "
        "(approved after their estimated date had already passed). This is real information at "
        "approval time, so they are kept.",
        "",
        to_markdown(profile_dataframe(df[FEATURES]), "Feature profile (Day 2 profiler)"),
    ]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote %s", REPORT_PATH)


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description="Build model features.").parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    df = build_features(load_base())
    save(df)
    write_report(df)
    return 0


if __name__ == "__main__":
    sys.exit(main())
