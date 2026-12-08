"""Online features for the late-delivery model (Day 7).

At prediction time the caller only knows the raw order (states, zips, price, dates, ...).
History-based features come from a FeatureSnapshot: small lookup tables summarising
all deliveries completed before `as_of`. A request then needs only dictionary lookups.

The formulas and smoothing constants are imported from the Day 4 training code
(delivery_model.features), so training and serving use the same definitions.
tests/test_serving_features.py checks that, at the same moment, online features equal
the offline training features (no training-serving skew).
"""

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd

from delivery_model.features import (
    CATEGORICAL_FEATURES,
    FEATURES,
    ROUTE_SMOOTHING,
    SMOOTHING,
    haversine_km,
)

RECENT_DAYS = 30
BR_STATES = frozenset({
    "AC", "AL", "AM", "AP", "BA", "CE", "DF", "ES", "GO", "MA", "MG", "MS", "MT", "PA",
    "PB", "PE", "PI", "PR", "RJ", "RN", "RO", "RR", "RS", "SC", "SE", "SP", "TO",
})


@dataclass
class FeatureSnapshot:
    """What was known about past deliveries at `as_of` (strictly before it)."""
    as_of: pd.Timestamp
    zip_coords: dict[str, tuple[float, float]]
    seller: dict[str, tuple[int, int]] = field(default_factory=dict)       # n, late
    route: dict[str, tuple[int, float, int]] = field(default_factory=dict)  # n, days, late
    overall_n: int = 0
    overall_late: int = 0
    overall_days: float = 0.0
    recent_n: int = 0
    recent_late: int = 0

    @property
    def prior_late(self) -> float:
        return self.overall_late / self.overall_n if self.overall_n else 0.0

    @property
    def prior_days(self) -> float:
        return self.overall_days / self.overall_n if self.overall_n else float("nan")


def build_snapshot(history: pd.DataFrame, zip_coords: dict, as_of) -> FeatureSnapshot:
    """Summarise deliveries completed strictly before `as_of`.

    history needs: seller_id, seller_state, customer_state, prediction_ts, delivered_ts,
    is_late (one row per past order, as in sql/olist/003_model_base.sql).
    """
    as_of = pd.Timestamp(as_of)
    done = history[pd.to_datetime(history["delivered_ts"]) < as_of].copy()
    done["days"] = (pd.to_datetime(done["delivered_ts"])
                    - pd.to_datetime(done["prediction_ts"])).dt.total_seconds() / 86400
    done["late"] = done["is_late"].astype(int)
    done["route"] = done["seller_state"] + ">" + done["customer_state"]

    seller = {s: (int(n), int(late)) for s, n, late in
              done.groupby("seller_id")["late"].agg(["size", "sum"]).itertuples()}
    route = {r: (int(n), float(days), int(late)) for r, n, days, late in
             done.groupby("route").agg(n=("late", "size"), days=("days", "sum"),
                                       late=("late", "sum")).itertuples()}
    recent = done[pd.to_datetime(done["delivered_ts"])
                  >= as_of - pd.Timedelta(days=RECENT_DAYS)]
    return FeatureSnapshot(as_of=as_of, zip_coords=zip_coords, seller=seller, route=route,
                           overall_n=len(done), overall_late=int(done["late"].sum()),
                           overall_days=float(done["days"].sum()),
                           recent_n=len(recent), recent_late=int(recent["late"].sum()))


def order_features(order: dict, snap: FeatureSnapshot) -> dict:
    """The model's 25 features for one raw order, using only the snapshot.

    order keys: purchase_ts, approved_ts (optional), estimated_delivery_date, seller_id,
    seller_state, customer_state, seller_zip_prefix, customer_zip_prefix, category,
    price, freight, n_items, n_products, n_sellers, weight_g, volume_cm3.
    """
    purchase = pd.Timestamp(order["purchase_ts"])
    prediction = pd.Timestamp(order.get("approved_ts") or order["purchase_ts"])
    estimated = pd.Timestamp(order["estimated_delivery_date"])

    s_lat, s_lng = snap.zip_coords.get(order["seller_zip_prefix"], (np.nan, np.nan))
    c_lat, c_lng = snap.zip_coords.get(order["customer_zip_prefix"], (np.nan, np.nan))
    distance = float(haversine_km(s_lat, s_lng, c_lat, c_lng))

    n_s, late_s = snap.seller.get(order["seller_id"], (0, 0))
    route_key = f"{order['seller_state']}>{order['customer_state']}"
    n_r, days_r, late_r = snap.route.get(route_key, (0, 0.0, 0))
    prior_late, prior_days = snap.prior_late, snap.prior_days
    with np.errstate(invalid="ignore", divide="ignore"):
        route_days = (days_r + ROUTE_SMOOTHING * prior_days) / (n_r + ROUTE_SMOOTHING)
    promised = (estimated - prediction).total_seconds() / 86400
    if snap.recent_n:
        recent = snap.recent_late / snap.recent_n
    else:
        recent = prior_late if snap.overall_n else float("nan")

    return {
        "distance_km": distance,
        "promised_days": promised,
        "freight_price_ratio": order["freight"] / order["price"],
        "price": float(order["price"]),
        "freight": float(order["freight"]),
        "weight_g": order.get("weight_g"),
        "volume_cm3": order.get("volume_cm3"),
        "n_items": order["n_items"],
        "n_products": order["n_products"],
        "n_sellers": order["n_sellers"],
        "seller_hist_orders": float(n_s),
        "seller_hist_late_rate": (late_s + SMOOTHING * prior_late) / (n_s + SMOOTHING),
        "purchase_hour": purchase.hour,
        "route_hist_days": route_days,
        "slack_days": promised - route_days,
        "route_hist_late_rate": (late_r + ROUTE_SMOOTHING * prior_late)
                                / (n_r + ROUTE_SMOOTHING),
        "recent_late_rate_30d": recent,
        "category": order["category"],
        "seller_state": order["seller_state"],
        "customer_state": order["customer_state"],
        "purchase_weekday": purchase.day_name()[:3],
        "purchase_month": f"{purchase.month:02d}",
        "same_state": int(order["seller_state"] == order["customer_state"]),
        "seller_is_new": int(n_s == 0),
        "distance_missing": int(np.isnan(distance)),
    }


def to_frame(rows: list[dict]) -> pd.DataFrame:
    """Model input in the training column order, categoricals as object (like Day 4)."""
    df = pd.DataFrame(rows)[FEATURES]
    df[CATEGORICAL_FEATURES] = df[CATEGORICAL_FEATURES].astype(object)
    for col in ("weight_g", "volume_cm3"):
        df[col] = pd.to_numeric(df[col])
    return df


def staleness_hours(snap: FeatureSnapshot, when: datetime) -> float:
    """How old the snapshot is relative to a prediction time."""
    return (pd.Timestamp(when) - snap.as_of).total_seconds() / 3600
