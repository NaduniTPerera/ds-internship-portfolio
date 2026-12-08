import math

import numpy as np
import pandas as pd
import pytest

from delivery_model.features import FEATURES, build_features
from serving.features import build_snapshot, order_features, to_frame

ZIPS = {"01000": (-23.55, -46.63), "20000": (-22.90, -43.17), "70000": (-15.79, -47.88)}


def base_orders() -> pd.DataFrame:
    """A small history shaped like sql/olist/003_model_base.sql."""
    t0 = pd.Timestamp("2018-01-01 10:00")
    rows = []
    specs = [  # seller, seller_state, s_zip, cust_state, c_zip, approve day, delivered day, late
        ("s1", "SP", "01000", "RJ", "20000", 0, 6, 0),
        ("s1", "SP", "01000", "RJ", "20000", 2, 15, 1),
        ("s2", "SP", "01000", "DF", "70000", 3, 9, 0),
        ("s1", "SP", "01000", "RJ", "20000", 20, 26, 0),
        ("s2", "SP", "01000", "RJ", "20000", 40, 47, 1),
        ("s1", "SP", "01000", "RJ", "20000", 45, 60, 0),   # <- the order checked below
    ]
    for i, (seller, ss, sz, cs, cz, a, d, late) in enumerate(specs):
        approved = t0 + pd.Timedelta(days=a)
        rows.append({
            "order_id": f"o{i}", "purchase_ts": approved - pd.Timedelta(minutes=20),
            "prediction_ts": approved, "estimated_date": approved.normalize()
            + pd.Timedelta(days=12), "delivered_ts": t0 + pd.Timedelta(days=d),
            "is_late": late, "seller_id": seller, "seller_state": ss, "customer_state": cs,
            "category": "housewares", "n_items": 1, "n_products": 1, "n_sellers": 1,
            "price": 50.0 + i, "freight": 12.0, "weight_g": 500.0, "volume_cm3": 2000.0,
            "seller_lat": ZIPS[sz][0], "seller_lng": ZIPS[sz][1],
            "customer_lat": ZIPS[cz][0], "customer_lng": ZIPS[cz][1],
            "s_zip": sz, "c_zip": cz,
        })
    return pd.DataFrame(rows)


def raw_order(row: pd.Series) -> dict:
    return {"purchase_ts": row["purchase_ts"], "approved_ts": row["prediction_ts"],
            "estimated_delivery_date": row["estimated_date"], "seller_id": row["seller_id"],
            "seller_state": row["seller_state"], "customer_state": row["customer_state"],
            "seller_zip_prefix": row["s_zip"], "customer_zip_prefix": row["c_zip"],
            "category": row["category"], "price": row["price"], "freight": row["freight"],
            "n_items": row["n_items"], "n_products": row["n_products"],
            "n_sellers": row["n_sellers"], "weight_g": row["weight_g"],
            "volume_cm3": row["volume_cm3"]}


def same(a, b) -> bool:
    if isinstance(a, str) or isinstance(b, str):
        return str(a) == str(b)
    if pd.isna(a) and pd.isna(b):
        return True
    return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9)


def test_online_features_equal_offline_training_features():
    base = base_orders()
    offline = build_features(base.drop(columns=["s_zip", "c_zip"])).set_index("order_id")
    target = base[base["order_id"] == "o5"].iloc[0]
    snap = build_snapshot(base, ZIPS, as_of=target["prediction_ts"])
    online = order_features(raw_order(target), snap)
    mismatches = {f: (online[f], offline.at["o5", f]) for f in FEATURES
                  if not same(online[f], offline.at["o5", f])}
    assert mismatches == {}


def test_snapshot_only_counts_deliveries_before_as_of():
    base = base_orders()
    # o1 is delivered at exactly 2018-01-16 10:00 (day 15): "strictly before" excludes it
    snap = build_snapshot(base, ZIPS, as_of=pd.Timestamp("2018-01-16 10:00"))
    assert (snap.overall_n, snap.overall_late) == (2, 0)          # o0 and o2
    assert snap.seller["s1"] == (1, 0)
    assert snap.route["SP>DF"][0] == 1
    later = build_snapshot(base, ZIPS, as_of=pd.Timestamp("2018-01-16 10:01"))
    assert (later.overall_n, later.overall_late) == (3, 1)        # one minute later: o1 counts
    assert later.seller["s1"] == (2, 1)


def test_unknown_seller_and_zip_are_handled():
    base = base_orders()
    snap = build_snapshot(base, ZIPS, as_of=pd.Timestamp("2018-03-01"))
    order = raw_order(base.iloc[0]) | {"seller_id": "brand_new", "customer_zip_prefix": "99999"}
    f = order_features(order, snap)
    assert f["seller_is_new"] == 1 and f["seller_hist_orders"] == 0
    assert f["seller_hist_late_rate"] == pytest.approx(snap.prior_late)
    assert f["distance_missing"] == 1 and np.isnan(f["distance_km"])
    frame = to_frame([f])
    assert list(frame.columns) == FEATURES and frame["category"].dtype == object
