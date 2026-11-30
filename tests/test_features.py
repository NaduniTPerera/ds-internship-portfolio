import pandas as pd
import pytest

from delivery_model.features import FEATURES, LEAKAGE, haversine_km, seller_history


def day(d: int) -> pd.Timestamp:
    return pd.Timestamp("2018-01-01") + pd.Timedelta(days=d)


def test_haversine_sao_paulo_to_rio():
    # city centres are about 360 km apart in a straight line
    assert haversine_km(-23.5505, -46.6333, -22.9068, -43.1729) == pytest.approx(361, abs=5)
    assert haversine_km(-23.5, -46.6, -23.5, -46.6) == pytest.approx(0)


def test_no_leakage_column_is_a_feature():
    assert not set(FEATURES) & set(LEAKAGE)


def test_seller_history_uses_only_already_delivered_orders():
    orders = pd.DataFrame([
        # order, seller, approved,  delivered, late
        ("o5", "B", day(0), day(2), 0),
        ("o1", "A", day(1), day(5), 1),
        ("o2", "A", day(3), day(10), 0),   # bought before o3, but still in transit at day 6
        ("o3", "A", day(6), day(20), 0),
        ("o4", "A", day(11), day(30), 0),
    ], columns=["order_id", "seller_id", "prediction_ts", "delivered_ts", "is_late"])

    h = seller_history(orders, smoothing=10).set_index("order_id")

    assert h.loc["o1", "seller_hist_orders"] == 0 and h.loc["o1", "seller_is_new"] == 1
    assert h.loc["o2", "seller_hist_orders"] == 0          # o1 not delivered yet at day 3
    assert h.loc["o3", "seller_hist_orders"] == 1          # only o1; o2 still in transit
    # prior at day 6 = deliveries known then: o5 (on time), o1 (late) -> 0.5
    assert h.loc["o3", "seller_hist_late_rate"] == pytest.approx((1 + 10 * 0.5) / (1 + 10))
    assert h.loc["o4", "seller_hist_orders"] == 2          # o1 and o2 delivered by day 11


def test_delivery_at_the_same_moment_is_not_known_yet():
    orders = pd.DataFrame([
        ("a", "S", day(0), day(5), 1),
        ("b", "S", day(5), day(9), 0),     # approved exactly when "a" was delivered
    ], columns=["order_id", "seller_id", "prediction_ts", "delivered_ts", "is_late"])
    h = seller_history(orders).set_index("order_id")
    assert h.loc["b", "seller_hist_orders"] == 0
