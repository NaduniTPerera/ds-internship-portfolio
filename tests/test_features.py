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


def test_recent_rate_uses_only_the_last_30_days_of_completed_deliveries():
    from delivery_model.features import recent_rate
    orders = pd.DataFrame([
        ("a", day(0), day(1), 1),
        ("b", day(5), day(20), 0),
        ("c", day(30), day(40), 1),
        ("q1", day(45), day(60), 0),    # window [day 15, day 45): b and c -> 0.5
        ("q2", day(10), day(70), 0),    # window [day -20, day 10): a only -> 1.0
    ], columns=["order_id", "prediction_ts", "delivered_ts", "is_late"])
    r = recent_rate(orders).set_index("order_id")
    assert r.loc["q1", "recent_late_rate_30d"] == pytest.approx(0.5)
    assert r.loc["q2", "recent_late_rate_30d"] == pytest.approx(1.0)
    assert r.loc["q1", "recent_deliveries_30d"] == 2
    assert pd.isna(r.loc["a", "recent_late_rate_30d"])   # nothing delivered before day 0


def test_point_in_time_mean_per_route():
    from delivery_model.features import point_in_time_mean
    orders = pd.DataFrame([
        ("a", "X", day(0), day(1), 2.0),
        ("b", "X", day(2), day(20), 6.0),
        ("c", "X", day(30), day(40), 99.0),   # sees a and b only -> mean 4
        ("d", "Y", day(30), day(41), 50.0),   # route Y has no history -> overall prior only
    ], columns=["order_id", "route", "prediction_ts", "delivered_ts", "days"])
    m = point_in_time_mean(orders, "route", "days", smoothing=0).set_index("order_id")
    assert m.loc["c", "mean"] == pytest.approx(4.0)
    assert m.loc["c", "n"] == 2
    with_prior = point_in_time_mean(orders, "route", "days", smoothing=5).set_index("order_id")
    assert with_prior.loc["d", "mean"] == pytest.approx(4.0)   # prior = mean of a, b
