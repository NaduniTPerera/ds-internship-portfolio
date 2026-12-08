import pandas as pd
import pytest

from serving.batch import score_orders, with_retries
from tests.serving_fixtures import VALID_ORDER, make_services


def test_retries_then_succeeds_with_exponential_backoff():
    calls, waits = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError("db not ready")
        return "ok"

    assert with_retries(flaky, "flaky", attempts=3, base_delay=2, sleep=waits.append) == "ok"
    assert waits == [2, 4]


def test_retries_give_up_and_raise():
    waits = []
    with pytest.raises(ConnectionError):
        with_retries(lambda: (_ for _ in ()).throw(ConnectionError("down")), "down",
                     attempts=2, base_delay=1, sleep=waits.append)
    assert waits == [1]


def test_score_orders_uses_the_api_feature_code():
    services = make_services(threshold=0.4)
    orders = pd.DataFrame([VALID_ORDER, VALID_ORDER | {"order_id": "x2", "freight": 30.0}])
    scored = score_orders(orders, services.snapshot, services.bundle)
    assert scored["order_id"].tolist() == ["abc123", "x2"]
    assert scored["late_probability"].between(0, 1).all()
    assert (scored["high_risk"] == (scored["late_probability"] >= 0.4)).all()


def test_score_orders_handles_a_day_without_orders():
    services = make_services()
    assert score_orders(pd.DataFrame(), services.snapshot, services.bundle).empty
