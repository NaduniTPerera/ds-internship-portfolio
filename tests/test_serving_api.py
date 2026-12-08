import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from serving.app import create_app
from serving.schemas import OrderIn
from tests.serving_fixtures import VALID_ORDER, make_services


@pytest.fixture
def client_and_services():
    services = make_services()
    with TestClient(create_app(services)) as client:      # runs the startup (lifespan)
        yield client, services


def test_health(client_and_services):
    client, _ = client_and_services
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["model_loaded"] is True
    assert r.json()["model_version"] == "7"


def test_model_info(client_and_services):
    client, _ = client_and_services
    info = client.get("/model-info").json()
    assert info["model_name"] == "late_delivery_model" and info["model_alias"] == "champion"
    assert info["threshold"] == 0.4 and len(info["features"]) == 25


def test_predict_valid_order_is_scored_and_logged(client_and_services):
    client, services = client_and_services
    r = client.post("/predict", json=VALID_ORDER, headers={"X-Request-ID": "req-1"})
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["late_probability"] <= 1
    assert body["high_risk"] == (body["late_probability"] >= body["threshold"])
    assert body["request_id"] == "req-1" and body["order_id"] == "abc123"
    rec = services.prediction_logger.records[-1]           # logged after the response
    assert rec.request_id == "req-1" and rec.model_version == "7"
    assert rec.features["seller_state"] == "SP" and rec.latency_ms >= 0


@pytest.mark.parametrize("change, field", [
    ({"freight": -1.0}, "freight"),
    ({"price": 0}, "price"),
    ({"customer_state": "XX"}, "customer_state"),
    ({"seller_zip_prefix": "123"}, "seller_zip_prefix"),
    ({"estimated_delivery_date": "2018-05-01"}, "estimated_delivery_date"),
    ({"approved_ts": "2018-05-10T08:00:00"}, "approved_ts"),
    ({"n_sellers": 3}, "n_sellers"),
    ({"surprise": 1}, "surprise"),
])
def test_invalid_order_is_rejected_with_422(client_and_services, change, field):
    client, services = client_and_services
    r = client.post("/predict", json=VALID_ORDER | change)
    assert r.status_code == 422
    assert field in r.text
    assert services.prediction_logger.records == []        # nothing scored or logged


def test_missing_field_is_422(client_and_services):
    client, _ = client_and_services
    order = {k: v for k, v in VALID_ORDER.items() if k != "seller_id"}
    assert client.post("/predict", json=order).status_code == 422


def test_batch(client_and_services):
    client, services = client_and_services
    orders = [VALID_ORDER | {"order_id": f"o{i}"} for i in range(3)]
    r = client.post("/predict/batch", json={"orders": orders})
    assert r.status_code == 200
    assert [p["order_id"] for p in r.json()["predictions"]] == ["o0", "o1", "o2"]
    assert len(services.prediction_logger.records) == 3
    assert len({rec.request_id for rec in services.prediction_logger.records}) == 1


def test_batch_rejects_empty_or_bad_order(client_and_services):
    client, _ = client_and_services
    assert client.post("/predict/batch", json={"orders": []}).status_code == 422
    bad = [VALID_ORDER, VALID_ORDER | {"freight": -5}]
    assert client.post("/predict/batch", json={"orders": bad}).status_code == 422


def test_not_ready_without_startup():
    client = TestClient(create_app(make_services()))      # no `with`: startup not run
    assert client.get("/health").json()["status"] == "starting"
    assert client.post("/predict", json=VALID_ORDER).status_code == 503


def test_schema_normalises_state_case_and_strips_text():
    order = OrderIn(**(VALID_ORDER | {"seller_state": "sp", "category": "  toys  "}))
    assert order.seller_state == "SP" and order.category == "toys"


def test_schema_error_message_names_the_problem():
    with pytest.raises(ValidationError, match="unknown Brazilian state 'ZZ'"):
        OrderIn(**(VALID_ORDER | {"customer_state": "ZZ"}))
