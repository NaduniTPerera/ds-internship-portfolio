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


class FakeConn:
    """Stands in for a psycopg connection: the batch job's I/O is replaced below."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def fake_io(monkeypatch):
    """Run the batch job end to end without Postgres or MLflow."""
    import serving.batch as batch

    services = make_services(threshold=0.4)
    written, audits = {}, []
    monkeypatch.setattr(batch.db, "connect", lambda dbname: FakeConn())
    monkeypatch.setattr(batch.db, "run_sql_file", lambda conn, path: None)
    monkeypatch.setattr(batch, "load_from_registry", lambda *a: services.bundle)
    monkeypatch.setattr(batch, "query_df", lambda conn, sql: pd.DataFrame(
        {"zip": ["01000"], "lat": [-23.5], "lng": [-46.6]}))
    monkeypatch.setattr(batch, "build_snapshot", lambda h, z, as_of: services.snapshot)
    monkeypatch.setattr(batch, "write_day",
                        lambda dbname, day, scored, *a: written.__setitem__(day, scored))
    monkeypatch.setattr(batch, "write_audit", lambda dbname, run: audits.append(dict(run)))
    return batch, written, audits


def test_run_days_scores_each_day_and_audits_it(fake_io, monkeypatch):
    batch, written, audits = fake_io
    monkeypatch.setattr(batch, "load_new_orders", lambda db, start, end: pd.DataFrame(
        [VALID_ORDER | {"order_id": f"o-{start}"}]))
    days = [pd.Timestamp("2018-05-01").date(), pd.Timestamp("2018-05-02").date()]
    assert batch.run_days(days, "olist", "uri", "m", "champion") == 0
    assert list(written) == days
    assert [a["status"] for a in audits] == ["success", "success"]
    assert [a["orders"] for a in audits] == [1, 1]


def test_run_days_records_a_failed_day_and_continues(fake_io, monkeypatch):
    batch, written, audits = fake_io
    monkeypatch.setattr(batch.time, "sleep", lambda s: None)       # skip retry waits

    def load(db, start, end):
        if str(start) == "2018-05-01":
            raise ConnectionError("db down")
        return pd.DataFrame([VALID_ORDER])
    monkeypatch.setattr(batch, "load_new_orders", load)
    days = [pd.Timestamp("2018-05-01").date(), pd.Timestamp("2018-05-02").date()]
    assert batch.run_days(days, "olist", "uri", "m", "champion") == 1
    assert [a["status"] for a in audits] == ["failed", "success"]
    assert "db down" in audits[0]["error"]


def test_main_scores_yesterday_or_a_backfill_range(monkeypatch):
    import serving.batch as batch

    calls = []
    monkeypatch.setattr(batch, "run_days", lambda days, *a: calls.append(days) or 0)
    assert batch.main(["--run-date", "2018-05-10"]) == 0
    assert batch.main(["--backfill", "2018-05-01", "2018-05-03"]) == 0
    assert [str(d) for d in calls[0]] == ["2018-05-09"]
    assert [str(d) for d in calls[1]] == ["2018-05-01", "2018-05-02", "2018-05-03"]
