import pandas as pd
import pytest

from retail.clv import base_activity, future_revenue


def sales(rows) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["customer_id", "invoice_date", "revenue"])
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    return df


def test_future_revenue_window_is_start_inclusive_end_exclusive():
    s = sales([(1, "2011-01-01", 10), (1, "2011-07-01", 99), (2, "2011-03-01", 5)])
    fut = future_revenue(s, pd.Timestamp("2011-01-01"), pd.Timestamp("2011-07-01"))
    assert fut.to_dict() == {1: 10, 2: 5}


def test_base_activity_counts_only_customers_known_before_the_snapshot():
    s = sales([(1, "2010-12-01", 10), (2, "2010-12-15", 20),     # both known by Jan
               (1, "2011-02-01", 30),                            # 1 buys again
               (3, "2011-02-01", 40)])                           # 3 is new: not counted
    b = base_activity(s, pd.Timestamp("2011-01-01"))
    assert b["customers"] == 2
    assert b["active"] == pytest.approx(0.5)
    assert b["per_customer"] == pytest.approx(15.0)
