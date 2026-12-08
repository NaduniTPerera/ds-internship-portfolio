import pandas as pd
import pytest

from retail.cohort import average_retention, retention_matrix


def sales(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["customer_id", "invoice_date"]).assign(
        invoice_date=lambda d: pd.to_datetime(d["invoice_date"]))


def test_retention_matrix_by_hand():
    df = sales([
        (1, "2010-01-05"), (1, "2010-02-10"), (1, "2010-04-01"),   # Jan cohort: back in m1, m3
        (2, "2010-01-20"),                                          # Jan cohort: never back
        (3, "2010-02-03"), (3, "2010-03-03"), (3, "2010-03-20"),   # Feb cohort: back in m1 (2x)
        (4, "2010-05-01"), (4, "2010-07-01"),                       # after the cut-off month
    ])
    m, sizes = retention_matrix(df, last_month=pd.Period("2010-04", freq="M"))
    jan, feb = pd.Period("2010-01", freq="M"), pd.Period("2010-02", freq="M")
    assert sizes[jan] == 2 and sizes[feb] == 1
    assert m.at[jan, 0] == 1.0
    assert m.at[jan, 1] == 0.5          # customer 1 only
    assert m.at[jan, 2] == 0.0          # reached, but nobody from Jan bought in March
    assert pd.isna(m.at[feb, 3])        # Feb cohort has not reached month 3 (May) yet
    assert m.at[jan, 3] == 0.5
    assert m.at[feb, 1] == 1.0          # several purchases in one month count once
    assert 4 not in set(m.index.astype(str))   # May is after the cut-off


def test_average_retention_is_size_weighted_and_can_exclude():
    m = pd.DataFrame({0: [1.0, 1.0], 1: [0.5, 0.1]},
                     index=pd.PeriodIndex(["2010-01", "2010-02"], freq="M"))
    sizes = pd.Series([100, 300], index=m.index)
    assert average_retention(m, sizes, 1, exclude=()) == pytest.approx((50 + 30) / 400)
    assert average_retention(m, sizes, 1, exclude=(m.index[0],)) == pytest.approx(0.1)
