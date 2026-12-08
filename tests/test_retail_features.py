import pandas as pd
import pytest

from retail.features import FEATURES, customer_features, make_preprocessor


def lines(rows) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["customer_id", "invoice", "stock_code", "invoice_date",
                                     "revenue"])
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    return df


def test_features_by_hand():
    sales = lines([
        (1, "100", "A", "2011-01-01", 10.0),
        (1, "100", "B", "2011-01-01", 30.0),
        (1, "200", "A", "2011-03-01", 60.0),
        (2, "300", "C", "2011-03-31", 50.0),
    ])
    returns = lines([(1, "C900", "A", "2011-03-05", -20.0)])
    f = customer_features(sales, returns, snapshot=pd.Timestamp("2011-04-01"))
    c1 = f.loc[1]
    assert c1["recency_days"] == 31
    assert c1["frequency"] == 2
    assert c1["monetary"] == 100.0
    assert c1["avg_basket_value"] == 50.0
    assert c1["distinct_products"] == 2
    assert c1["return_rate"] == pytest.approx(0.2)
    assert c1["tenure_days"] == 90
    assert f.loc[2, "return_rate"] == 0.0


def test_snapshot_excludes_later_data():
    sales = lines([(1, "100", "A", "2011-01-01", 10.0), (1, "200", "A", "2011-06-01", 99.0)])
    f = customer_features(sales, lines([]), snapshot=pd.Timestamp("2011-02-01"))
    assert f.loc[1, "monetary"] == 10.0 and f.loc[1, "frequency"] == 1


def test_preprocessor_standardises():
    sales = lines([(c, str(c), "A", "2011-01-0" + str(c), 10.0 * c) for c in range(1, 8)])
    f = customer_features(sales, lines([]), snapshot=pd.Timestamp("2011-02-01"))
    x = make_preprocessor().fit_transform(f)
    assert x.shape == (7, len(FEATURES))
    assert abs(x.mean(axis=0)).max() < 1e-9
