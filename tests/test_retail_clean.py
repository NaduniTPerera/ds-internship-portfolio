import pandas as pd

from retail.clean import clean


def row(invoice="500001", code="85123A", qty=6, price=2.55, customer=13085, **kw):
    return {"invoice": invoice, "stock_code": code, "description": "ITEM", "quantity": qty,
            "invoice_date": pd.Timestamp("2010-01-04 10:00"), "price": price,
            "customer_id": customer, "country": "United Kingdom", **kw}


def raw(rows) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["customer_id"] = df["customer_id"].astype("Int64")
    return df


def test_each_rule_removes_its_rows_and_keeps_good_ones():
    rows = [
        row(),                                         # good
        row(code="DCGS0058", invoice="500002"),       # unusual but REAL product -> kept
        row(),                                         # exact duplicate of the first -> removed
        row(invoice="500003"),                         # same item, other invoice -> kept
        row(),                                         # another duplicate of the first -> removed
        row(invoice="A506401", qty=1, price=-50.0),   # bad-debt adjustment
        row(invoice="C500004", qty=-2),               # cancellation -> returns table
        row(invoice="500005", qty=-3, customer=None),  # stock adjustment
        row(invoice="500006", price=0.0),             # free item
        row(invoice="500007", code="POST"),           # postage
        row(invoice="500008", code="GIFT_0001_20"),   # gift voucher
        row(invoice="500009", customer=None),         # unknown customer
        row(invoice="500010", qty=80995),             # wholesale outlier
    ]
    sales, returns, log = clean(raw(rows))
    assert sorted(sales["invoice"].unique()) == ["500001", "500002", "500003"]
    assert "DCGS0058" in set(sales["stock_code"])
    assert len(sales) == 3                      # the duplicate of row 1 is gone
    assert returns["invoice"].tolist() == ["C500004"]
    counts = log.set_index("rule")["rows_removed"]
    assert counts["exact_duplicates"] == 2      # rows 3 and 5 duplicate row 1
    assert counts["wholesale_outliers"] == 1
    assert sales["customer_id"].dtype == "int64"
