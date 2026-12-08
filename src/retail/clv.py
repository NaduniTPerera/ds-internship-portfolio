"""Customer lifetime value per segment (Day 6 Task 6).

Historic CLV: what each segment's customers have spent so far.

Forward 6-month CLV ("rate x expected purchases"): for each segment, the average
revenue per customer in the NEXT 6 months is measured at an earlier snapshot of the
SAME season, then applied to today's segments. The same season matters: sales peak
before Christmas, and Dec-Jun has no peak.

The method is validated out of time first: rates from Jun-Dec 2010 predict Jun-Dec 2011
for the segments as of June 2011, compared with what actually happened.

Usage:
    uv run python -m retail.clv
"""

import argparse
import logging
import sys

import pandas as pd

from ds_intern.config import PROJECT_ROOT
from retail.clean import load_clean
from retail.cluster import kmeans
from retail.features import customer_features, make_preprocessor
from retail.segments import name_segments, profile

logger = logging.getLogger(__name__)

REPORT_PATH = PROJECT_ROOT / "reports" / "day6" / "clv.md"
K = 5
HORIZON = pd.DateOffset(months=6)
TODAY = pd.Timestamp("2011-12-10")                  # day after the last purchase
ASSUMED_MARGIN = 0.25                               # NOT in the data - an assumption


def segment_customers(sales, returns, snapshot: pd.Timestamp, k: int = K) -> pd.DataFrame:
    """Cluster customers on data before `snapshot` and name the segments."""
    f = customer_features(sales, returns, snapshot)
    labels = kmeans(make_preprocessor().fit_transform(f), k).labels_
    f = f.assign(cluster=labels)
    names = name_segments(profile(f, label="cluster"))
    return f.assign(segment=f["cluster"].map(names))


def future_revenue(sales: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    w = sales[(sales["invoice_date"] >= start) & (sales["invoice_date"] < end)]
    return w.groupby("customer_id")["revenue"].sum()


def base_activity(sales: pd.DataFrame, snapshot: pd.Timestamp) -> dict:
    """Existing customers at `snapshot` and how many of them buy in the next 6 months."""
    known = sales.loc[sales["invoice_date"] < snapshot, "customer_id"].unique()
    fut = future_revenue(sales, snapshot, snapshot + HORIZON).reindex(known).fillna(0)
    return {"customers": len(known), "active": (fut > 0).mean(), "per_customer": fut.mean()}


def segment_rates(sales, returns, snapshot: pd.Timestamp) -> pd.DataFrame:
    """Per segment: share active and revenue per customer in the 6 months after snapshot."""
    seg = segment_customers(sales, returns, snapshot)
    fut = future_revenue(sales, snapshot, snapshot + HORIZON).reindex(seg.index).fillna(0)
    seg = seg.assign(future=fut)
    g = seg.groupby("segment")
    return pd.DataFrame({"customers": g.size(), "active_share": g["future"].apply(
        lambda s: (s > 0).mean()), "revenue_per_customer": g["future"].mean()})


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description="Segment CLV.").parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    sales, returns = load_clean()

    # --- validation: Jun-Dec 2010 rates -> predict Jun-Dec 2011
    rates_val = segment_rates(sales, returns, pd.Timestamp("2010-06-10"))
    snap = pd.Timestamp("2011-06-10")
    seg_val = segment_customers(sales, returns, snap)
    actual = future_revenue(sales, snap, snap + HORIZON).reindex(seg_val.index).fillna(0)
    val = seg_val.assign(actual=actual).groupby("segment").agg(
        customers=("actual", "size"), actual=("actual", "sum"))
    val["predicted"] = val["customers"] * rates_val["revenue_per_customer"].reindex(val.index)
    val["error"] = val["predicted"] / val["actual"] - 1
    total_err = val["predicted"].sum() / val["actual"].sum() - 1
    # alternative: rates from the PREVIOUS 6 months (wrong season, longer history)
    rates_prev = segment_rates(sales, returns, pd.Timestamp("2010-12-10"))
    prev_err = (val["customers"] * rates_prev["revenue_per_customer"].reindex(val.index)).sum() \
        / val["actual"].sum() - 1
    base = {s: base_activity(sales, pd.Timestamp(s)) for s in ("2010-06-10", "2011-06-10")}

    # --- forward: Dec 2010 - Jun 2011 rates (same season) -> today's segments
    rates_fwd = segment_rates(sales, returns, pd.Timestamp("2010-12-10"))
    today = segment_customers(sales, returns, TODAY)
    hist = today.groupby("segment").agg(customers=("monetary", "size"),
                                        historic_total=("monetary", "sum"),
                                        historic_mean=("monetary", "mean"),
                                        historic_median=("monetary", "median"),
                                        tenure_years=("tenure_days", lambda d: d.mean() / 365))
    hist["historic_per_year"] = hist["historic_mean"] / hist["tenure_years"]
    hist["fwd_active_share"] = rates_fwd["active_share"].reindex(hist.index)
    hist["fwd_6m_per_customer"] = rates_fwd["revenue_per_customer"].reindex(hist.index)
    hist["fwd_6m_total"] = hist["customers"] * hist["fwd_6m_per_customer"]
    hist = hist.sort_values("fwd_6m_total", ascending=False)

    lines = [
        "# Day 6 - Customer lifetime value per segment",
        "",
        "Code: `src/retail/clv.py`. Revenue is net of cancellations (they are not sales). "
        f"Segments = K-Means k = {K} with the same naming rules as "
        "[`segments.md`](segments.md), recomputed at each snapshot.",
        "",
        "## Historic CLV (Dec 2009 - Dec 2011)",
        "",
        "| Segment | Customers | Total spend (GBP) | Mean per customer | Median per customer "
        "| Mean per customer per year |",
        "|---|---:|---:|---:|---:|---:|",
        *[f"| {r.Index} | {r.customers:,} | {r.historic_total:,.0f} | {r.historic_mean:,.0f} "
          f"| {r.historic_median:,.0f} | {r.historic_per_year:,.0f} |" for r in hist.itertuples()],
        "",
        "## Forward 6-month estimate (10 Dec 2011 - 9 Jun 2012)",
        "",
        "**Method (rate × expected purchases):** for each segment, the share of customers who "
        "bought and the average revenue per customer in the 6 months after an earlier "
        "snapshot are measured, then applied to today's segment sizes. The earlier snapshot "
        "is **10 Dec 2010**, so the rates come from **the same season** (Dec-Jun, without the "
        "pre-Christmas peak).",
        "",
        "| Segment | Customers | Expected to buy in 6 months | Expected revenue per customer "
        f"| Expected segment revenue | Gross profit at an assumed {ASSUMED_MARGIN:.0%} margin |",
        "|---|---:|---:|---:|---:|---:|",
        *[f"| {r.Index} | {r.customers:,} | {r.fwd_active_share:.0%} "
          f"| {r.fwd_6m_per_customer:,.0f} | {r.fwd_6m_total:,.0f} "
          f"| {r.fwd_6m_total * ASSUMED_MARGIN:,.0f} |" for r in hist.itertuples()],
        f"| **Total** | {hist['customers'].sum():,} | | | **{hist['fwd_6m_total'].sum():,.0f}** "
        f"| {hist['fwd_6m_total'].sum() * ASSUMED_MARGIN:,.0f} |",
        "",
        "## Is the method any good? Out-of-time check",
        "",
        "Same recipe one step back: rates measured after 10 Jun 2010 (Jun-Dec 2010) are "
        "applied to the segments as of 10 Jun 2011, and compared with the revenue those "
        "customers actually spent from Jun to Dec 2011.",
        "",
        "| Segment | Customers | Predicted (GBP) | Actual (GBP) | Error |",
        "|---|---:|---:|---:|---:|",
        *[f"| {r.Index} | {r.customers:,} | {r.predicted:,.0f} | {r.actual:,.0f} "
          f"| {r.error:+.0%} |" for r in val.sort_values("actual", ascending=False).itertuples()],
        f"| **Total** | {val['customers'].sum():,} | {val['predicted'].sum():,.0f} "
        f"| {val['actual'].sum():,.0f} | **{total_err:+.0%}** |",
        "",
        f"**The method over-predicts by {total_err:.0%} in this check, so the forward estimate "
        "above should be read as an optimistic upper bound.** Two biases pull in opposite "
        "directions, and two years of data cannot remove both:",
        "",
        "- **History length (pushes predictions up):** at 10 Jun 2010 the data was only 6 "
        f"months old ({base['2010-06-10']['customers']:,} customers), so even 'Hibernating' "
        "customers had only been quiet for a few months; "
        f"{base['2010-06-10']['active']:.0%} of all customers bought in the next 6 months. "
        f"By 10 Jun 2011 the base ({base['2011-06-10']['customers']:,} customers) included many "
        f"truly inactive customers and only {base['2011-06-10']['active']:.0%} bought. Rates "
        "from a young snapshot are too optimistic for an older base.",
        "- **Season (pushes predictions down):** using the *previous* 6 months instead "
        f"(Dec 2010 - Jun 2011, the quiet season) gives an error of **{prev_err:+.0%}**, "
        "because the predicted period contains the pre-Christmas peak.",
        "",
        "The forward estimate uses same-season rates from a 12-month-old snapshot (10 Dec 2010) "
        "applied to a 24-month-old base: a smaller history mismatch than in this check, but in "
        "the same direction. Averaging the two methods would happen to cancel out here, but "
        "choosing it *after* seeing this single check would be fitting to the check. "
        "With more history (snapshots of the same age and season), the bias would go away; "
        "a BG/NBD model, which uses each customer's own recency and frequency, is the next step.",
        "",
        "## Assumptions",
        "",
        "1. **Same season, same behaviour:** customers in a segment behave like that segment "
        "did one year earlier in the same months. No growth, prices or marketing changes.",
        "2. **Existing customers only:** customers acquired after the snapshot are not included.",
        f"3. **Revenue, not profit:** the data has no costs. The profit column uses an "
        f"**assumed** {ASSUMED_MARGIN:.0%} gross margin, to be replaced with the real margin.",
        "4. **Segments are recomputed** at each snapshot with the same rules, so a segment "
        "name means the same kind of customer, even if individual customers move between "
        "segments.",
        "5. A probabilistic model (BG/NBD + Gamma-Gamma) would give each *customer* their own "
        "expected purchases; the segment-rate method is simpler and easy to explain.",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    logger.info("validation total error %+.1f%%\n%s\n%s", 100 * total_err,
                val.round(2).to_string(), hist.round(1).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
