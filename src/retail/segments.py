"""Name and profile customer segments (Day 6 Task 5).

Names are assigned by RULES on each cluster's medians (not by cluster number, which
changes between runs), in this order:
  Serial Returners  median return_rate >= 0.3
  Champions         highest median monetary among the rest
  New Customers     lowest median tenure among the rest
  Hibernating       highest median recency among the rest
  At Risk           the remaining cluster

Usage:
    uv run python -m retail.segments
"""

import argparse
import logging
import sys

import pandas as pd

from ds_intern.config import PROJECT_ROOT
from retail.cluster import SEGMENTS_PATH

logger = logging.getLogger(__name__)

REPORT_PATH = PROJECT_ROOT / "reports" / "day6" / "segments.md"
RETURNER_RATE = 0.3

ACTIONS = {
    "Champions": (
        "VIP / loyalty programme: early access to new ranges, a named account contact for the "
        "biggest buyers, free delivery thresholds. Do not discount: they already buy.",
        "Keep their 90-day repurchase rate and revenue per customer at least at today's level; "
        "watch for any member drifting into At Risk."),
    "At Risk": (
        "Win-back before they lapse: a personalised email with the products they bought "
        "before plus a time-limited offer, timed for September-October (the seasonal peak "
        "from the cohort analysis).",
        "Reactivation rate: share placing an order within 60 days of the campaign. Suggested "
        "target: 15-20%; also revenue recovered vs. campaign cost."),
    "New Customers": (
        "Onboarding series: thank-you, best-sellers in their first category, and a "
        "second-order incentive within 30 days. The cohort analysis shows only ~21% buy again "
        "in month 1.",
        "Second-order rate within 60 days. Suggested target: +5 percentage points over the "
        "current rate."),
    "Hibernating": (
        "Low-cost only: one or two seasonal reminders before Christmas, then stop mailing "
        "non-responders. They are many, but bring very little revenue.",
        "Reactivation rate and cost per reactivated customer; mailing cost saved by "
        "suppressing non-responders."),
    "Serial Returners": (
        "Investigate why they return (damage in transit, wrong descriptions, sizing). Fix the "
        "cause, review the return policy for them, and exclude them from discount campaigns.",
        "Return rate (value returned / value bought) down; net revenue per customer up."),
}


def name_segments(profile: pd.DataFrame) -> dict[int, str]:
    """Map cluster id -> business name using the rules in the module docstring."""
    names, left = {}, profile.copy()
    returners = left[left["return_rate"] >= RETURNER_RATE].index
    for c in returners:
        names[c] = "Serial Returners"
    left = left.drop(returners)
    for name, col, pick in [("Champions", "monetary", "idxmax"),
                            ("New Customers", "tenure_days", "idxmin"),
                            ("Hibernating", "recency_days", "idxmax")]:
        if left.empty:
            break
        c = getattr(left[col], pick)()
        names[c] = name
        left = left.drop(c)
    for c in left.index:
        names[c] = "At Risk"
    return names


def profile(segments: pd.DataFrame, label: str = "cluster_kmeans") -> pd.DataFrame:
    g = segments.groupby(label)
    p = g.median(numeric_only=True)[["recency_days", "frequency", "monetary",
                                     "avg_basket_value", "distinct_products", "return_rate",
                                     "tenure_days"]]
    p.insert(0, "customers", g.size())
    p.insert(1, "customer_share", g.size() / len(segments))
    p.insert(2, "revenue_share", g["monetary"].sum() / segments["monetary"].sum())
    return p


def load_named_segments() -> pd.DataFrame:
    s = pd.read_parquet(SEGMENTS_PATH)
    names = name_segments(profile(s))
    return s.assign(segment=s["cluster_kmeans"].map(names))


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description="Profile and name segments.").parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    s = pd.read_parquet(SEGMENTS_PATH)
    p = profile(s)
    p.index = p.index.map(name_segments(p))
    p = p.sort_values("revenue_share", ascending=False)
    lines = [
        "# Day 6 - Customer segments",
        "",
        f"K-Means with k = {len(p)} on {len(s):,} customers (see [`clustering.md`]"
        "(clustering.md)). Values are medians unless stated. Code: `src/retail/segments.py`.",
        "",
        "**Why k = 5 and not 4:** k = 4 had a slightly higher silhouette (0.274 vs 0.241), but "
        "its largest cluster mixed active top customers with valuable customers who had not "
        "bought for months. k = 5 separates them into *Champions* and *At Risk*, which need "
        "opposite actions (reward vs. win back). The Serial Returners cluster was identical in "
        "both runs.",
        "",
        "| Segment | Customers | % of customers | **% of revenue** | Recency (days) | Orders "
        "| Spend (GBP) | Basket (GBP) | Products | Return rate | Tenure (days) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        # itertuples keeps the integer dtype of 'customers' (iterrows would make it float)
        *[f"| **{r.Index}** | {r.customers:,} | {r.customer_share:.0%} "
          f"| **{r.revenue_share:.0%}** | {r.recency_days:.0f} | {r.frequency:.0f} "
          f"| {r.monetary:,.0f} | {r.avg_basket_value:,.0f} | {r.distinct_products:.0f} "
          f"| {r.return_rate:.0%} | {r.tenure_days:.0f} |" for r in p.itertuples()],
        "",
        "## Marketing action and KPI per segment",
        "",
        "| Segment | Who they are | Action | KPI to track |",
        "|---|---|---|---|",
    ]
    who = {
        "Champions": "Frequent, recent, high-spending, long-standing customers",
        "At Risk": "Used to buy regularly, but silent for about 8 months",
        "New Customers": "First bought only a few months ago, 1-2 orders so far",
        "Hibernating": "Bought once or twice over a year ago, low spend",
        "Serial Returners": "Return a large share of what they buy",
    }
    lines += [f"| **{n}** | {who[n]} | {ACTIONS[n][0]} | {ACTIONS[n][1]} |" for n in p.index]
    lines += [
        "",
        "Suggested targets are starting points to agree with the marketing team, not "
        "measured effects. Each action should be tested against a control group before "
        "rolling it out (see the Day 3 experiment design).",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    logger.info("\n%s", p.round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
