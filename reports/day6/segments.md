# Day 6 - Customer segments

K-Means with k = 5 on 5,852 customers (see [`clustering.md`](clustering.md)). Values are medians unless stated. Code: `src/retail/segments.py`.

**Why k = 5 and not 4:** k = 4 had a slightly higher silhouette (0.274 vs 0.241), but its largest cluster mixed active top customers with valuable customers who had not bought for months. k = 5 separates them into *Champions* and *At Risk*, which need opposite actions (reward vs. win back). The Serial Returners cluster was identical in both runs.

| Segment | Customers | % of customers | **% of revenue** | Recency (days) | Orders | Spend (GBP) | Basket (GBP) | Products | Return rate | Tenure (days) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Champions** | 1,371 | 23% | **76%** | 19 | 12 | 4,369 | 357 | 165 | 1% | 675 |
| **At Risk** | 1,800 | 31% | **14%** | 240 | 3 | 1,050 | 317 | 53 | 0% | 603 |
| **New Customers** | 1,209 | 21% | **6%** | 30 | 2 | 588 | 280 | 34 | 0% | 110 |
| **Hibernating** | 1,355 | 23% | **2%** | 407 | 1 | 210 | 151 | 13 | 0% | 470 |
| **Serial Returners** | 117 | 2% | **2%** | 190 | 2 | 657 | 260 | 19 | 56% | 484 |

## Marketing action and KPI per segment

| Segment | Who they are | Action | KPI to track |
|---|---|---|---|
| **Champions** | Frequent, recent, high-spending, long-standing customers | VIP / loyalty programme: early access to new ranges, a named account contact for the biggest buyers, free delivery thresholds. Do not discount: they already buy. | Keep their 90-day repurchase rate and revenue per customer at least at today's level; watch for any member drifting into At Risk. |
| **At Risk** | Used to buy regularly, but silent for about 8 months | Win-back before they lapse: a personalised email with the products they bought before plus a time-limited offer, timed for September-October (the seasonal peak from the cohort analysis). | Reactivation rate: share placing an order within 60 days of the campaign. Suggested target: 15-20%; also revenue recovered vs. campaign cost. |
| **New Customers** | First bought only a few months ago, 1-2 orders so far | Onboarding series: thank-you, best-sellers in their first category, and a second-order incentive within 30 days. The cohort analysis shows only ~21% buy again in month 1. | Second-order rate within 60 days. Suggested target: +5 percentage points over the current rate. |
| **Hibernating** | Bought once or twice over a year ago, low spend | Low-cost only: one or two seasonal reminders before Christmas, then stop mailing non-responders. They are many, but bring very little revenue. | Reactivation rate and cost per reactivated customer; mailing cost saved by suppressing non-responders. |
| **Serial Returners** | Return a large share of what they buy | Investigate why they return (damage in transit, wrong descriptions, sizing). Fix the cause, review the return policy for them, and exclude them from discount campaigns. | Return rate (value returned / value bought) down; net revenue per customer up. |

Suggested targets are starting points to agree with the marketing team, not measured effects. Each action should be tested against a control group before rolling it out (see the Day 3 experiment design).
