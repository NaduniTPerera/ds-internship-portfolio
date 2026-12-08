# Day 6 - Customer lifetime value per segment

Code: `src/retail/clv.py`. Revenue is net of cancellations (they are not sales). Segments = K-Means k = 5 with the same naming rules as [`segments.md`](segments.md), recomputed at each snapshot.

## Historic CLV (Dec 2009 - Dec 2011)

| Segment | Customers | Total spend (GBP) | Mean per customer | Median per customer | Mean per customer per year |
|---|---:|---:|---:|---:|---:|
| Champions | 1,371 | 12,775,197 | 9,318 | 4,369 | 5,425 |
| At Risk | 1,800 | 2,412,363 | 1,340 | 1,050 | 847 |
| New Customers | 1,209 | 967,943 | 801 | 588 | 1,929 |
| Hibernating | 1,355 | 319,661 | 236 | 210 | 183 |
| Serial Returners | 117 | 299,260 | 2,558 | 657 | 2,087 |

## Forward 6-month estimate (10 Dec 2011 - 9 Jun 2012)

**Method (rate × expected purchases):** for each segment, the share of customers who bought and the average revenue per customer in the 6 months after an earlier snapshot are measured, then applied to today's segment sizes. The earlier snapshot is **10 Dec 2010**, so the rates come from **the same season** (Dec-Jun, without the pre-Christmas peak).

| Segment | Customers | Expected to buy in 6 months | Expected revenue per customer | Expected segment revenue | Gross profit at an assumed 25% margin |
|---|---:|---:|---:|---:|---:|
| Champions | 1,371 | 85% | 2,059 | 2,823,240 | 705,810 |
| At Risk | 1,800 | 45% | 324 | 582,879 | 145,720 |
| New Customers | 1,209 | 36% | 214 | 258,769 | 64,692 |
| Hibernating | 1,355 | 22% | 61 | 82,869 | 20,717 |
| Serial Returners | 117 | 35% | 223 | 26,106 | 6,526 |
| **Total** | 5,852 | | | **3,773,863** | 943,466 |

## Is the method any good? Out-of-time check

Same recipe one step back: rates measured after 10 Jun 2010 (Jun-Dec 2010) are applied to the segments as of 10 Jun 2011, and compared with the revenue those customers actually spent from Jun to Dec 2011.

| Segment | Customers | Predicted (GBP) | Actual (GBP) | Error |
|---|---:|---:|---:|---:|
| Champions | 1,060 | 4,142,023 | 3,263,677 | +27% |
| At Risk | 1,575 | 1,072,845 | 574,079 | +87% |
| New Customers | 1,156 | 692,513 | 409,222 | +69% |
| Hibernating | 1,058 | 237,068 | 63,887 | +271% |
| Serial Returners | 95 | 144,059 | 43,525 | +231% |
| **Total** | 4,944 | 6,288,509 | 4,354,390 | **+44%** |

**The method over-predicts by 44% in this check, so the forward estimate above should be read as an optimistic upper bound.** Two biases pull in opposite directions, and two years of data cannot remove both:

- **History length (pushes predictions up):** at 10 Jun 2010 the data was only 6 months old (2,775 customers), so even 'Hibernating' customers had only been quiet for a few months; 71% of all customers bought in the next 6 months. By 10 Jun 2011 the base (4,944 customers) included many truly inactive customers and only 52% bought. Rates from a young snapshot are too optimistic for an older base.
- **Season (pushes predictions down):** using the *previous* 6 months instead (Dec 2010 - Jun 2011, the quiet season) gives an error of **-31%**, because the predicted period contains the pre-Christmas peak.

The forward estimate uses same-season rates from a 12-month-old snapshot (10 Dec 2010) applied to a 24-month-old base: a smaller history mismatch than in this check, but in the same direction. Averaging the two methods would happen to cancel out here, but choosing it *after* seeing this single check would be fitting to the check. With more history (snapshots of the same age and season), the bias would go away; a BG/NBD model, which uses each customer's own recency and frequency, is the next step.

## Assumptions

1. **Same season, same behaviour:** customers in a segment behave like that segment did one year earlier in the same months. No growth, prices or marketing changes.
2. **Existing customers only:** customers acquired after the snapshot are not included.
3. **Revenue, not profit:** the data has no costs. The profit column uses an **assumed** 25% gross margin, to be replaced with the real margin.
4. **Segments are recomputed** at each snapshot with the same rules, so a segment name means the same kind of customer, even if individual customers move between segments.
5. A probabilistic model (BG/NBD + Gamma-Gamma) would give each *customer* their own expected purchases; the segment-rate method is simpler and easy to explain.
