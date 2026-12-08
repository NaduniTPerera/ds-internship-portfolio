# Day 6 - Are the segments stable?

Code: `src/retail/stability.py` (logged to MLflow, run `stability`).

## 1. Bootstrap (20 resamples of the customers)

Each resample refits the scaler and K-Means (k = 5), labels all customers, and is compared with the original labels (Adjusted Rand Index: 1 = identical, 0 = chance).

**ARI mean 0.93** (min 0.82, max 0.98, std 0.05).

## 2. A different time window: 10 Jun 2011 vs 10 Dec 2011

4,944 customers exist at both snapshots. **71% keep the same segment name; ARI 0.42.** Customers really do move in 6 months, so this is a mix of model stability and genuine behaviour change. Where customers went (rows = segment in June, columns = segment in December, % of the row):

| June 2011 → | Champions | At Risk | New Customers | Hibernating | Serial Returners |
|---|---:|---:|---:|---:|---:|
| **Champions** | 89% | 11% | 0% | 0% | 0% |
| **At Risk** | 21% | 77% | 0% | 2% | 0% |
| **New Customers** | 7% | 34% | 31% | 28% | 0% |
| **Hibernating** | 1% | 7% | 5% | 87% | 0% |
| **Serial Returners** | 4% | 3% | 0% | 1% | 92% |

**Reading the movements:** the established segments are stable (Champions 89%, Hibernating 87%, Serial Returners 92% keep their segment). 21% of June's At Risk customers became Champions again, which shows win-back is possible. New Customers mostly leave their segment (only 31% stay), which is expected: after 6 months they are no longer new. 34% moved to At Risk, 28% to Hibernating and only 7% to Champions, which supports the onboarding action for new customers.

**Conclusion:** the segmentation is stable. Small changes in the data barely move it (bootstrap ARI 0.93), and the movements over time are explained by customers' real lifecycle rather than by an unstable model.

**Do the segments mean the same thing?** Medians per segment at both snapshots:

| Segment | Recency Jun / Dec | Orders Jun / Dec | Spend Jun / Dec (GBP) | Return rate Jun / Dec |
|---|---|---|---|---|
| Champions | 22 / 19 | 10 / 12 | 3,964 / 4,369 | 1% / 1% |
| At Risk | 199 / 240 | 4 / 3 | 1,059 / 1,050 | 0% / 0% |
| New Customers | 86 / 30 | 1 / 2 | 448 / 588 | 0% / 0% |
| Hibernating | 296 / 407 | 1 / 1 | 187 / 210 | 0% / 0% |
| Serial Returners | 199 / 190 | 2 / 2 | 461 / 657 | 56% / 56% |
