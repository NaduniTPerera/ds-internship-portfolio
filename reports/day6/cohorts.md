# Day 6 - Cohort retention

24 monthly cohorts (5,824 customers). Activity up to 2011-11 (December 2011 is only 9 days long, so it is excluded). Retention = share of the cohort that bought in that month (not cumulative). Code: `src/retail/cohort.py`.

![Retention heatmap](../figures/day6_cohort_retention.png)

## Average retention (size-weighted, excluding the Dec 2009 cohort)

| Months after first purchase | 1 | 2 | 3 | 6 | 12 |
|---|---:|---:|---:|---:|---:|
| Share of the cohort buying in that month | 21.0% | 21.5% | 21.1% | 18.4% | 18.4% |

## What happens to cohorts

- **After month 1:** most new customers never come back soon. Only about 21% of a cohort buys again in its second month (range 9%-32% across cohorts). The biggest loss happens right after the first order.
- **By month 3:** retention settles around 21%. Customers still buying at this point are the start of a loyal base.
- **By month 6:** about 18% buy in that month, and month 12 is similar (18%). After the first months the curve flattens: customers who stay tend to keep buying.
- **Seasonality (when customers come back):** repeat buying peaks before Christmas for this gift retailer. Average retention in a given calendar month: November 25%, October 22%, versus January 11%.
- **Seasonality (when customers were won):** customers acquired in the Christmas peak retain worst: December cohorts 9% in month 1, November cohorts 17% in month 1 and 10% in month 3. Many are one-off gift buyers. September/October cohorts look strong in month 1 (25%/29%) only because their month 1 falls in the October-November peak; by month 3 they drop to 13%/13%. Month-1 retention therefore partly measures *when* month 1 falls, not only customer quality.
- **Dec 2009 cohort (951 customers):** month-1 retention 35%, month-12 38%, much higher than later cohorts. It is not a better cohort: the data starts in Dec 2009, so it contains established customers who first bought earlier. That is why it is excluded from the averages.
- **Cohort size:** new-customer cohorts shrink over time (median 188 new customers per month after Dec 2009).
