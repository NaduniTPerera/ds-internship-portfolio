# Day 5 - Hourly demand: series and decomposition

Source: `zone_hourly_demand` (sql/005_zone_hourly_demand.sql). 20 busiest pickup zones Ã— 4,368 hours (Jan 1 - Jun 30, 2024) = 87,360 rows. **Full hour grid**: an hour with no pickups is stored as 0, not left out, so 'same hour yesterday / last week' always refers to the right row.

Decomposition: **MSTL** (statsmodels) with two seasonal periods, 24 h (daily) and 168 h (weekly), robust to outliers. Seasonal strength = share of the (seasonal + remainder) variance explained by that seasonal component.

| Zone | Mean pickups/h | Daily seasonality strength | Weekly seasonality strength | Trend Jan â†’ Jun | Weekday peak hour | Weekend peak hour | Quietest hour | Weekend vs weekday volume |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Midtown Center | 213 | 0.94 | 0.81 | +23% | 18:00 | 17:00 | 03:00 | -41% |
| JFK Airport | 199 | 0.91 | 0.34 | +15% | 16:00 | 22:00 | 04:00 | +1% |
| East Village | 107 | 0.71 | 0.91 | +27% | 22:00 | 01:00 | 05:00 | +118% |

## What the decomposition shows

- **Midtown Center (business):** a very strong daily rhythm with a rush-hour peak, and much less demand at weekends (offices are empty).
- **JFK Airport:** a strong daily rhythm (flight banks) but a **weak weekly** one: flights run every day, so weekends look like weekdays.
- **East Village (nightlife):** the **weekly** pattern dominates. Friday and Saturday nights (around 01:00) are by far the busiest hours, and weekend volume is about double a weekday's.
- **Trend:** demand grows from January to June in all three zones.
- **The remainder shows real events, not just noise:** New Year's Eve (spike on Jan 1), the **daylight-saving change** on 2024-03-10 (the 02:00 hour does not exist in New York local time, so all 20 zones have exactly 0 pickups then), and the Memorial Day weekend dip at the end of May. A forecasting model needs calendar features (holidays) to handle such days.

**Consequence for modelling:** zones behave very differently, so a global model needs the zone as a feature, and both daily (24 h) and weekly (168 h) lags matter.

![Midtown Center](../figures/day5_decomposition_161.png)

![JFK Airport](../figures/day5_decomposition_132.png)

![East Village](../figures/day5_decomposition_79.png)
