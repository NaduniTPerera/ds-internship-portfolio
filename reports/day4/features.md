# Day 4 - Features

96,470 delivered orders, 25 features, target `is_late` (6.8% late). Code: `src/delivery_model/features.py`, `sql/olist/003_model_base.sql`.

| Feature | Type | Definition |
|---|---|---|
| `distance_km` | numeric | Haversine distance between seller and customer zip centroids (geolocation points outside Brazil removed) |
| `distance_missing` | binary | 1 if a zip has no coordinates (0.49% of orders) |
| `promised_days` | numeric | Estimated delivery date - approval time, in days |
| `freight_price_ratio` | numeric | Freight / price of the order |
| `price`, `freight` | numeric | Order totals (BRL) |
| `weight_g`, `volume_cm3` | numeric | Sum over the order's items (product dimensions) |
| `n_items`, `n_products`, `n_sellers` | numeric | Size of the order |
| `seller_hist_orders` | numeric | Seller's orders delivered *before* this approval |
| `seller_hist_late_rate` | numeric | Late rate of those orders, smoothed toward the overall known late rate with 10 pseudo-orders |
| `route_hist_days` | numeric | Average delivery time (days) of earlier deliveries on the same seller-state → customer-state route, completed before this approval (smoothed with 20 pseudo-orders) |
| `slack_days` | numeric | `promised_days` - `route_hist_days`: how generous the promise is compared with what the route normally takes |
| `route_hist_late_rate` | numeric | Late rate of earlier completed deliveries on the same route (smoothed) |
| `recent_late_rate_30d` | numeric | Late rate of ALL deliveries completed in the 30 days before this approval (current conditions) |
| `seller_is_new` | binary | 1 if the seller has no delivered history yet (5.3% of orders) |
| `same_state` | binary | Seller and customer in the same state |
| `purchase_hour` | numeric | Hour of purchase (0-23) |
| `purchase_weekday`, `purchase_month` | categorical | Day of week, month |
| `category` | categorical | Category of the most expensive item (English) |
| `seller_state`, `customer_state` | categorical | States |

## Why the seller history is computed point-in-time

A seller's late rate over the *whole* dataset would include orders delivered after the order being predicted, which is information from the future. The model would look better in testing than it can ever be in production. Here, each order only sees the seller's orders whose **delivery date is before the order's approval time**. Orders that were bought earlier but still in transit are excluded too, because their outcome was not known yet.

Sanity check: does the point-in-time seller history relate to lateness?

| Seller historical late rate | Orders | Actual late rate |
|---|---:|---:|
| (-0.001, 0.04] | 52,142 | 6.0% |
| (0.04, 0.07] | 25,890 | 7.5% |
| (0.07, 0.1] | 10,468 | 8.3% |
| (0.1, 0.2] | 7,339 | 7.2% |
| (0.2, 1.0] | 631 | 8.4% |

The relationship is real but weak (about 6% to 8%). Lateness depends strongly on *when* an order is placed (the late rate ranged from 1% to 19% per month), and those surges hit all sellers at once. The model shows how much the feature adds.

Note: 6 orders have negative `promised_days` (approved after their estimated date had already passed). This is real information at approval time, so they are kept.

## Feature profile (Day 2 profiler)

| column | dtype | rows | nulls | null_pct | distinct | min | max | top_values |
|---|---|---|---|---|---|---|---|---|
| distance_km | float64 | 96,470 | 477 | 0.49 | 90,272 | 0.00 | 3,399.19 | NULL (0.5%), 0.00 (0.0%), 10.54 (0.0%) |
| promised_days | float64 | 96,470 | 0 | 0.0 | 89,858 | -6.66 | 153.58 | 21.38 (0.0%), 23.30 (0.0%), 21.03 (0.0%) |
| freight_price_ratio | float64 | 96,470 | 0 | 0.0 | 43,616 | 0.00 | 21.45 | 0.00 (0.3%), 0.29 (0.3%), 0.22 (0.2%) |
| price | float64 | 96,470 | 0 | 0.0 | 7,435 | 0.85 | 13,440.00 | 59.90 (1.7%), 69.90 (1.6%), 49.90 (1.4%) |
| freight | float64 | 96,470 | 0 | 0.0 | 7,476 | 0.00 | 1,794.96 | 15.10 (3.0%), 7.78 (1.9%), 14.10 (1.5%) |
| weight_g | float64 | 96,470 | 16 | 0.02 | 2,859 | 0.00 | 184,400.00 | 200.00 (5.5%), 150.00 (4.3%), 250.00 (3.8%) |
| volume_cm3 | float64 | 96,470 | 16 | 0.02 | 6,262 | 168.00 | 1,476,000.00 | 8,000.00 (2.3%), 352.00 (1.4%), 816.00 (1.0%) |
| n_items | int64 | 96,470 | 0 | 0.0 | 17 | 1 | 21 | 1 (90.0%), 2 (7.7%), 3 (1.4%) |
| n_products | int64 | 96,470 | 0 | 0.0 | 8 | 1 | 8 | 1 (96.7%), 2 (2.9%), 3 (0.3%) |
| n_sellers | int64 | 96,470 | 0 | 0.0 | 5 | 1 | 5 | 1 (98.7%), 2 (1.3%), 3 (0.1%) |
| seller_hist_orders | float64 | 96,470 | 0 | 0.0 | 1,595 | 0.00 | 1,780.00 | 0.00 (5.3%), 1.00 (3.1%), 2.00 (2.4%) |
| seller_hist_late_rate | float64 | 96,470 | 0 | 0.0 | 84,508 | 0.00 | 0.42 | 0.00 (0.3%), 0.00 (0.1%), 0.01 (0.0%) |
| purchase_hour | int32 | 96,470 | 0 | 0.0 | 24 | 0 | 23 | 16 (6.7%), 11 (6.6%), 14 (6.6%) |
| route_hist_days | float64 | 96,470 | 256 | 0.27 | 65,060 | 6.30 | 25.36 | NULL (0.3%), 8.07 (0.1%), 8.09 (0.1%) |
| slack_days | float64 | 96,470 | 256 | 0.27 | 95,955 | -16.06 | 141.40 | NULL (0.3%), 8.93 (0.0%), 9.75 (0.0%) |
| route_hist_late_rate | float64 | 96,470 | 256 | 0.27 | 64,750 | 0.00 | 0.27 | NULL (0.3%), 0.04 (0.1%), 0.04 (0.1%) |
| recent_late_rate_30d | float64 | 96,470 | 256 | 0.27 | 23,965 | 0.00 | 0.25 | 0.00 (2.2%), NULL (0.3%), 0.04 (0.2%) |
| category | str | 96,470 | 0 | 0.0 | 74 | agro_industry_and_commerce | watches_gifts | bed_bath_table (9.5%), health_beauty (8.9%), sports_leisure (7.8%) |
| seller_state | str | 96,470 | 0 | 0.0 | 22 | AM | SP | SP (70.9%), MG (7.9%), PR (7.7%) |
| customer_state | str | 96,470 | 0 | 0.0 | 27 | AC | TO | SP (42.0%), RJ (12.8%), MG (11.8%) |
| purchase_weekday | str | 96,470 | 0 | 0.0 | 7 | Fri | Wed | Mon (16.3%), Tue (16.1%), Wed (15.6%) |
| purchase_month | str | 96,470 | 0 | 0.0 | 12 | 01 | 12 | 08 (10.9%), 05 (10.7%), 07 (10.4%) |
| same_state | int64 | 96,470 | 0 | 0.0 | 2 | 0 | 1 | 0 (64.0%), 1 (36.0%) |
| seller_is_new | int64 | 96,470 | 0 | 0.0 | 2 | 0 | 1 | 0 (94.7%), 1 (5.3%) |
| distance_missing | int64 | 96,470 | 0 | 0.0 | 2 | 0 | 1 | 0 (99.5%), 1 (0.5%) |
