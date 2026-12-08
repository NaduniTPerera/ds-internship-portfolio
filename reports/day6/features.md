# Day 6 - Customer features (RFM + behaviour)

5,852 customers. Snapshot: the day after the last purchase (2011-12-10). Code: `src/retail/features.py`.

| Feature | Definition |
|---|---|
| `recency_days` | Days from the last purchase to the snapshot |
| `frequency` | Number of distinct invoices (orders) |
| `monetary` | Total spend (GBP) |
| `avg_basket_value` | Spend per order (monetary / frequency) |
| `distinct_products` | Number of different products bought |
| `return_rate` | Value of cancelled/returned lines ÷ value bought (capped at 1) |
| `tenure_days` | Days from the first purchase to the snapshot |

## Skew before and after the transform

Clustering uses distances, so a few very large customers would dominate raw values. `recency_days`, `frequency`, `monetary`, `avg_basket_value`, `distinct_products`, `return_rate` are log1p-transformed; then every feature is standardised (mean 0, standard deviation 1). Skewness near 0 = symmetric.

| Feature | Median | Mean | Max | Skewness (raw) | Skewness (used for clustering) |
|---|---:|---:|---:|---:|---:|
| `recency_days` | 95.00 | 199.80 | 738.00 | 0.9 | -0.55 |
| `frequency` | 3.00 | 6.25 | 373.00 | 12.0 | 1.00 |
| `monetary` | 855.58 | 2,866.44 | 580,987.04 | 26.2 | 0.25 |
| `avg_basket_value` | 277.65 | 364.70 | 14,844.77 | 13.7 | -0.10 |
| `distinct_products` | 45.00 | 82.19 | 2,546.00 | 6.2 | -0.26 |
| `return_rate` | 0.00 | 0.03 | 1.00 | 6.9 | 5.88 |
| `tenure_days` | 529.00 | 473.54 | 738.00 | -0.6 | -0.62 |

Customers with at least one return: 43%. One-order customers: 28%.
