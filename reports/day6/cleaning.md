# Day 6 - Cleaning rules (Online Retail II)

Raw: 1,067,371 rows, 2009-12-01 to 2011-12-09, revenue 19,287,251 GBP. Rules are applied in this order (counts depend on the order). Code: `src/retail/clean.py`.

| # | Rule | What it removes | Rows removed | Revenue removed (GBP) | Rows left |
|---:|---|---|---:|---:|---:|
| 1 | `exact_duplicates` | Exact duplicate rows (every column identical) | 34,335 | 431,717 | 1,033,036 |
| 2 | `adjustment_invoices` | Invoices starting with 'A' (bad-debt accounting entries) | 6 | -147,614 | 1,033,030 |
| 3 | `cancellations` | Invoices starting with 'C' (cancellations / returns; moved to a separate returns table for the return-rate feature) | 19,104 | -1,462,051 | 1,013,926 |
| 4 | `non_positive_quantity` | Quantity <= 0 on a normal invoice (stock adjustments such as 'damages', 'missing', 'check'; none have a customer) | 3,393 | 0 | 1,010,533 |
| 5 | `non_positive_price` | Price <= 0 (free items and price adjustments) | 2,621 | 0 | 1,007,912 |
| 6 | `non_product_codes` | Service codes, not products: postage, carriage, manual, adjustments, discount, samples, fees, tests, gift vouchers | 4,555 | 821,337 | 1,003,357 |
| 7 | `missing_customer` | No Customer ID: the sale cannot be linked to a customer | 226,761 | 2,575,279 | 776,596 |
| 8 | `wholesale_outliers` | Quantity > 5,000 on one line (extreme wholesale orders; the two largest, 80,995 and 74,215 units, were cancelled at once) | 30 | 294,159 | 776,566 |

**Clean sales:** 776,566 rows (72.8% of raw), 5,852 customers, 36,589 invoices, revenue 16,774,424 GBP.
**Returns table:** 18,390 cancellation lines with a customer (2,572 customers), used for each customer's return rate.

## Why these rules

- **Product codes:** a pattern such as '5 digits + letters' would also delete real products with unusual codes (e.g. `DCGS0058` 'MISO PRETTY GUM', `SP1002` 'KID'S CHALKBOARD/EASEL'). Service codes are therefore listed explicitly after checking each one.
- **Cancellations** are not sales, but they are kept separately: how often a customer returns goods is useful behaviour for segmentation.
- **Missing Customer ID** removes 22.8% of rows but only about 15% of sales revenue. Those sales are real, but they cannot be attributed to a customer, so they cannot be used for cohorts, RFM or CLV.
- **Wholesale outliers:** the two largest lines (80,995 and 74,215 units) were cancelled immediately. Since cancellations are removed from sales, keeping the original lines would make those two customers look like top spenders.
