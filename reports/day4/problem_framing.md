# Day 4 - Problem framing: late-delivery risk model

**Business goal.** When an order is placed, predict whether it will arrive **after the
delivery date shown to the customer**, so the company can act early: send a proactive
message, upgrade shipping, or prioritise the shipment.

**Target.** `is_late = 1` if the order's delivery date is after its estimated delivery date
(same definition as Day 3: arriving on the estimated day counts as on time). About 6.8% of
delivered orders are late, so the classes are imbalanced.

**Prediction moment.** When the order is **approved** (`order_approved_at`, a median of 20
minutes after purchase; the purchase time is used for the 14 orders without one). Only
information that exists at that moment may be used.

**Population.** Delivered orders, because only they have a known outcome (96,470 orders,
Sept 2016 to Aug 2018). The data snapshot runs to 2018-10-17, so even the last orders had
time to arrive (95% arrive within 29 days). Only about 1% of each month's orders are
still open, so end-of-data censoring is small.

## Features

| Allowed (known at approval) | Leakage (known only later) - NOT allowed |
|---|---|
| Estimated delivery date → **promised days** | Actual delivery date, `days_late`, `delivery_days` |
| Purchase weekday, hour, month | Carrier handover date (median 2.2 days after purchase) |
| Customer state / city / zip → location | Order status (it changes to "delivered" later) |
| Seller state / zip → location → **seller-customer distance** | Anything from **reviews** (score, comments, review dates) |
| Products: category, weight, size, photos | Payments made *after* approval (refunds, later instalments) |
| Order: number of items and sellers, price, freight, freight/price ratio | Any statistic computed with *future* orders, e.g. a seller's late rate over the whole dataset |
| **Seller's historical late rate**, computed only from that seller's orders that were **already delivered** before this order was approved | The seller's late rate including orders still in transit at approval time |

**Why the seller history needs care.** A seller's late rate over the whole dataset
includes orders delivered *after* the current order was placed, which is the future. Even
"orders purchased earlier" is not enough: an earlier order still on its way has no known
outcome yet. So the rate uses only orders whose **delivery date is before** the current
order's approval time. Sellers with no history get the overall historical rate (and a
"no history" flag).

**Why leakage matters.** A leaking feature makes the model look excellent in testing,
because it secretly sees the answer, and then fail in production, where that information
does not exist yet.

## Evaluation

- **Time-based split** (train on older orders, validate on the next period, test on the
  most recent). The late rate moves a lot over time (1-19% per month), so a random split
  would mix future and past and overstate performance.
- **Metrics:** PR-AUC and ROC-AUC, precision, recall and F1 at the chosen threshold, and
  calibration. Accuracy is misleading: predicting "never late" is about 93% accurate and
  useless.
- **Business cost:** missed late order (false negative) = 30 BRL; unneeded message or
  upgrade (false positive) = 5 BRL. The threshold is chosen to minimise total cost on
  validation, then checked on test.
