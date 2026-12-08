# Day 7 - Monitoring: training data vs the 'new' months

Model `late_delivery_model` version 1 (champion). Reference = training data (Sept 2016 - Dec 2017); current = the 'new' months (May - Aug 2018), treated as production traffic. Drift is measured with Evidently 0.7 (Wasserstein distance for numbers, Jensen-Shannon for categories, threshold 0.1). Labels (delivered late or not) are available for these months, so performance can be checked too.

Interactive report: `reports/day7/monitoring/drift_all_months.html` (about 5 MB, not in git; regenerate it with the commands in the README and open it in a browser). Code: `src/serving/monitor_prep.py` (data) and `monitoring/drift_report.py` (Evidently, isolated environment).

## Results

| Period | Orders | Late rate | Drifted features | Drifted (no calendar) | Prediction drift (distance) | PR-AUC | PR-AUC / no-skill | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *training (reference)* | 43,636 | 5.6% | | | | 0.450 | 8.0x | 0.940 |
| *validation baseline* | | | | | | 0.242 | | 0.693 |
| all new months | 25,585 | 4.4% | 44% | 42% | 0.45 | 0.064 | 1.4x | 0.634 |
| 2018-05 | 6,940 | 6.5% | 48% | 46% | 0.46 | 0.130 | 2.0x | 0.685 |
| 2018-06 | 6,094 | 1.2% | 44% | 42% | 0.35 | 0.072 | 6.2x | 0.778 |
| 2018-07 | 6,047 | 3.2% | 44% | 42% | 0.44 | 0.051 | 1.6x | 0.619 |
| 2018-08 | 6,504 | 6.3% | 52% | 50% | 0.61 | 0.056 | 0.9x | 0.482 |

**Most drifted features (all new months):**

| Feature | Method | Distance | Drifted |
|---|---|---:|---|
| `seller_hist_late_rate` | Wasserstein distance (normed) | 2.242 | yes |
| `route_hist_late_rate` | Wasserstein distance (normed) | 2.113 | yes |
| `recent_late_rate_30d` | Wasserstein distance (normed) | 1.953 | yes |
| `seller_hist_orders` | Wasserstein distance (normed) | 0.889 | yes |
| `slack_days` | Wasserstein distance (normed) | 0.646 | yes |
| `purchase_month` | Jensen-Shannon distance | 0.552 | yes |
| `route_hist_days` | Wasserstein distance (normed) | 0.478 | yes |
| `promised_days` | Wasserstein distance (normed) | 0.467 | yes |

## Alerts

| Period | Level | Rule | Value |
|---|---|---|---|
| all new months | **ALERT** | data drift share > 30% | 44% (42% without calendar) |
| all new months | **WARN** | prediction drift | distance 0.45 (threshold 0.1) |
| all new months | **ALERT** | PR-AUC drop > 0.05 | 0.064 vs 0.242 (drop 0.179) |
| 2018-05 | **ALERT** | data drift share > 30% | 48% (46% without calendar) |
| 2018-05 | **WARN** | prediction drift | distance 0.46 (threshold 0.1) |
| 2018-05 | **ALERT** | PR-AUC drop > 0.05 | 0.130 vs 0.242 (drop 0.112) |
| 2018-06 | **ALERT** | data drift share > 30% | 44% (42% without calendar) |
| 2018-06 | **WARN** | prediction drift | distance 0.35 (threshold 0.1) |
| 2018-06 | **ALERT** | PR-AUC drop > 0.05 | 0.072 vs 0.242 (drop 0.170) |
| 2018-07 | **ALERT** | data drift share > 30% | 44% (42% without calendar) |
| 2018-07 | **WARN** | prediction drift | distance 0.44 (threshold 0.1) |
| 2018-07 | **ALERT** | PR-AUC drop > 0.05 | 0.051 vs 0.242 (drop 0.191) |
| 2018-08 | **ALERT** | data drift share > 30% | 52% (50% without calendar) |
| 2018-08 | **WARN** | prediction drift | distance 0.61 (threshold 0.1) |
| 2018-08 | **ALERT** | PR-AUC drop > 0.05 | 0.056 vs 0.242 (drop 0.186) |

## How to read these alerts

- **Data drift is large.** 11 of 25 features drifted; the biggest are the history-based ones (`recent_late_rate_30d`, `route_hist_days`, `route_hist_late_rate`, `seller_hist_late_rate`, `seller_hist_orders`), which grow and shift over time by construction. `purchase_month` always differs between two periods, so the share is also shown without it.
- **PR-AUC depends on the late rate.** Its no-skill level equals the late rate, which was 5.6% in training and 10.8% in validation but 1.2%-6.5% in these months. So the table also shows PR-AUC relative to no-skill, and ROC-AUC, which does not depend on the late rate.
- **2018-06: the PR-AUC alert is mostly a base-rate effect.** ROC-AUC there is at or above the validation level (0.693); the model still ranks orders well, there are just very few late orders.
- **2018-08: the model is no better than random** (ROC-AUC 0.482; PR-AUC / no-skill 0.9x). This is a real performance failure: retrain.
- **Training scores are not a fair benchmark:** ROC-AUC 0.940 on the training data itself (the forest has seen those orders). The validation baseline is the honest comparison.

## Alert rules (production)

| Signal | Check | Rule | Action |
|---|---|---|---|
| Data drift | Weekly, on the last 7 days of predictions_log | Drifted share > 30% for 2 weeks in a row (excluding calendar features) | Open an investigation ticket |
| Prediction drift | Weekly | Distance > 0.1 | Warning; review together with the late rate |
| Performance | Monthly, when labels arrive (~4 weeks after approval) | PR-AUC drop > 0.05 vs validation **and** ROC-AUC drop > 0.03 | Trigger retraining (below) |
| Late-rate shift | Weekly | Late rate outside the training range (e.g. < 3% or > 15%) | Re-tune the decision threshold (Day 4: costs depend on the late rate) |
| Service health | Continuous | p95 latency > 200 ms or error rate > 1% | Page on-call |

## Retraining policy

1. **Scheduled:** retrain monthly on a rolling window (e.g. the last 12 months of delivered orders), even without alerts.
2. **Triggered:** retrain early when the performance rule fires, or when data drift persists for 2 weeks.
3. **Only delivered orders:** a training set may only contain orders whose outcome is known (label delay), with point-in-time features (Day 4).
4. **Gate:** the new model must beat the current champion on the latest time-based validation window by business cost (Day 4), with no worse calibration.
5. **Release:** register as a new version, run it in **shadow** (log its predictions next to the champion's) for one week, then move the `champion` alias. Rollback = point the alias back to the previous version; the API reloads on restart.
6. **Threshold:** re-choose the decision threshold on the newest validation month every time, because the best threshold depends on the late rate.
