# Day 4 - Late-delivery risk model: results

Framing: [`problem_framing.md`](problem_framing.md). Features: [`features.md`](features.md). Code: `src/delivery_model/`. Every run is tracked in MLflow (experiment `late_delivery_risk`); the selected model is registered as `late_delivery_model` version 2 and is the current `champion` (feature set v2).

## 1. Time-based split

| Split | From | To | Orders | Late | Late rate |
|---|---|---|---:|---:|---:|
| train | 2016-09-15 | 2017-12-31 | 43,636 | 2,455 | 5.6% |
| val | 2018-01-01 | 2018-04-30 | 27,249 | 2,953 | 10.8% |
| test | 2018-05-01 | 2018-08-29 | 25,585 | 1,126 | 4.4% |

**Why not a random split?** The model will score *future* orders. A random split mixes orders from the same weeks into training and evaluation, so the model learns each period's conditions and is graded on that same period. Measured with the same LightGBM model: ROC-AUC **0.799 with a random split** vs **0.655 with the time split**. The random split overstates performance. The late rate also changes from period to period (5.6% → 10.8% → 4.4%), which only a time split reveals.

## 2. Model comparison (validation, Jan-Apr 2018)

Each model's threshold is the one that minimises the business cost on validation (Task 6). Sorted by cost.

| Model | class_weight | ROC-AUC | PR-AUC | Brier | Accuracy @0.5 | Threshold | Precision | Recall | F1 | Cost (BRL) | Savings vs no model |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random_forest | balanced | 0.693 | 0.242 | 0.1743 | 0.788 | 0.493 | 0.24 | 0.49 | 0.33 | 67,560 | 21,030 |
| random_forest | none | 0.671 | 0.231 | 0.0941 | 0.892 | 0.114 | 0.27 | 0.37 | 0.31 | 70,565 | 18,025 |
| logistic_regression | none | 0.698 | 0.224 | 0.0985 | 0.892 | 0.047 | 0.22 | 0.46 | 0.30 | 71,655 | 16,935 |
| lightgbm | balanced | 0.681 | 0.216 | 0.1214 | 0.853 | 0.382 | 0.23 | 0.42 | 0.29 | 72,675 | 15,915 |
| logistic_regression | balanced | 0.671 | 0.197 | 0.1569 | 0.801 | 0.446 | 0.20 | 0.43 | 0.27 | 76,315 | 12,275 |
| lightgbm | none | 0.655 | 0.175 | 0.0979 | 0.892 | 0.061 | 0.19 | 0.43 | 0.26 | 78,405 | 10,185 |
| dummy | none | 0.500 | 0.108 | 0.0993 | 0.892 | 1.000 | 0.00 | 0.00 | 0.00 | 88,590 | 0 |

![PR curves](../figures/day4_pr_curves.png)

**Why accuracy is misleading here:** the dummy model that always says 'on time' has **89.2% accuracy** and catches zero late orders. Because only 10.8% of validation orders are late, accuracy rewards ignoring them. PR-AUC (no-skill level = the late rate) and the business cost measure what matters.

**class_weight='balanced' vs no weighting:**

- logistic_regression: PR-AUC 0.224 → 0.197, Brier 0.0985 → 0.1569, best threshold 0.047 → 0.446
- random_forest: PR-AUC 0.231 → 0.242, Brier 0.0941 → 0.1743, best threshold 0.114 → 0.493
- lightgbm: PR-AUC 0.175 → 0.216, Brier 0.0979 → 0.1214, best threshold 0.061 → 0.382

Weighting tells the model that late orders matter about 15 times more. Its clearest effect is on the **probabilities**: they move far above the real late rate (average Brier score 0.0968 → 0.1508), so the best threshold moves up too. Its effect on *ranking* is smaller (average PR-AUC 0.210 → 0.218). Because the threshold is tuned on cost afterwards, either way can work; unweighted models keep probabilities that mean what they say.

![Calibration](../figures/day4_calibration.png)

## 3. Business threshold (Task 6)

False negative (missed late order) = 30 BRL; false positive (unneeded message) = 5 BRL. For perfectly calibrated probabilities the best threshold would be 5 / (5 + 30) = 0.143: flag an order when the expected cost of missing it is higher than the cost of a message.

**Selected model: random_forest_balanced** (lowest validation cost). Threshold chosen on validation: **0.493**.

![Cost curve](../figures/day4_cost_curve.png)

| Period | Late rate | Cost: no model | Cost: message everyone | Cost: model | **Savings vs no model** | Flagged orders | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation (Jan-Apr 2018) | 10.8% | 88,590 | 121,480 | 67,560 | **21,030 BRL (24%)** | 21.8% | 0.24 | 0.49 | 0.33 |
| **Test (May-Aug 2018)** | 4.4% | 33,780 | 122,295 | 43,270 | **-9,490 BRL (-28%)** | 14.8% | 0.07 | 0.24 | 0.11 |

Test ROC-AUC 0.634, PR-AUC 0.064 (no-skill 0.044).

![Test confusion matrix](../figures/day4_confusion_test.png)

## 4. What drives the predictions (permutation importance, validation)

Each feature is shuffled in turn and the drop in validation PR-AUC is measured (5 repeats). Bigger drop = the model relies on it more.

| Feature | Drop in PR-AUC |
|---|---:|
| `slack_days` | 0.0358 ± 0.0017 |
| `customer_state` | 0.0336 ± 0.0021 |
| `route_hist_days` | 0.0223 ± 0.0028 |
| `promised_days` | 0.0070 ± 0.0012 |
| `recent_late_rate_30d` | 0.0066 ± 0.0006 |
| `same_state` | 0.0065 ± 0.0009 |
| `route_hist_late_rate` | 0.0055 ± 0.0016 |
| `seller_state` | 0.0048 ± 0.0015 |
| `freight` | 0.0045 ± 0.0015 |
| `purchase_hour` | 0.0007 ± 0.0006 |

![Feature importance](../figures/day4_feature_importance.png)

## 5. Iteration history (from MLflow)

The selected model of each feature set. The test period was looked at for v1; v2 was then chosen using validation only, the same way.

| Feature set | Selected model | Validation cost | Test cost | Test cost, no model | Test savings |
|---|---|---:|---:|---:|---:|
| v1 | random_forest_balanced | 73,870 | 38,625 | 33,780 | -4,845 |
| v2 | random_forest_balanced | 67,560 | 43,270 | 33,780 | -9,490 |

**What changed in v2:** v1 used only the handbook features. On the calm test period (4.4% late) it cost *more* than doing nothing, and even its best possible threshold saved only 15 BRL. It had no feature describing *current conditions*, so its predictions could not drop when lateness dropped. v2 adds the route's typical delivery time, the slack between promise and that typical time, and the late rate of the last 30 days, all computed only from deliveries completed before approval.

**Why the test period loses money, and what to do about it:** see [`test_diagnosis.md`](test_diagnosis.md) (`uv run python -m delivery_model.diagnose`).

## 6. Limitations and next steps

- **The late rate drifts** (5.6% in training, 10.8% in validation, 4.4% in test). A threshold tuned in a high-lateness period flags more orders than needed in a calmer one. In production: monitor the late rate and retrain or re-tune regularly.
- **Label delay:** an order's label is only known after delivery. The training set's last orders were delivered in early 2018, after the validation period started. A production pipeline should only train on orders that are already delivered.
- **External events** (strikes, holidays, weather) drive many late deliveries and are not in the data. A calendar or logistics-status feed would help most.
