# Day 4 - Why the model does not save money in the test period

Champion: `late_delivery_model` version 2 (random_forest_balanced, feature set v2). The test period is used here only to *evaluate*, never to choose.

Test period (May-Aug 2018): 4.4% late. Cost of doing nothing: 33,780 BRL.

## 1. Could any threshold have worked?

| Model | Mean predicted risk (val → test) | Validation threshold | Test cost at that threshold | Best threshold in hindsight | Best possible test cost | Best possible saving |
|---|---|---:|---:|---:|---:|---:|
| lightgbm | 0.049 → 0.066 | 0.061 | 58,125 | 0.360 | 33,615 | 165 |
| logistic_regression | 0.037 → 0.029 | 0.047 | 41,040 | 0.305 | 33,705 | 75 |
| logistic_regression_balanced | 0.342 → 0.296 | 0.446 | 41,530 | 0.908 | 33,745 | 35 |
| random_forest_balanced | 0.391 → 0.396 | 0.493 | 43,270 | 0.724 | 33,770 | 10 |
| random_forest | 0.073 → 0.086 | 0.114 | 44,120 | 0.228 | 33,775 | 5 |
| lightgbm_balanced | 0.252 → 0.250 | 0.382 | 46,555 | 1.000 | 33,780 | 0 |

Even with hindsight, the best any model could save on test is **165 BRL (0.5%)**.

**Why:** a message (5 BRL) is only worth sending when the chance that the order is late is above 5 / (5 + 30) = 14.3%. In the calm test period only 4.4% of orders are late, and with the information available at approval time the model finds almost no orders that risky. The mean predicted risk also barely moves between the stormy validation period (10.8% late) and the calm test period, so a threshold tuned in the storm flags far too many orders in the calm.

## 2. Sensitivity: what if a proactive message were cheaper?

Threshold re-chosen **on validation** for each message cost, then applied to test.

| Cost of an unneeded message (BRL) | Threshold (from validation) | Validation saving vs no model | Test cost (no model: 33,780) | Test saving |
|---:|---:|---:|---:|---:|
| 5 | 0.493 | 21,030 | 43,270 | -9,490 |
| 2 | 0.321 | 42,254 | 40,134 | -6,354 |
| 1 | 0.183 | 64,509 | 24,276 | 9,504 |
| 0.5 | 0.133 | 76,450 | 12,228 | 21,552 |

## 3. Recommendation

1. **Do not run the 5 BRL intervention on every order all the time.** In calm periods, doing nothing is about as good as anything the model can do.
2. **Use it as a surge alert.** When lateness is high (like Jan-Apr 2018), the model saved about 24% of the cost on validation. Monitor the recent late rate and switch the proactive messages on when it rises.
3. **Cheaper actions change the answer.** With an unneeded message costing 1 BRL or less (for example an automatic email or push notification instead of a shipping upgrade), the same model saves 9,504 BRL (28%) even in the calm test period. The cheaper the action, the more orders it is worth flagging.
4. **Use the ranking for operations.** Even when messages do not pay off, the risk score (ROC-AUC about 0.65-0.70) can still order shipments for priority handling.
5. **Re-tune and monitor.** Re-choose the threshold regularly on recent data, and add features about external conditions (holidays, strikes, carrier capacity), which drive most late deliveries.
