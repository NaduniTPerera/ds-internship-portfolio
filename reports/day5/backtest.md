# Day 5 - Backtest: 24-hour-ahead hourly demand, 20 zones

**Setup.** Each day at 00:00 a forecast is made for the next 24 hours. Rolling-origin backtest: 4 folds = the weeks starting June 2, 9, 16 and 23, 2024. For each fold, models train on all data before the fold; every day in the fold is forecast from that day's origin (actuals up to 23:00 the day before). Metrics are averaged over the 4 folds (± = standard deviation of MAE across folds). MASE uses each zone's in-sample seasonal-naive error (168 h) before the fold as its scale, averaged over zones; < 1 means better than seasonal naive normally is.

## All 20 zones

| Method | What it does | MAE | RMSE | WAPE | MASE |
|---|---|---:|---:|---:|---:|
| `lightgbm_tuned` | Global LightGBM, Optuna-tuned | 20.49 ± 1.25 | 32.01 | 13.8% | 0.767 |
| `lightgbm_default` | Global LightGBM, default settings | 21.21 ± 1.30 | 32.74 | 14.3% | 0.795 |
| `seasonal_ma_4w` | Mean of the same hour over the last 4 weeks | 21.75 ± 2.54 | 34.17 | 14.7% | 0.814 |
| `seasonal_naive` | Same hour last week | 27.95 ± 5.80 | 44.29 | 18.8% | 1.054 |
| `moving_average_24h` | Mean of the last 24 hours, flat | 86.90 ± 2.87 | 109.74 | 58.6% | 3.244 |
| `naive` | Last observed hour (23:00 the day before), repeated | 114.84 ± 4.60 | 146.80 | 77.4% | 4.379 |

## Why MAPE is dangerous here

MAPE divides each error by the actual value. The June backtest has **65 hours with 0 pickups**, so MAPE is **undefined** for every method: a forecast of x for a zero hour gives x/0 = ∞, and a forecast of 0 gives 0/0 (not a number). Computing it anyway returns `nan`. Dropping those hours does not fix it: on the remaining hours seasonal naive has MAPE 30%, and the 500 hours with 1-5 pickups alone have MAPE 162%. An error of 3 cars at a quiet hour counts like an error of 300 cars at rush hour. MAPE also punishes over-forecasts more than under-forecasts. **WAPE** (total error ÷ total pickups) and **MASE** handle zeros and weight hours by their real volume.
