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

## The 3 example zones (Midtown Center, JFK Airport, East Village)

`auto_arima`, `mstl_ets` ran on these 3 zones only; every method is scored here on the same 3 zones.

| Method | What it does | MAE | RMSE | WAPE | MASE |
|---|---|---:|---:|---:|---:|
| `lightgbm_tuned` | Global LightGBM, Optuna-tuned | 27.16 ± 2.27 | 42.92 | 14.9% | 0.831 |
| `lightgbm_default` | Global LightGBM, default settings | 27.57 ± 2.02 | 43.56 | 15.1% | 0.846 |
| `seasonal_ma_4w` | Mean of the same hour over the last 4 weeks | 27.63 ± 3.56 | 44.02 | 15.2% | 0.841 |
| `seasonal_naive` | Same hour last week | 34.98 ± 7.26 | 55.57 | 19.1% | 1.077 |
| `mstl_ets` | MSTL (24 h + 168 h seasonality) + AutoETS trend (statsforecast) | 39.34 ± 6.54 | 54.68 | 21.6% | 1.235 |
| `auto_arima` | AutoARIMA with 24 h seasonality (statsforecast) | 57.29 ± 1.72 | 81.73 | 31.5% | 1.811 |
| `moving_average_24h` | Mean of the last 24 hours, flat | 112.94 ± 2.23 | 144.93 | 62.0% | 3.482 |
| `naive` | Last observed hour (23:00 the day before), repeated | 153.08 ± 5.28 | 190.11 | 84.1% | 4.902 |

## Why the statistical models lose here

On the 3 zones, MSTL + ETS (MASE 1.24) and AutoARIMA (MASE 1.81) are worse than plain seasonal naive (MASE 1.08), while the global LightGBM is the best method. Selected models and orders: [`statistical_models.md`](statistical_models.md).

- **AutoARIMA** only models the daily (24 h) cycle, by design (a 168 h seasonal ARIMA is too slow to fit). It cannot tell a Saturday night from a Tuesday night, which matters a lot in nightlife and business zones.
- **MSTL + ETS** handles both cycles, but the selected trend models are flat (ETS with no trend), and the daily and weekly shapes are averaged over 8 weeks of history and refitted once a week. Holidays and changing early-summer patterns get smoothed out.
- **LightGBM** sees the most recent same-hour values directly (lags 24, 168, 336 h and the 4-week same-hour mean), learns from all 20 zones at once, and knows the holiday calendar.

A more sophisticated method is not automatically better: the seasonal baselines set a high bar, and only the global LightGBM beat it.

## Why MAPE is dangerous here

MAPE divides each error by the actual value. The June backtest has **65 hours with 0 pickups**, so MAPE is **undefined** for every method: a forecast of x for a zero hour gives x/0 = ∞, and a forecast of 0 gives 0/0 (not a number). Computing it anyway returns `nan`. Dropping those hours does not fix it: on the remaining hours seasonal naive has MAPE 30%, and the 500 hours with 1-5 pickups alone have MAPE 162%. An error of 3 cars at a quiet hour counts like an error of 300 cars at rush hour. MAPE also punishes over-forecasts more than under-forecasts. **WAPE** (total error ÷ total pickups) and **MASE** handle zeros and weight hours by their real volume.
