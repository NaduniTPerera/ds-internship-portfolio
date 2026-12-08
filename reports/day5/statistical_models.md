# Day 5 - Statistical models (statsforecast, 3 zones)

Fitted on the 8 weeks before the first backtest fold (Apr 7 - Jun 1, 2024). Accuracy: see [`backtest.md`](backtest.md).

| Zone | AutoARIMA selected | MSTL trend model (AutoETS) |
|---|---|---|
| East Village | ARIMA(2,0,0)(0,0,1)[24] | ETS(A,N,N) |
| JFK Airport | ARIMA(5,0,1)(2,1,0)[24] | ETS(M,N,N) |
| Midtown Center | ARIMA(1,0,2)(2,1,0)[24] | ETS(A,N,N) |

**How to read ARIMA(p,d,q)(P,D,Q)[24]:**

- **p** = how many previous hours the model uses directly (autoregression); **q** = how many previous forecast errors it corrects for (moving average).
- **d** = how many times the series is differenced to remove a trend.
- **(P,D,Q)[24]** = the same ideas applied to the value 24 hours earlier (daily seasonality). **D = 1** means the model works with the change from the same hour yesterday, which removes the daily cycle.

**Why two models?** Demand has *two* cycles, daily (24 h) and weekly (168 h). AutoARIMA here only models the daily one (a 168 h seasonal ARIMA is extremely slow to fit), so it cannot know that Saturday night differs from Tuesday night. MSTL removes both cycles first, then lets a simple exponential-smoothing model (chosen automatically by AutoETS, without its own seasonal part) handle the trend.
