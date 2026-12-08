# Day 5 - Explaining the demand model with SHAP

Tuned global LightGBM (objective `tweedie`), trained on data before June 16 and explaining all 20 zones for the week June 16-22, 2024 (3,360 forecasts). Values are in log(pickups): a contribution of +0.2 multiplies the forecast by e^0.2 ≈ 1.22.

## Global importance

| Rank | Feature | Mean \|SHAP\| |
|---:|---|---:|
| 1 | `lag_168` | 0.376 |
| 2 | `same_hour_mean_4w` | 0.260 |
| 3 | `lag_24` | 0.159 |
| 4 | `lag_336` | 0.138 |
| 5 | `hour` | 0.074 |
| 6 | `lag_48` | 0.030 |
| 7 | `last_obs` | 0.028 |
| 8 | `day_of_week` | 0.027 |
| 9 | `zone_id` | 0.024 |
| 10 | `is_holiday` | 0.020 |

![Importance](../figures/day5_shap_importance.png)

![Beeswarm](../figures/day5_shap_beeswarm.png)

## Two single forecasts

**Midtown Center, Juneteenth (holiday), 18:00:** forecast **465** pickups, actual **369**. Starting point (average forecast) 83.

| Feature | Value at forecast time | Effect on the forecast |
|---|---|---:|
| `lag_168` | 589.0 | ×1.81 |
| `same_hour_mean_4w` | 590.0 | ×1.71 |
| `lag_24` | 700.0 | ×1.43 |
| `lag_336` | 656.0 | ×1.24 |
| `is_holiday` | 1 | ×0.84 |
| `hour` | 18 | ×1.06 |

![Midtown Center](../figures/day5_shap_case_161.png)

**East Village, Saturday, 01:00:** forecast **352** pickups, actual **613**. Starting point (average forecast) 83.

| Feature | Value at forecast time | Effect on the forecast |
|---|---|---:|
| `lag_168` | 549.0 | ×1.73 |
| `same_hour_mean_4w` | 478.8 | ×1.66 |
| `lag_336` | 540.0 | ×1.24 |
| `last_obs` | 307.0 | ×1.12 |
| `roll_std_24` | 67.7 | ×0.95 |
| `day_of_week` | 5 | ×1.05 |

![East Village](../figures/day5_shap_case_79.png)

## What a dispatcher learns from this

1. **Recent history is the forecast.** The model mostly copies 'the same hour last week' (`lag_168`, the top feature) and the 4-week same-hour average, then adjusts. If last week was unusual (an event, a storm), today's forecast inherits it: check what happened last week before trusting an odd-looking number.
2. **Peaks are under-forecast.** On average the model is almost unbiased (-1.0 pickups/hour), but in each zone's busiest 5% of hours it is too low 86% of the time, by 43 pickups on average. East Village on weekend nights (00-02h) averages 514 pickups with a bias of -51. **Treat the forecast for known peaks (Friday/Saturday nights in nightlife zones, evening rush in Midtown) as a floor and position extra drivers there.**
3. **Holidays are under-learned.** The holiday flag lowers business-district forecasts (×0.84 for Midtown Center at 18:00 on Juneteenth), but the training data held only 4 holidays, so the drop is too small: on Juneteenth the forecast was 11% too high on average across zones (Midtown Center +20%, zone 162 +42%). **On holidays, move drivers away from office districts earlier than the forecast suggests.**
4. **Hour and weekday matter, but through the lags.** `hour` and `day_of_week` add corrections on top of the lags, and `zone_id` lets the same model treat an airport differently from a nightlife zone.

These lessons were checked on all June forecasts of the tuned model, not only the two examples above.
