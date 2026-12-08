# Day 5 - Optuna tuning of the global LightGBM

40 trials (TPE sampler, seed 42; median pruner). Objective: mean MAE over 3 **May** time-series folds (weeks starting 2024-05-05, 2024-05-12, 2024-05-19); each fold trains only on earlier data. The June backtest weeks were never used for tuning. Trials: 26 pruned, 14 complete. Every trial is a nested MLflow run under `optuna_tuning`.

| | May CV MAE (tuning) | June backtest MAE |
|---|---:|---:|
| Default LightGBM | 22.208 | see backtest.md |
| Tuned LightGBM | 21.655 | 20.486 |

**Best parameters:**

| Parameter | Value |
|---|---|
| `objective` | tweedie |
| `n_estimators` | 1000 |
| `learning_rate` | 0.02256 |
| `num_leaves` | 94 |
| `min_child_samples` | 7 |
| `subsample` | 0.8844 |
| `colsample_bytree` | 0.5386 |
| `reg_lambda` | 1.07 |
| `tweedie_variance_power` | 1.799 |

![History](../figures/day5_optuna_optimization_history.png)

![Importance](../figures/day5_optuna_param_importances.png)
