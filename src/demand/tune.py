"""Tune the global LightGBM with Optuna (Day 5 Task 6).

* Time-series CV INSIDE the objective: 3 folds = the weeks starting May 5, 12, 19.
  Each fold trains on data before its start and scores MAE on that week. The June
  backtest weeks are never seen during tuning.
* 40 trials, TPE sampler (seeded), median pruner: a trial that is worse than the
  median after a fold stops early.
* MLflow: one parent run 'optuna_tuning' with every trial as a nested run, Optuna's
  history / parameter-importance plots, and the best parameters. The best settings are
  then backtested on June as 'lightgbm_tuned'.

Usage:
    uv run python -m demand.tune
"""

import argparse
import logging
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import optuna  # noqa: E402
import pandas as pd  # noqa: E402
from optuna.visualization.matplotlib import (  # noqa: E402
    plot_optimization_history,
    plot_param_importances,
)

from demand import lgbm  # noqa: E402
from demand.backtest import TUNING_FOLD_STARTS, build_features, fold_windows, in_window  # noqa: E402
from demand.data import load_demand  # noqa: E402
from demand.evaluate import setup_mlflow, write_report  # noqa: E402
from demand.metrics import mae  # noqa: E402
from ds_intern.config import PROJECT_ROOT  # noqa: E402

logger = logging.getLogger(__name__)

N_TRIALS = 40
SEED = 42
REPORT_PATH = PROJECT_ROOT / "reports" / "day5" / "tuning.md"


def suggest_params(trial: optuna.Trial) -> dict:
    params = {
        "objective": trial.suggest_categorical("objective", ["regression", "poisson", "tweedie"]),
        "n_estimators": trial.suggest_int("n_estimators", 200, 1500, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 200, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "subsample_freq": 1,
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "random_state": SEED,
        "verbose": -1,
    }
    if params["objective"] == "tweedie":
        params["tweedie_variance_power"] = trial.suggest_float("tweedie_variance_power", 1.1, 1.9)
    return params


def cv_mae(feats: pd.DataFrame, params: dict, trial: optuna.Trial | None = None) -> list[float]:
    """MAE on each May tuning fold; reports to Optuna so bad trials can be pruned."""
    scores = []
    for step, (start, end) in enumerate(fold_windows(TUNING_FOLD_STARTS)):
        model = lgbm.fit(feats, start, params)
        rows = feats[in_window(feats, start, end)]
        scores.append(mae(rows["y"], lgbm.predict(model, rows)))
        if trial is not None:
            trial.report(float(np.mean(scores)), step)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return scores


def make_objective(feats: pd.DataFrame):
    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial)
        with mlflow.start_run(run_name=f"trial_{trial.number:02d}", nested=True):
            mlflow.log_params({k: v for k, v in params.items() if k != "verbose"})
            try:
                scores = cv_mae(feats, params, trial)
            except optuna.TrialPruned:
                mlflow.set_tag("state", "pruned")
                raise
            for i, s in enumerate(scores):
                mlflow.log_metric(f"cv_fold{i}_MAE", s)
            mlflow.log_metric("cv_MAE", float(np.mean(scores)))
            mlflow.set_tag("state", "complete")
        return float(np.mean(scores))
    return objective


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Optuna tuning of the global LightGBM.")
    parser.add_argument("--trials", type=int, default=N_TRIALS)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    for noisy in ("mlflow", "alembic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    setup_mlflow()

    demand = load_demand()
    feats = build_features(demand)
    default_cv = cv_mae(feats, lgbm.DEFAULT_PARAMS)
    logger.info("Default params, May CV MAE %.3f", np.mean(default_cv))

    study = optuna.create_study(
        direction="minimize", study_name="lightgbm_demand",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0))
    started = time.perf_counter()
    with mlflow.start_run(run_name="optuna_tuning"):
        mlflow.log_params({"n_trials": args.trials, "sampler": "TPE", "pruner": "median",
                           "cv_folds": ",".join(str(s.date()) for s in TUNING_FOLD_STARTS),
                           "cv_fold_days": 7, "metric": "MAE"})
        study.optimize(make_objective(feats), n_trials=args.trials,
                       callbacks=[lambda s, t: logger.info(
                           "trial %02d %-8s MAE %s", t.number, t.state.name,
                           f"{t.value:.3f}" if t.value is not None else "-")])
        mlflow.log_params({f"best__{k}": v for k, v in study.best_params.items()})
        mlflow.log_metrics({"best_cv_MAE": study.best_value,
                            "default_cv_MAE": float(np.mean(default_cv)),
                            "tuning_seconds": time.perf_counter() - started})
        for name, plot in [("optimization_history.png", plot_optimization_history),
                           ("param_importances.png", plot_param_importances)]:
            ax = plot(study)
            fig = ax.figure if hasattr(ax, "figure") else plt.gcf()
            fig.set_size_inches(9, 5)
            mlflow.log_figure(fig, f"optuna/{name}")
            fig.savefig(PROJECT_ROOT / "reports" / "figures" / f"day5_optuna_{name}",
                        bbox_inches="tight")
            plt.close(fig)

    best_params = {**lgbm.DEFAULT_PARAMS, "subsample_freq": 1, **study.best_params}
    june = lgbm.run("lightgbm_tuned", best_params)
    trials = study.trials_dataframe()
    counts = trials["state"].value_counts().to_dict()
    lines = [
        "# Day 5 - Optuna tuning of the global LightGBM",
        "",
        f"{args.trials} trials (TPE sampler, seed {SEED}; median pruner). Objective: mean MAE "
        "over 3 **May** time-series folds (weeks starting "
        f"{', '.join(str(s.date()) for s in TUNING_FOLD_STARTS)}); each fold trains only on "
        "earlier data. The June backtest weeks were never used for tuning. Trials: "
        f"{', '.join(f'{v} {k.lower()}' for k, v in counts.items())}. Every trial is a nested "
        "MLflow run under `optuna_tuning`.",
        "",
        "| | May CV MAE (tuning) | June backtest MAE |",
        "|---|---:|---:|",
        f"| Default LightGBM | {np.mean(default_cv):.3f} | see backtest.md |",
        f"| Tuned LightGBM | {study.best_value:.3f} | {june['MAE'].mean():.3f} |",
        "",
        "**Best parameters:**",
        "",
        "| Parameter | Value |",
        "|---|---|",
        *[f"| `{k}` | {v:.4g} |" if isinstance(v, float) else f"| `{k}` | {v} |"
          for k, v in study.best_params.items()],
        "",
        "![History](../figures/day5_optuna_optimization_history.png)",
        "",
        "![Importance](../figures/day5_optuna_param_importances.png)",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    write_report()
    logger.info("Best May CV MAE %.3f (default %.3f); June MAE %.3f; params %s",
                study.best_value, np.mean(default_cv), june["MAE"].mean(), study.best_params)
    return 0


if __name__ == "__main__":
    sys.exit(main())
