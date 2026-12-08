"""Backtest runner and report for every forecasting method (Day 5 Tasks 2-6).

Each method's June predictions are stored in data/processed/day5_preds/<method>.parquet
(columns: fold, zone_id, hour_ts, y, yhat), logged to MLflow, and the shared report
reports/day5/backtest.md is rebuilt from all stored methods.

Usage:
    uv run python -m demand.evaluate baselines
    uv run python -m demand.evaluate report        # rebuild the report only
"""

import argparse
import logging
import sys

import mlflow
import pandas as pd

from demand.backtest import (
    FOLD_STARTS,
    baseline_forecasts,
    build_features,
    fold_windows,
    in_window,
    zone_scales,
)
from demand.data import EXAMPLE_ZONES, load_demand
from demand.metrics import mape, score
from ds_intern.config import PROCESSED_DATA_DIR, PROJECT_ROOT

logger = logging.getLogger(__name__)

PRED_DIR = PROCESSED_DATA_DIR / "day5_preds"
REPORT_PATH = PROJECT_ROOT / "reports" / "day5" / "backtest.md"
TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
ARTIFACT_ROOT = (PROJECT_ROOT / "mlruns").as_uri()
EXPERIMENT = "taxi_demand_forecast"

METHOD_INFO = {
    "naive": "Last observed hour (23:00 the day before), repeated",
    "seasonal_naive": "Same hour last week",
    "moving_average_24h": "Mean of the last 24 hours, flat",
    "seasonal_ma_4w": "Mean of the same hour over the last 4 weeks",
    "mstl_ets": "MSTL (24 h + 168 h seasonality) + AutoETS trend (statsforecast)",
    "auto_arima": "AutoARIMA with 24 h seasonality (statsforecast)",
    "lightgbm_default": "Global LightGBM, default settings",
    "lightgbm_tuned": "Global LightGBM, Optuna-tuned",
}


def setup_mlflow() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=ARTIFACT_ROOT)
    mlflow.set_experiment(EXPERIMENT)


def save_predictions(method: str, preds: pd.DataFrame) -> None:
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(PRED_DIR / f"{method}.parquet", index=False)


def load_predictions() -> dict[str, pd.DataFrame]:
    return {p.stem: pd.read_parquet(p) for p in sorted(PRED_DIR.glob("*.parquet"))}


def fold_scores(preds: pd.DataFrame, demand: pd.DataFrame) -> pd.DataFrame:
    """Metrics per fold (MASE scale from data before each fold start)."""
    rows = []
    for fold, part in preds.groupby("fold"):
        scales = zone_scales(demand, FOLD_STARTS[fold])
        rows.append({"fold": fold, **score(part, scales)})
    return pd.DataFrame(rows)


def log_method(method: str, preds: pd.DataFrame, demand: pd.DataFrame,
               params: dict | None = None) -> pd.DataFrame:
    """Log one method's backtest to MLflow (one run, per-fold + mean metrics)."""
    scores = fold_scores(preds, demand)
    with mlflow.start_run(run_name=method):
        mlflow.log_params({"method": method, "folds": len(scores), "horizon_hours": 24,
                           "zones": preds["zone_id"].nunique(), **(params or {})})
        for row in scores.itertuples():
            mlflow.log_metrics({f"fold{row.fold}_{m}": getattr(row, m)
                                for m in ("MAE", "RMSE", "WAPE", "MASE")})
        mlflow.log_metrics({m: scores[m].mean() for m in ("MAE", "RMSE", "WAPE", "MASE")})
    return scores


def run_baselines(demand: pd.DataFrame, feats: pd.DataFrame) -> None:
    base = baseline_forecasts(feats)
    for method in base.columns:
        parts = []
        for fold, (start, end) in enumerate(fold_windows()):
            mask = in_window(feats, start, end)
            parts.append(feats.loc[mask, ["zone_id", "hour_ts", "y"]]
                         .assign(fold=fold, yhat=base.loc[mask, method].to_numpy()))
        preds = pd.concat(parts, ignore_index=True)
        preds["zone_id"] = preds["zone_id"].astype(int)
        save_predictions(method, preds)
        s = log_method(method, preds, demand)
        logger.info("%-20s MAE %.2f  WAPE %.3f  MASE %.3f", method, s["MAE"].mean(),
                    s["WAPE"].mean(), s["MASE"].mean())


# --------------------------------------------------------------------------- report
def summary_table(all_preds: dict[str, pd.DataFrame], demand: pd.DataFrame,
                  zones: list[int] | None = None) -> pd.DataFrame:
    rows = []
    for method, preds in all_preds.items():
        if zones is not None:
            if not set(zones) <= set(preds["zone_id"].unique()):
                continue
            preds = preds[preds["zone_id"].isin(zones)]
        elif preds["zone_id"].nunique() < 20:
            continue                      # methods run on a subset of zones only
        s = fold_scores(preds, demand)
        rows.append({"method": method, **{m: s[m].mean() for m in ("MAE", "RMSE", "WAPE", "MASE")},
                     "MAE_std": s["MAE"].std()})
    return pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)


def table_md(t: pd.DataFrame) -> list[str]:
    return ["| Method | What it does | MAE | RMSE | WAPE | MASE |",
            "|---|---|---:|---:|---:|---:|",
            *[f"| `{r.method}` | {METHOD_INFO.get(r.method, '')} | {r.MAE:.2f} ± {r.MAE_std:.2f} "
              f"| {r.RMSE:.2f} | {r.WAPE:.1%} | {r.MASE:.3f} |" for r in t.itertuples()]]


def mape_demo(all_preds: dict[str, pd.DataFrame]) -> list[str]:
    p = all_preds["seasonal_naive"]
    zeros = int((p["y"] == 0).sum())
    nz = p[p["y"] > 0]
    small = nz[nz["y"] <= 5]
    return [
        "## Why MAPE is dangerous here",
        "",
        f"MAPE divides each error by the actual value. The June backtest has **{zeros} hours "
        "with 0 pickups**, so MAPE is **undefined** for every method: a forecast of x for a "
        "zero hour gives x/0 = ∞, and a forecast of 0 gives 0/0 (not a number). Computing it "
        f"anyway returns `{mape(p['y'], p['yhat'])}`. Dropping those hours does not fix it: "
        "on the remaining hours seasonal "
        f"naive has MAPE {mape(nz['y'], nz['yhat']):.0%}, and the {len(small)} hours with 1-5 "
        f"pickups alone have MAPE {mape(small['y'], small['yhat']):.0%}. An error of 3 cars "
        "at a quiet hour counts like an error of 300 cars at rush hour. MAPE also punishes "
        "over-forecasts more than under-forecasts. **WAPE** (total error ÷ total pickups) "
        "and **MASE** handle zeros and weight hours by their real volume.",
        "",
    ]


def write_report() -> None:
    demand = load_demand()
    all_preds = load_predictions()
    overall = summary_table(all_preds, demand)
    three = summary_table(all_preds, demand, list(EXAMPLE_ZONES))
    lines = [
        "# Day 5 - Backtest: 24-hour-ahead hourly demand, 20 zones",
        "",
        "**Setup.** Each day at 00:00 a forecast is made for the next 24 hours. "
        "Rolling-origin backtest: 4 folds = the weeks starting June 2, 9, 16 and 23, 2024. "
        "For each fold, models train on all data before the fold; every day in the fold is "
        "forecast from that day's origin (actuals up to 23:00 the day before). Metrics are "
        "averaged over the 4 folds (± = standard deviation of MAE across folds). MASE uses "
        "each zone's in-sample seasonal-naive error (168 h) before the fold as its scale, "
        "averaged over zones; < 1 means better than seasonal naive normally is.",
        "",
        "## All 20 zones",
        "",
        *table_md(overall),
        "",
    ]
    subset_methods = [m for m, p in all_preds.items() if p["zone_id"].nunique() < 20]
    if subset_methods:   # e.g. statistical models, run on the 3 example zones only
        lines += ["## The 3 example zones (Midtown Center, JFK Airport, East Village)",
                  "", f"{', '.join(f'`{m}`' for m in subset_methods)} ran on these 3 zones "
                  "only; every method is scored here on the same 3 zones.", "",
                  *table_md(three), ""]
    if {"mstl_ets", "auto_arima"} <= set(all_preds):
        t = three.set_index("method")
        lines += [
            "## Why the statistical models lose here",
            "",
            f"On the 3 zones, MSTL + ETS (MASE {t.at['mstl_ets', 'MASE']:.2f}) and AutoARIMA "
            f"(MASE {t.at['auto_arima', 'MASE']:.2f}) are worse than plain seasonal naive "
            f"(MASE {t.at['seasonal_naive', 'MASE']:.2f}), while the global LightGBM is the "
            "best method. Selected models and orders: [`statistical_models.md`]"
            "(statistical_models.md).",
            "",
            "- **AutoARIMA** only models the daily (24 h) cycle, by design (a 168 h seasonal "
            "ARIMA is too slow to fit). It cannot tell a Saturday night from a Tuesday night, "
            "which matters a lot in nightlife and business zones.",
            "- **MSTL + ETS** handles both cycles, but the selected trend models are flat "
            "(ETS with no trend), and the daily and weekly shapes are averaged over 8 weeks "
            "of history and refitted once a week. Holidays and changing early-summer patterns "
            "get smoothed out.",
            "- **LightGBM** sees the most recent same-hour values directly (lags 24, 168, 336 h "
            "and the 4-week same-hour mean), learns from all 20 zones at once, and knows the "
            "holiday calendar.",
            "",
            "A more sophisticated method is not automatically better: the seasonal baselines "
            "set a high bar, and only the global LightGBM beat it.",
            "",
        ]
    lines += mape_demo(all_preds)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote %s\n%s", REPORT_PATH, overall.round(3).to_string(index=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Day 5 backtests.")
    parser.add_argument("what", choices=["baselines", "report"])
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    for noisy in ("mlflow", "alembic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if args.what == "baselines":
        setup_mlflow()
        demand = load_demand()
        run_baselines(demand, build_features(demand))
    write_report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
