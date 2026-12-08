"""Statistical forecasts with statsforecast on the 3 example zones (Day 5 Task 3).

Models
  * MSTL(24, 168) + AutoETS trend: removes the daily AND weekly seasonality, then an
    exponential-smoothing model (chosen automatically, no seasonal part) forecasts
    the remaining trend.
  * AutoARIMA with 24 h seasonality: searches ARIMA orders automatically. A 168 h
    seasonal ARIMA would be very slow, so weekly seasonality is left to MSTL.

Backtest: the same 28 June days as every other method (cross_validation with
h = 24, step = 24). Models are refitted at the start of each weekly fold (refit=7)
on the last 8 weeks of data, and updated with actuals day by day in between.

Usage:
    uv run python -m demand.statistical
"""

import argparse
import logging
import sys
import time

import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import MSTL, AutoARIMA, AutoETS

from demand.backtest import FOLD_STARTS, fold_windows
from demand.data import EXAMPLE_ZONES, load_demand
from demand.evaluate import log_method, save_predictions, setup_mlflow, write_report
from ds_intern.config import PROJECT_ROOT

logger = logging.getLogger(__name__)

INPUT_HOURS = 24 * 7 * 8          # each fit uses the last 8 weeks
ARIMA_ORDER_NAMES = ["p", "q", "P", "Q", "season", "d", "D"]


def models():
    return [
        MSTL(season_length=[24, 168], trend_forecaster=AutoETS(model="ZZN"), alias="mstl_ets"),
        AutoARIMA(season_length=24, alias="auto_arima"),
    ]


def to_sf(demand: pd.DataFrame) -> pd.DataFrame:
    d = demand[demand["zone_id"].isin(EXAMPLE_ZONES)]
    return d.rename(columns={"zone_id": "unique_id", "hour_ts": "ds", "pickups": "y"})[
        ["unique_id", "ds", "y"]]


def chosen_orders(sf_df: pd.DataFrame) -> pd.DataFrame:
    """Fit once on the 8 weeks before the first fold and read what was selected."""
    train = sf_df[(sf_df["ds"] < FOLD_STARTS[0])
                  & (sf_df["ds"] >= FOLD_STARTS[0] - pd.Timedelta(hours=INPUT_HOURS))]
    sf = StatsForecast(models=models(), freq="h", n_jobs=1).fit(train)
    rows = []
    for i, uid in enumerate(sf.uids):
        arma = dict(zip(ARIMA_ORDER_NAMES, sf.fitted_[i, 1].model_["arma"], strict=True))
        # MSTL keeps the trend VALUES in model_["trend"]; the fitted trend MODEL is
        # trend_forecaster (an AutoETS), whose model_["method"] reads like "ETS(A,Ad,N)".
        ets = sf.fitted_[i, 0].trend_forecaster.model_
        rows.append({"zone_id": int(uid), "zone": EXAMPLE_ZONES[int(uid)],
                     "arima": f"ARIMA({arma['p']},{arma['d']},{arma['q']})"
                              f"({arma['P']},{arma['D']},{arma['Q']})[{arma['season']}]",
                     "ets_trend": ets.get("method", "")})
    return pd.DataFrame(rows)


def run() -> pd.DataFrame:
    demand = load_demand()
    sf_df = to_sf(demand)
    last_test = fold_windows()[-1][1]
    history = sf_df[sf_df["ds"] < last_test]           # cross_validation counts back from the end
    started = time.perf_counter()
    cv = StatsForecast(models=models(), freq="h", n_jobs=1).cross_validation(
        df=history, h=24, step_size=24, n_windows=28, refit=7, input_size=INPUT_HOURS)
    logger.info("cross_validation took %.0f s", time.perf_counter() - started)

    cv = cv.rename(columns={"unique_id": "zone_id", "ds": "hour_ts"})
    cv["zone_id"] = cv["zone_id"].astype(int)
    cv["fold"] = sum((cv["hour_ts"] >= s).astype(int) for s in FOLD_STARTS) - 1
    for method in ("mstl_ets", "auto_arima"):
        preds = cv[["fold", "zone_id", "hour_ts", "y", method]].rename(columns={method: "yhat"})
        preds["yhat"] = preds["yhat"].clip(lower=0)    # demand cannot be negative
        save_predictions(method, preds)
        scores = log_method(method, preds, demand, {"refit_every_days": 7,
                                                    "input_hours": INPUT_HOURS})
        logger.info("%-11s MAE %.2f  WAPE %.3f  MASE %.3f", method, scores["MAE"].mean(),
                    scores["WAPE"].mean(), scores["MASE"].mean())
    return chosen_orders(sf_df)


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description="statsforecast models on 3 zones.").parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    for noisy in ("mlflow", "alembic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    setup_mlflow()
    orders = run()
    write_orders_report(orders)
    logger.info("Selected models:\n%s", orders.to_string(index=False))
    write_report()
    return 0


def write_orders_report(orders: pd.DataFrame) -> None:
    lines = [
        "# Day 5 - Statistical models (statsforecast, 3 zones)",
        "",
        "Fitted on the 8 weeks before the first backtest fold (Apr 7 - Jun 1, 2024). "
        "Accuracy: see [`backtest.md`](backtest.md).",
        "",
        "| Zone | AutoARIMA selected | MSTL trend model (AutoETS) |",
        "|---|---|---|",
        *[f"| {r.zone} | {r.arima} | {r.ets_trend} |" for r in orders.itertuples()],
        "",
        "**How to read ARIMA(p,d,q)(P,D,Q)[24]:**",
        "",
        "- **p** = how many previous hours the model uses directly (autoregression); "
        "**q** = how many previous forecast errors it corrects for (moving average).",
        "- **d** = how many times the series is differenced to remove a trend.",
        "- **(P,D,Q)[24]** = the same ideas applied to the value 24 hours earlier (daily "
        "seasonality). **D = 1** means the model works with the change from the same hour "
        "yesterday, which removes the daily cycle.",
        "",
        "**Why two models?** Demand has *two* cycles, daily (24 h) and weekly (168 h). "
        "AutoARIMA here only models the daily one (a 168 h seasonal ARIMA is extremely slow "
        "to fit), so it cannot know that Saturday night differs from Tuesday night. MSTL "
        "removes both cycles first, then lets a simple exponential-smoothing model (chosen "
        "automatically by AutoETS, without its own seasonal part) handle the trend.",
        "",
    ]
    (PROJECT_ROOT / "reports" / "day5" / "statistical_models.md").write_text(
        "\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
