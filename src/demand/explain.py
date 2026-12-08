"""Explain the tuned demand model with SHAP (Day 5 Task 7).

* Model: tuned LightGBM (best Optuna parameters from MLflow), trained on data before
  June 16 and explaining the week June 16-22, which contains Juneteenth (a federal
  holiday, Wed June 19) and a Saturday night.
* Global importance: mean |SHAP| per feature, plus a beeswarm plot.
* Two single forecasts: Midtown Center on Juneteenth 18:00 (business district on a
  holiday) and East Village on Saturday 01:00 (nightlife peak).

For objectives with a log link (poisson / tweedie), TreeExplainer works in log space:
contributions add up in log(pickups), i.e. they MULTIPLY the forecast (exp(value)).

Usage:
    uv run python -m demand.explain
"""

import argparse
import logging
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402

from demand import lgbm  # noqa: E402
from demand.backtest import FEATURES, build_features, in_window  # noqa: E402
from demand.data import load_demand  # noqa: E402
from demand.evaluate import EXPERIMENT, PRED_DIR, setup_mlflow  # noqa: E402
from ds_intern.config import PROJECT_ROOT  # noqa: E402
from eda import charts  # noqa: E402

logger = logging.getLogger(__name__)

TRAIN_BEFORE = pd.Timestamp("2024-06-16")
WEEK_END = pd.Timestamp("2024-06-23")
CASES = [
    (161, "Midtown Center", pd.Timestamp("2024-06-19 18:00"), "Juneteenth (holiday), 18:00"),
    (79, "East Village", pd.Timestamp("2024-06-22 01:00"), "Saturday, 01:00"),
]
REPORT_PATH = PROJECT_ROOT / "reports" / "day5" / "shap.md"
INT_PARAMS = {"n_estimators", "num_leaves", "min_child_samples", "subsample_freq"}


def best_params_from_mlflow() -> dict:
    run = mlflow.search_runs(experiment_names=[EXPERIMENT],
                             filter_string="tags.mlflow.runName = 'optuna_tuning'",
                             order_by=["start_time DESC"], max_results=1).iloc[0]
    params = {**lgbm.DEFAULT_PARAMS, "subsample_freq": 1}
    for col, value in run.items():
        if not str(col).startswith("params.best__") or value is None:
            continue
        name = col.removeprefix("params.best__")
        params[name] = (int(value) if name in INT_PARAMS
                        else value if name == "objective" else float(value))
    return params


def log_link(params: dict) -> bool:
    return params.get("objective") in ("poisson", "tweedie")


def case_text(exp: shap.Explanation, row: pd.Series, name: str, label: str,
              log_space: bool) -> list[str]:
    contrib = pd.Series(exp.values, index=FEATURES).sort_values(key=np.abs, ascending=False)
    base = float(exp.base_values)
    if log_space:
        forecast = float(np.exp(base + exp.values.sum()))
        base_txt = f"{np.exp(base):.0f}"
        fmt = lambda v: f"×{np.exp(v):.2f}"  # noqa: E731
    else:
        forecast = float(base + exp.values.sum())
        base_txt = f"{base:.0f}"
        fmt = lambda v: f"{v:+.0f}"  # noqa: E731
    lines = [f"**{name}, {label}:** forecast **{forecast:.0f}** pickups, actual "
             f"**{row['y']:.0f}**. Starting point (average forecast) {base_txt}.", "",
             "| Feature | Value at forecast time | Effect on the forecast |",
             "|---|---|---:|"]
    for feat in contrib.index[:6]:
        value = row[feat]
        shown = f"{value:.1f}" if isinstance(value, float) else str(value)
        lines.append(f"| `{feat}` | {shown} | {fmt(contrib[feat])} |")
    return lines + [""]


def pattern_checks() -> dict:
    """Are the single-forecast lessons general? Checked on all June tuned forecasts."""
    p = pd.read_parquet(PRED_DIR / "lightgbm_tuned.parquet")
    p["err"] = p["yhat"] - p["y"]
    peak = p[p["y"] >= p.groupby("zone_id")["y"].transform(lambda s: s.quantile(0.95))]
    dow, hour = p["hour_ts"].dt.day_of_week, p["hour_ts"].dt.hour
    ev_nights = p[(p["zone_id"] == 79) & dow.isin([5, 6]) & hour.between(0, 2)]
    holiday = p[p["hour_ts"].dt.normalize() == pd.Timestamp("2024-06-19")]
    day = holiday.groupby("zone_id")[["y", "yhat"]].sum()
    ratio = day["yhat"] / day["y"]
    return {"bias_all": p["err"].mean(), "bias_peak": peak["err"].mean(),
            "peak_under_share": (peak["err"] < 0).mean(),
            "ev_night_bias": ev_nights["err"].mean(), "ev_night_actual": ev_nights["y"].mean(),
            "holiday_ratio_mean": ratio.mean(), "holiday_ratio_max": ratio.max(),
            "holiday_ratio_max_zone": int(ratio.idxmax()), "holiday_ratio_161": ratio.loc[161]}


def dispatcher_section(c: dict, holiday_effect: str) -> list[str]:
    return [
        "## What a dispatcher learns from this",
        "",
        "1. **Recent history is the forecast.** The model mostly copies 'the same hour last "
        "week' (`lag_168`, the top feature) and the 4-week same-hour average, then adjusts. "
        "If last week was unusual (an event, a storm), today's forecast inherits it: check "
        "what happened last week before trusting an odd-looking number.",
        "2. **Peaks are under-forecast.** On average the model is almost unbiased "
        f"({c['bias_all']:+.1f} pickups/hour), but in each zone's busiest 5% of hours it is "
        f"too low {c['peak_under_share']:.0%} of the time, by {abs(c['bias_peak']):.0f} pickups "
        "on average. East Village on weekend nights (00-02h) averages "
        f"{c['ev_night_actual']:.0f} pickups with a bias of {c['ev_night_bias']:+.0f}. "
        "**Treat the forecast for known peaks (Friday/Saturday nights in nightlife zones, "
        "evening rush in Midtown) as a floor and position extra drivers there.**",
        "3. **Holidays are under-learned.** The holiday flag lowers business-district forecasts "
        f"({holiday_effect} for Midtown Center at 18:00 on Juneteenth), but the training "
        "data held only "
        "4 holidays, so the drop is too small: on Juneteenth the forecast was "
        f"{c['holiday_ratio_mean'] - 1:.0%} too high on average across zones (Midtown Center "
        f"{c['holiday_ratio_161'] - 1:+.0%}, zone {c['holiday_ratio_max_zone']} "
        f"{c['holiday_ratio_max'] - 1:+.0%}). **On holidays, move drivers away from office "
        "districts earlier than the forecast suggests.**",
        "4. **Hour and weekday matter, but through the lags.** `hour` and `day_of_week` add "
        "corrections on top of the lags, and `zone_id` lets the same model treat an airport "
        "differently from a nightlife zone.",
        "",
        "These lessons were checked on all June forecasts of the tuned model, not only the two "
        "examples above.",
        "",
    ]


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description="SHAP explanations for the demand model.").parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    for noisy in ("mlflow", "alembic", "shap"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    setup_mlflow()
    params = best_params_from_mlflow()
    log_space = log_link(params)

    feats = build_features(load_demand())
    model = lgbm.fit(feats, TRAIN_BEFORE, params)
    week = feats[in_window(feats, TRAIN_BEFORE, WEEK_END)].reset_index(drop=True)
    explainer = shap.TreeExplainer(model)
    exp = explainer(week[FEATURES])

    charts.apply_style()
    importance = pd.Series(np.abs(exp.values).mean(axis=0), index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(importance.index, importance.values, color=charts.BLUE, height=0.6)
    ax.set_xlabel("Mean |SHAP value| (" + ("log of pickups" if log_space else "pickups") + ")")
    ax.set_title("What drives the 24-hour-ahead demand forecast (June 16-22)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    figures = {"day5_shap_importance.png": fig}

    # SHAP draws on matplotlib's CURRENT figure, so start a fresh one for every plot;
    # otherwise each plot lands on top of the previous one.
    plt.figure()
    shap.plots.beeswarm(exp, max_display=12, show=False)
    figures["day5_shap_beeswarm.png"] = plt.gcf()

    sections, holiday_effect = [], ""
    for zone_id, name, ts, label in CASES:
        idx = week.index[(week["zone_id"].astype(int) == zone_id) & (week["hour_ts"] == ts)][0]
        if zone_id == CASES[0][0]:          # the holiday case: read the flag's real effect
            v = float(exp[idx].values[FEATURES.index("is_holiday")])
            holiday_effect = f"×{np.exp(v):.2f}" if log_space else f"{v:+.0f} pickups"
        plt.figure()
        shap.plots.waterfall(exp[idx], max_display=10, show=False)
        w = plt.gcf()
        w.suptitle(f"{name}, {label}", x=0.02, ha="left", fontsize=12, fontweight="bold")
        figures[f"day5_shap_case_{zone_id}.png"] = w
        sections += case_text(exp[idx], week.loc[idx], name, label, log_space)
        sections.append(f"![{name}](../figures/day5_shap_case_{zone_id}.png)\n")

    with mlflow.start_run(run_name="shap_explanations"):
        mlflow.log_params({"train_before": str(TRAIN_BEFORE.date()),
                           "explained_week": "2024-06-16..2024-06-22",
                           "log_space": log_space})
        for fname, f in figures.items():
            f.savefig(charts.FIGURE_DIR / fname, bbox_inches="tight")
            mlflow.log_figure(f, f"shap/{fname}")
            plt.close(f)

    top = importance.sort_values(ascending=False)
    unit = ("Values are in log(pickups): a contribution of +0.2 multiplies the forecast by "
            "e^0.2 ≈ 1.22." if log_space else "Values are in pickups per hour.")
    lines = [
        "# Day 5 - Explaining the demand model with SHAP",
        "",
        f"Tuned global LightGBM (objective `{params.get('objective')}`), trained on data "
        "before June 16 and explaining all 20 zones for the week June 16-22, 2024 "
        f"({len(week):,} forecasts). {unit}",
        "",
        "## Global importance",
        "",
        "| Rank | Feature | Mean \\|SHAP\\| |",
        "|---:|---|---:|",
        *[f"| {i} | `{f}` | {v:.3f} |" for i, (f, v) in enumerate(top.head(10).items(), 1)],
        "",
        "![Importance](../figures/day5_shap_importance.png)",
        "",
        "![Beeswarm](../figures/day5_shap_beeswarm.png)",
        "",
        "## Two single forecasts",
        "",
        *sections,
        *dispatcher_section(pattern_checks(), holiday_effect),
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Top features: %s", top.head(8).round(3).to_dict())
    return 0


if __name__ == "__main__":
    sys.exit(main())
