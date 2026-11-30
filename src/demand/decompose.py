"""Decompose hourly demand into trend + daily + weekly seasonality (Day 5 Task 1).

MSTL (statsmodels) handles several seasonal periods at once: 24 h (daily) and
168 h (weekly). Writes one figure per example zone and reports/day5/decomposition.md.

Usage:
    uv run python -m demand.decompose
"""

import argparse
import logging
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from statsmodels.tsa.seasonal import MSTL  # noqa: E402

from demand.data import EXAMPLE_ZONES, load_demand  # noqa: E402
from ds_intern.config import PROJECT_ROOT  # noqa: E402
from eda import charts  # noqa: E402

logger = logging.getLogger(__name__)

REPORT_PATH = PROJECT_ROOT / "reports" / "day5" / "decomposition.md"
ZOOM = ("2024-03-04", "2024-03-17")     # two full weeks (Mon-Sun) to show seasonal shapes


def decompose(series: pd.Series):
    return MSTL(series, periods=(24, 168), stl_kwargs={"robust": True}).fit()


def strength(component: pd.Series, resid: pd.Series) -> float:
    """Share of (component + noise) variance explained by the component (0-1)."""
    return max(0.0, 1 - resid.var() / (component + resid).var())


def plot_zone(name: str, series: pd.Series, res) -> plt.Figure:
    charts.apply_style()
    fig, axes = plt.subplots(5, 1, figsize=(13, 11), sharex=False)
    zoom = slice(*ZOOM)
    panels = [
        (axes[0], series, "Observed pickups per hour (Jan-Jun 2024)", False),
        (axes[1], res.trend, "Trend", False),
        (axes[2], res.seasonal["seasonal_24"], f"Daily pattern (zoom: {ZOOM[0]} to {ZOOM[1]})",
         True),
        (axes[3], res.seasonal["seasonal_168"], "Weekly pattern (same zoom)", True),
        (axes[4], res.resid, "Remainder (what trend + seasonality do not explain)", False),
    ]
    for ax, data, title, zoomed in panels:
        data = data.loc[zoom] if zoomed else data
        ax.plot(data.index, data.values, color=charts.BLUE, linewidth=0.9 if not zoomed else 1.4)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_ylabel("pickups")
    axes[1].set_ylim(0, None)
    fig.suptitle(f"{name}: trend, daily and weekly seasonality (MSTL)", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", color=charts.INK)
    fig.tight_layout()
    return fig


def daily_profile(series: pd.Series) -> pd.DataFrame:
    """Average pickups by weekday x hour (for the written comparison)."""
    s = pd.DataFrame({"pickups": series.to_numpy(), "weekday": series.index.dayofweek,
                      "hour": series.index.hour})
    return s.pivot_table(index="hour", columns="weekday", values="pickups", aggfunc="mean")


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description="Decompose demand for 3 zones.").parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    df = load_demand()
    rows = []
    for zone_id, name in EXAMPLE_ZONES.items():
        series = df[df["zone_id"] == zone_id].set_index("hour_ts")["pickups"].asfreq("h")
        res = decompose(series)
        fig = plot_zone(name, series, res)
        fig.savefig(charts.FIGURE_DIR / f"day5_decomposition_{zone_id}.png", bbox_inches="tight")
        plt.close(fig)
        prof = daily_profile(series)
        weekday, weekend = prof[[0, 1, 2, 3, 4]].mean(axis=1), prof[[5, 6]].mean(axis=1)
        trend = res.trend
        rows.append({
            "zone_id": zone_id, "zone": name, "mean": series.mean(),
            "daily": strength(res.seasonal["seasonal_24"], res.resid),
            "weekly": strength(res.seasonal["seasonal_168"], res.resid),
            "trend_change": trend.loc["2024-06"].mean() / trend.loc["2024-01"].mean() - 1,
            "peak_weekday": int(weekday.idxmax()), "peak_weekend": int(weekend.idxmax()),
            "low_hour": int(prof.mean(axis=1).idxmin()),
            "weekend_vs_weekday": weekend.sum() / weekday.sum() - 1,
        })
        logger.info("%s decomposed", name)
    t = pd.DataFrame(rows)
    lines = [
        "# Day 5 - Hourly demand: series and decomposition",
        "",
        "Source: `zone_hourly_demand` (sql/005_zone_hourly_demand.sql). 20 busiest pickup "
        "zones × 4,368 hours (Jan 1 - Jun 30, 2024) = 87,360 rows. **Full hour grid**: an "
        "hour with no pickups is stored as 0, not left out, so 'same hour yesterday / last "
        "week' always refers to the right row.",
        "",
        "Decomposition: **MSTL** (statsmodels) with two seasonal periods, 24 h (daily) and "
        "168 h (weekly), robust to outliers. Seasonal strength = share of the "
        "(seasonal + remainder) variance explained by that seasonal component.",
        "",
        "| Zone | Mean pickups/h | Daily seasonality strength | Weekly seasonality strength "
        "| Trend Jan → Jun | Weekday peak hour | Weekend peak hour | Quietest hour "
        "| Weekend vs weekday volume |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *[f"| {r.zone} | {r.mean:.0f} | {r.daily:.2f} | {r.weekly:.2f} | {r.trend_change:+.0%} "
          f"| {r.peak_weekday:02d}:00 | {r.peak_weekend:02d}:00 | {r.low_hour:02d}:00 "
          f"| {r.weekend_vs_weekday:+.0%} |" for r in t.itertuples()],
        "",
        "## What the decomposition shows",
        "",
        "- **Midtown Center (business):** a very strong daily rhythm with a rush-hour peak, "
        "and much less demand at weekends (offices are empty).",
        "- **JFK Airport:** a strong daily rhythm (flight banks) but a **weak weekly** one: "
        "flights run every day, so weekends look like weekdays.",
        "- **East Village (nightlife):** the **weekly** pattern dominates. Friday and Saturday "
        "nights (around 01:00) are by far the busiest hours, and weekend volume is about "
        "double a weekday's.",
        "- **Trend:** demand grows from January to June in all three zones.",
        "- **The remainder shows real events, not just noise:** New Year's Eve (spike on "
        "Jan 1), the **daylight-saving change** on 2024-03-10 (the 02:00 hour does not exist "
        "in New York local time, so all 20 zones have exactly 0 pickups then), and the "
        "Memorial Day weekend dip at the end of May. A forecasting model needs calendar "
        "features (holidays) to handle such days.",
        "",
        "**Consequence for modelling:** zones behave very differently, so a global model "
        "needs the zone as a feature, and both daily (24 h) and weekly (168 h) lags matter.",
        "",
        *[f"![{name}](../figures/day5_decomposition_{zid}.png)\n" for zid, name in
          EXAMPLE_ZONES.items()],
    ]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    logger.info("\n%s\nWrote %s", t.round(3).to_string(index=False), REPORT_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())
