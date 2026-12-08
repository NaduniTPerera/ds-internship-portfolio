"""Cohort retention analysis (Day 6 Task 2).

Cohort = the month of a customer's first purchase. Retention(c, k) = share of cohort c
customers who bought in month c + k (k = 0 is the first month, always 100%).

* Activity is cut at the end of November 2011: the data stops on 9 Dec 2011, so a
  partial December would look like a drop in every cohort.
* The December 2009 cohort is left-censored (the data starts then, so it includes
  long-standing customers whose earlier purchases are not in the data). It is shown,
  but excluded from the averages.

Usage:
    uv run python -m retail.cohort
"""

import argparse
import logging
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ds_intern.config import PROJECT_ROOT  # noqa: E402
from eda import charts  # noqa: E402
from retail.clean import load_clean  # noqa: E402

logger = logging.getLogger(__name__)

LAST_FULL_MONTH = pd.Period("2011-11", freq="M")
CENSORED_COHORT = pd.Period("2009-12", freq="M")
REPORT_PATH = PROJECT_ROOT / "reports" / "day6" / "cohorts.md"


def retention_matrix(sales: pd.DataFrame,
                     last_month: pd.Period = LAST_FULL_MONTH) -> tuple[pd.DataFrame, pd.Series]:
    """(retention share matrix: cohort x months since first purchase, cohort sizes)."""
    df = sales[["customer_id", "invoice_date"]].copy()
    df["month"] = df["invoice_date"].dt.to_period("M")
    df = df[df["month"] <= last_month]
    first = df.groupby("customer_id")["month"].min().rename("cohort")
    df = df.join(first, on="customer_id")
    df["k"] = (df["month"] - df["cohort"]).apply(lambda offset: offset.n)
    active = df.drop_duplicates(["customer_id", "k"]).groupby(["cohort", "k"]).size()
    months = range(0, (last_month - df["cohort"].min()).n + 1)
    # 0 = the cohort reached that month but nobody bought (real churn);
    # NaN = the cohort has not reached that month yet (unknown, not zero).
    counts = active.unstack("k").reindex(columns=months).fillna(0)
    reached = pd.DataFrame({k: [(last_month - c).n >= k for c in counts.index] for k in months},
                           index=counts.index)
    counts = counts.where(reached)
    sizes = counts[0].astype(int)
    return counts.div(sizes, axis=0), sizes


def seasonality(matrix: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """(mean retention by the calendar month of the repeat purchase,
        mean month-1 / month-3 retention by the calendar month of acquisition)."""
    m = matrix.drop(index=CENSORED_COHORT, errors="ignore")
    cells = [((c + k).month, m.at[c, k]) for c in m.index for k in m.columns[1:]
             if pd.notna(m.at[c, k])]
    by_activity = pd.DataFrame(cells, columns=["month", "r"]).groupby("month")["r"].mean()
    by_acq = pd.DataFrame({"m1": m[1], "m3": m[3], "month": [c.month for c in m.index]})
    return by_activity, by_acq.groupby("month")[["m1", "m3"]].mean()


def average_retention(matrix: pd.DataFrame, sizes: pd.Series, k: int,
                      exclude=(CENSORED_COHORT,)) -> float:
    """Size-weighted mean retention at month k over cohorts that have reached month k."""
    keep = [c for c in matrix.index if c not in exclude and pd.notna(matrix.at[c, k])] \
        if k in matrix.columns else []
    if not keep:
        return float("nan")
    w = sizes.loc[keep]
    return float((matrix.loc[keep, k] * w).sum() / w.sum())


def plot_heatmap(matrix: pd.DataFrame, sizes: pd.Series) -> plt.Figure:
    charts.apply_style()
    data = matrix.drop(columns=0).to_numpy() * 100
    fig, ax = plt.subplots(figsize=(15, 9))
    im = ax.imshow(np.ma.masked_invalid(data), aspect="auto", cmap=charts.SEQUENTIAL, vmin=0,
                   vmax=np.nanpercentile(data, 99))
    ax.set_xticks(range(data.shape[1]), [str(k) for k in matrix.columns[1:]])
    ax.set_yticks(range(len(matrix)), [f"{c} (n={sizes[c]:,})" for c in matrix.index])
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            if not np.isnan(data[i, j]):
                ax.text(j, i, f"{data[i, j]:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if data[i, j] > 30 else charts.INK)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("% of the cohort that bought again in that month", color=charts.INK_2)
    cbar.outline.set_visible(False)
    ax.set_xlabel("Months since first purchase")
    ax.set_ylabel("Cohort (month of first purchase)")
    ax.set_title("Customer retention by first-purchase cohort (Dec 2009 - Nov 2011)")
    fig.tight_layout()
    return fig


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description="Cohort retention.").parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    sales, _ = load_clean()
    matrix, sizes = retention_matrix(sales)
    fig = plot_heatmap(matrix, sizes)
    fig.savefig(charts.FIGURE_DIR / "day6_cohort_retention.png", bbox_inches="tight")
    plt.close(fig)

    avg = {k: average_retention(matrix, sizes, k) for k in (1, 2, 3, 6, 12)}
    act, acq = seasonality(matrix)
    censored = {k: matrix.at[CENSORED_COHORT, k] for k in (1, 3, 6, 12)}
    later = sizes.drop(CENSORED_COHORT)
    by_k = pd.DataFrame({k: matrix[k] for k in (1, 3, 6)}).drop(CENSORED_COHORT)
    lines = [
        "# Day 6 - Cohort retention",
        "",
        f"{len(sizes)} monthly cohorts ({sizes.sum():,} customers). Activity up to "
        f"{LAST_FULL_MONTH} (December 2011 is only 9 days long, so it is excluded). "
        "Retention = share of the cohort that bought in that month (not cumulative). "
        "Code: `src/retail/cohort.py`.",
        "",
        "![Retention heatmap](../figures/day6_cohort_retention.png)",
        "",
        "## Average retention (size-weighted, excluding the Dec 2009 cohort)",
        "",
        "| Months after first purchase | 1 | 2 | 3 | 6 | 12 |",
        "|---|---:|---:|---:|---:|---:|",
        "| Share of the cohort buying in that month | "
        + " | ".join(f"{avg[k]:.1%}" for k in (1, 2, 3, 6, 12)) + " |",
        "",
        "## What happens to cohorts",
        "",
        f"- **After month 1:** most new customers never come back soon. Only about "
        f"{avg[1]:.0%} of a cohort buys again in its second month (range "
        f"{by_k[1].min():.0%}-{by_k[1].max():.0%} across cohorts). The biggest loss happens "
        "right after the first order.",
        f"- **By month 3:** retention settles around {avg[3]:.0%}. Customers still buying at "
        "this point are the start of a loyal base.",
        f"- **By month 6:** about {avg[6]:.0%} buy in that month, and month 12 is similar "
        f"({avg[12]:.0%}). After the first months the curve flattens: customers who stay "
        "tend to keep buying.",
        "- **Seasonality (when customers come back):** repeat buying peaks before Christmas "
        "for this gift retailer. Average retention in a given calendar month: "
        f"November {act[11]:.0%}, October {act[10]:.0%}, versus January {act[1]:.0%}.",
        "- **Seasonality (when customers were won):** customers acquired in the Christmas "
        f"peak retain worst: December cohorts {acq.at[12, 'm1']:.0%} in month 1, November "
        f"cohorts {acq.at[11, 'm1']:.0%} in month 1 and {acq.at[11, 'm3']:.0%} in month 3. "
        "Many are one-off gift buyers. September/October cohorts look strong in month 1 "
        f"({acq.at[9, 'm1']:.0%}/{acq.at[10, 'm1']:.0%}) only because their month 1 falls in "
        f"the October-November peak; by month 3 they drop to {acq.at[9, 'm3']:.0%}/"
        f"{acq.at[10, 'm3']:.0%}. Month-1 retention therefore partly measures *when* month 1 "
        "falls, not only customer quality.",
        f"- **Dec 2009 cohort ({sizes[CENSORED_COHORT]:,} customers):** month-1 retention "
        f"{censored[1]:.0%}, month-12 {censored[12]:.0%}, much higher than later cohorts. It "
        "is not a better cohort: the data starts in Dec 2009, so it contains established "
        "customers who first bought earlier. That is why it is excluded from the averages.",
        f"- **Cohort size:** new-customer cohorts shrink over time "
        f"(median {later.median():.0f} new customers per month after Dec 2009).",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    logger.info("avg retention %s; censored %s", {k: round(v, 3) for k, v in avg.items()},
                {k: round(v, 3) for k, v in censored.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
