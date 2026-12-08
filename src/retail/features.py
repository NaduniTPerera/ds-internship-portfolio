"""Customer features: RFM + behaviour (Day 6 Task 3).

One row per customer, measured at a snapshot date (default: the day after the last
purchase in the data). Skewed features are log1p-transformed and every feature is
standardised before clustering (see make_preprocessor).

Usage:
    uv run python -m retail.features
"""

import argparse
import logging
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from ds_intern.config import PROJECT_ROOT
from retail.clean import load_clean

logger = logging.getLogger(__name__)

REPORT_PATH = PROJECT_ROOT / "reports" / "day6" / "features.md"
LOG_FEATURES = ["recency_days", "frequency", "monetary", "avg_basket_value",
                "distinct_products", "return_rate"]
PLAIN_FEATURES = ["tenure_days"]
FEATURES = LOG_FEATURES + PLAIN_FEATURES


def customer_features(sales: pd.DataFrame, returns: pd.DataFrame,
                      snapshot: pd.Timestamp | None = None) -> pd.DataFrame:
    """RFM + behaviour features per customer, using data strictly before `snapshot`."""
    if snapshot is None:
        snapshot = sales["invoice_date"].max().normalize() + pd.Timedelta(days=1)
    s = sales[sales["invoice_date"] < snapshot]
    g = s.groupby("customer_id")
    f = pd.DataFrame({
        "recency_days": (snapshot - g["invoice_date"].max()).dt.days,
        "frequency": g["invoice"].nunique(),
        "monetary": g["revenue"].sum(),
        "distinct_products": g["stock_code"].nunique(),
        "tenure_days": (snapshot - g["invoice_date"].min()).dt.days,
    })
    f["avg_basket_value"] = f["monetary"] / f["frequency"]
    r = returns[returns["invoice_date"] < snapshot]
    returned = r.groupby("customer_id")["revenue"].sum().abs()
    f["return_rate"] = (returned.reindex(f.index).fillna(0) / f["monetary"]).clip(upper=1.0)
    # all numeric (with no returns in the window the column would otherwise be 'object')
    return f[FEATURES].astype(float)


def make_preprocessor() -> ColumnTransformer:
    """log1p for skewed features, then standardise everything."""
    return ColumnTransformer([
        ("log", Pipeline([("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                          ("scale", StandardScaler())]), LOG_FEATURES),
        ("plain", StandardScaler(), PLAIN_FEATURES),
    ])


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description="Customer RFM features.").parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    sales, returns = load_clean()
    f = customer_features(sales, returns)
    after = pd.DataFrame(make_preprocessor().fit_transform(f), columns=FEATURES, index=f.index)
    stats = pd.DataFrame({"median": f.median(), "mean": f.mean(), "max": f.max(),
                          "skew_raw": f.skew(), "skew_used": after.skew()})
    lines = [
        "# Day 6 - Customer features (RFM + behaviour)",
        "",
        f"{len(f):,} customers. Snapshot: the day after the last purchase "
        f"({sales['invoice_date'].max().normalize() + pd.Timedelta(days=1):%Y-%m-%d}). "
        "Code: `src/retail/features.py`.",
        "",
        "| Feature | Definition |",
        "|---|---|",
        "| `recency_days` | Days from the last purchase to the snapshot |",
        "| `frequency` | Number of distinct invoices (orders) |",
        "| `monetary` | Total spend (GBP) |",
        "| `avg_basket_value` | Spend per order (monetary / frequency) |",
        "| `distinct_products` | Number of different products bought |",
        "| `return_rate` | Value of cancelled/returned lines ÷ value bought (capped at 1) |",
        "| `tenure_days` | Days from the first purchase to the snapshot |",
        "",
        "## Skew before and after the transform",
        "",
        "Clustering uses distances, so a few very large customers would dominate raw values. "
        f"`{'`, `'.join(LOG_FEATURES)}` are log1p-transformed; then every feature is "
        "standardised (mean 0, standard deviation 1). Skewness near 0 = symmetric.",
        "",
        "| Feature | Median | Mean | Max | Skewness (raw) | Skewness (used for clustering) |",
        "|---|---:|---:|---:|---:|---:|",
        *[f"| `{n}` | {r['median']:,.2f} | {r['mean']:,.2f} | {r['max']:,.2f} "
          f"| {r['skew_raw']:.1f} | {r['skew_used']:.2f} |" for n, r in stats.iterrows()],
        "",
        f"Customers with at least one return: {(f['return_rate'] > 0).mean():.0%}. "
        f"One-order customers: {(f['frequency'] == 1).mean():.0%}.",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    logger.info("\n%s", stats.round(2).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
