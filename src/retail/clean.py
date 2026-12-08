"""Cleaning rules for Online Retail II (Day 6 Task 1).

Rules are applied in order; each removes rows (or, for cancellations, moves them to a
separate returns table used for the return-rate feature). Every rule is counted.

Usage:
    uv run python -m retail.clean
    -> data/processed/online_retail_sales.parquet, online_retail_returns.parquet,
       reports/day6/cleaning.md
"""

import argparse
import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from ds_intern.config import PROCESSED_DATA_DIR, PROJECT_ROOT
from retail.data import load_raw

logger = logging.getLogger(__name__)

SALES_PATH = PROCESSED_DATA_DIR / "online_retail_sales.parquet"
RETURNS_PATH = PROCESSED_DATA_DIR / "online_retail_returns.parquet"
REPORT_PATH = PROJECT_ROOT / "reports" / "day6" / "cleaning.md"

# Service / accounting codes, not products (checked one by one in the raw data).
# Real products with unusual codes (e.g. DCGS0058, SP1002) are NOT in this list.
NON_PRODUCT_CODES = {
    "POST", "DOT", "C2",                    # postage / carriage
    "M", "ADJUST", "ADJUST2", "B",          # manual entries, adjustments, bad debt
    "D", "S",                               # discount, samples
    "BANK CHARGES", "AMAZONFEE", "CRUK",    # fees and commissions
    "TEST001", "TEST002",                   # test products
}
NON_PRODUCT_PREFIXES = ("GIFT_",)          # gift vouchers (money, not merchandise)
WHOLESALE_QUANTITY = 5_000                 # above the 99.99th percentile (3,000 units)


@dataclass(frozen=True)
class Rule:
    name: str
    description: str
    remove: Callable[[pd.DataFrame], pd.Series]


def is_non_product(codes: pd.Series) -> pd.Series:
    return codes.isin(NON_PRODUCT_CODES) | codes.str.startswith(NON_PRODUCT_PREFIXES)


RULES = [
    Rule("exact_duplicates", "Exact duplicate rows (every column identical)",
         lambda d: d.duplicated()),
    Rule("adjustment_invoices", "Invoices starting with 'A' (bad-debt accounting entries)",
         lambda d: d["invoice"].str.startswith("A")),
    Rule("cancellations", "Invoices starting with 'C' (cancellations / returns; moved to a "
         "separate returns table for the return-rate feature)",
         lambda d: d["invoice"].str.startswith("C")),
    Rule("non_positive_quantity", "Quantity <= 0 on a normal invoice (stock adjustments such "
         "as 'damages', 'missing', 'check'; none have a customer)",
         lambda d: d["quantity"] <= 0),
    Rule("non_positive_price", "Price <= 0 (free items and price adjustments)",
         lambda d: d["price"] <= 0),
    Rule("non_product_codes", "Service codes, not products: postage, carriage, manual, "
         "adjustments, discount, samples, fees, tests, gift vouchers",
         lambda d: is_non_product(d["stock_code"])),
    Rule("missing_customer", "No Customer ID: the sale cannot be linked to a customer",
         lambda d: d["customer_id"].isna()),
    Rule("wholesale_outliers", f"Quantity > {WHOLESALE_QUANTITY:,} on one line (extreme "
         "wholesale orders; the two largest, 80,995 and 74,215 units, were cancelled at once)",
         lambda d: d["quantity"] > WHOLESALE_QUANTITY),
]


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Apply RULES in order. Returns (sales, returns, per-rule counts)."""
    df = raw.copy()
    df["revenue"] = df["quantity"] * df["price"]
    log, returns = [], None
    for rule in RULES:
        mask = rule.remove(df).fillna(False).astype(bool)
        if rule.name == "cancellations":
            returns = df[mask & df["customer_id"].notna()].copy()
        log.append({"rule": rule.name, "description": rule.description,
                    "rows_removed": int(mask.sum()),
                    "revenue_removed": df.loc[mask, "revenue"].sum(),
                    "rows_left": int((~mask).sum())})
        df = df[~mask]
    df = df.reset_index(drop=True)
    df["customer_id"] = df["customer_id"].astype("int64")
    return df, returns.reset_index(drop=True), pd.DataFrame(log)


def write_report(raw: pd.DataFrame, sales: pd.DataFrame, returns: pd.DataFrame,
                 log: pd.DataFrame) -> None:
    raw_rev = (raw["quantity"] * raw["price"]).sum()
    is_sale = ~raw["invoice"].str.startswith(("C", "A"))
    raw_sales_rev = raw["quantity"] * raw["price"]
    missing = raw["customer_id"].isna()
    missing_rows = missing.mean()
    missing_revenue = raw_sales_rev[is_sale & missing].sum() / raw_sales_rev[is_sale].sum()
    lines = [
        "# Day 6 - Cleaning rules (Online Retail II)",
        "",
        f"Raw: {len(raw):,} rows, {raw['invoice_date'].min():%Y-%m-%d} to "
        f"{raw['invoice_date'].max():%Y-%m-%d}, revenue {raw_rev:,.0f} GBP. Rules are applied "
        "in this order (counts depend on the order). Code: `src/retail/clean.py`.",
        "",
        "| # | Rule | What it removes | Rows removed | Revenue removed (GBP) | Rows left |",
        "|---:|---|---|---:|---:|---:|",
        *[f"| {i} | `{r.rule}` | {r.description} | {r.rows_removed:,} | "
          f"{r.revenue_removed:,.0f} | {r.rows_left:,} |"
          for i, r in enumerate(log.itertuples(), 1)],
        "",
        f"**Clean sales:** {len(sales):,} rows ({len(sales) / len(raw):.1%} of raw), "
        f"{sales['customer_id'].nunique():,} customers, {sales['invoice'].nunique():,} invoices, "
        f"revenue {sales['revenue'].sum():,.0f} GBP.",
        f"**Returns table:** {len(returns):,} cancellation lines with a customer "
        f"({returns['customer_id'].nunique():,} customers), used for each customer's "
        "return rate.",
        "",
        "## Why these rules",
        "",
        "- **Product codes:** a pattern such as '5 digits + letters' would also delete real "
        "products with unusual codes (e.g. `DCGS0058` 'MISO PRETTY GUM', `SP1002` 'KID'S "
        "CHALKBOARD/EASEL'). Service codes are therefore listed explicitly after checking "
        "each one.",
        "- **Cancellations** are not sales, but they are kept separately: how often a customer "
        "returns goods is useful behaviour for segmentation.",
        f"- **Missing Customer ID** affects {missing_rows:.1%} of raw rows but only "
        f"{missing_revenue:.1%} of sales revenue. Those sales are real, but they cannot be "
        "attributed to a customer, so they cannot be used for cohorts, RFM or CLV.",
        "- **Wholesale outliers:** the two largest lines (80,995 and 74,215 units) were "
        "cancelled immediately. Since cancellations are removed from sales, keeping the "
        "original lines would make those two customers look like top spenders.",
        "",
    ]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def load_clean() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(sales, returns) from the Parquet cache, built if missing."""
    if not SALES_PATH.exists():
        main([])
    return pd.read_parquet(SALES_PATH), pd.read_parquet(RETURNS_PATH)


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description="Clean Online Retail II.").parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    raw = load_raw()
    sales, returns, log = clean(raw)
    sales.to_parquet(SALES_PATH, index=False)
    returns.to_parquet(RETURNS_PATH, index=False)
    write_report(raw, sales, returns, log)
    summary = log[["rule", "rows_removed", "revenue_removed", "rows_left"]]
    logger.info("\n%s\nsales %d rows, %d customers; returns %d rows",
                summary.to_string(index=False),
                len(sales), sales["customer_id"].nunique(), len(returns))
    return 0


if __name__ == "__main__":
    sys.exit(main())
