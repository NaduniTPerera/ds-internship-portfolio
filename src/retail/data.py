"""Load UCI Online Retail II (Day 6).

The source is one Excel file with two sheets (2009-2010 and 2010-2011). Excel is
slow to read, so both sheets are read ONCE and cached as Parquet with consistent
column names and types.

Download (public, no login) into data/raw/online_retail/ and unzip:
    https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip

Usage:
    uv run python -m retail.data       # build the raw Parquet cache
"""

import argparse
import logging
import sys
import time

import pandas as pd

from ds_intern.config import PROCESSED_DATA_DIR, RAW_DATA_DIR

logger = logging.getLogger(__name__)

EXCEL_PATH = RAW_DATA_DIR / "online_retail" / "online_retail_II.xlsx"
RAW_PARQUET = PROCESSED_DATA_DIR / "online_retail_raw.parquet"
COLUMNS = {"Invoice": "invoice", "StockCode": "stock_code", "Description": "description",
           "Quantity": "quantity", "InvoiceDate": "invoice_date", "Price": "price",
           "Customer ID": "customer_id", "Country": "country"}


def read_excel() -> pd.DataFrame:
    if not EXCEL_PATH.exists():
        raise FileNotFoundError(f"{EXCEL_PATH} not found - download and unzip it first")
    sheets = pd.read_excel(EXCEL_PATH, sheet_name=None, engine="openpyxl",
                           dtype={"Invoice": str, "StockCode": str, "Description": str})
    df = pd.concat(sheets.values(), ignore_index=True).rename(columns=COLUMNS)
    df["invoice"] = df["invoice"].astype(str).str.strip()
    df["stock_code"] = df["stock_code"].astype(str).str.strip().str.upper()
    df["description"] = df["description"].astype("string").str.strip()
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    df["customer_id"] = df["customer_id"].astype("Int64")
    df["country"] = df["country"].astype("string")
    return df[list(COLUMNS.values())]


def load_raw() -> pd.DataFrame:
    """All rows exactly as published (from the Parquet cache, built if missing)."""
    if not RAW_PARQUET.exists():
        started = time.perf_counter()
        df = read_excel()
        RAW_PARQUET.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(RAW_PARQUET, index=False)
        logger.info("Read Excel in %.0f s -> %s (%d rows)", time.perf_counter() - started,
                    RAW_PARQUET, len(df))
    return pd.read_parquet(RAW_PARQUET)


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description="Build the Online Retail II Parquet cache.").parse_args(
        argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    df = load_raw()
    logger.info("%d rows, %s to %s, %d customers", len(df), df["invoice_date"].min(),
                df["invoice_date"].max(), df["customer_id"].nunique())
    return 0


if __name__ == "__main__":
    sys.exit(main())
