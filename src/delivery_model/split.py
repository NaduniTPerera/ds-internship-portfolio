"""Time-based train / validation / test split (Day 4 Task 3).

Orders are split by their prediction time (approval):
    train       : before 2018-01-01      (Sept 2016 - Dec 2017)
    validation  : 2018-01-01 - 2018-04-30
    test        : 2018-05-01 onwards     (the most recent period, used once at the end)

Why not a random split: the model is used on FUTURE orders. A random split puts
orders from the same weeks in train and test, so the model learns each period's
conditions (e.g. the March 2018 surge in late deliveries) and is graded on the
same period. The score looks better than what production will see.
"""

import pandas as pd

from delivery_model.features import TARGET, TIME_COLUMN

VAL_START = pd.Timestamp("2018-01-01")
TEST_START = pd.Timestamp("2018-05-01")


def time_split(df: pd.DataFrame, val_start: pd.Timestamp = VAL_START,
               test_start: pd.Timestamp = TEST_START) -> dict[str, pd.DataFrame]:
    t = df[TIME_COLUMN]
    return {
        "train": df[t < val_start],
        "val": df[(t >= val_start) & (t < test_start)],
        "test": df[t >= test_start],
    }


def split_summary(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return pd.DataFrame([{
        "split": name,
        "from": part[TIME_COLUMN].min().date(),
        "to": part[TIME_COLUMN].max().date(),
        "orders": len(part),
        "late": int(part[TARGET].sum()),
        "late_rate": part[TARGET].mean(),
    } for name, part in splits.items()])
