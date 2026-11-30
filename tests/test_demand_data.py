import pandas as pd
import pytest

from demand.data import check_grid, us_holidays


def grid(zones=(1, 2), hours=48) -> pd.DataFrame:
    ts = pd.date_range("2024-01-01", periods=hours, freq="h")
    return pd.DataFrame([(z, t, 0.0) for z in zones for t in ts],
                        columns=["zone_id", "hour_ts", "pickups"])


def test_complete_grid_passes():
    check_grid(grid())


def test_missing_hour_is_rejected():
    df = grid().drop(index=5)            # one zone loses one hour
    with pytest.raises(ValueError, match="incomplete"):
        check_grid(df)


def test_us_holidays_include_known_2024_dates():
    days = us_holidays()
    assert pd.Timestamp("2024-05-27") in days    # Memorial Day
    assert pd.Timestamp("2024-06-19") in days    # Juneteenth
    assert pd.Timestamp("2024-06-20") not in days
