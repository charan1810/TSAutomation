# time_series_module.py
import pandas as pd
from darts import TimeSeries

def create_series(df: pd.DataFrame, date_col: str, target_col: str,
                  group_col: str=None, group_val=None) -> TimeSeries:
    """Returns a univariate TimeSeries for one group (or the whole)."""
    if group_col and group_val is not None:
        sub = df[df[group_col] == group_val]
    else:
        sub = df
    ts_df = sub[[date_col, target_col]].set_index(date_col).resample('D').mean().ffill().bfill()
    return TimeSeries.from_dataframe(ts_df, value_cols=target_col)
