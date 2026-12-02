"""Data loading and small diagnostics that are not tied to one workflow stage."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd


def load_dataframe(path, fmt: Optional[str] = None, **kwargs) -> pd.DataFrame:
    """Load a table from disk into a pandas DataFrame.

    The file format is taken from the file extension unless ``fmt`` is given. Supported formats are
    CSV (.csv, .txt), pickle (.pkl, .pickle), parquet (.parquet) and feather (.feather).

    Only load pickle files from sources you trust: unpickling can run arbitrary code.

    Args:
        path (str or Path): Path to the file.
        fmt (str, optional): Format name ("csv", "txt", "pkl", "pickle", "parquet" or "feather"),
            overriding the extension.
        **kwargs: Passed on to the pandas reader (e.g. ``sep`` or ``usecols`` for CSV files).

    Returns:
        pd.DataFrame: The loaded table.

    Raises:
        ValueError: If the format is not supported.
    """
    path = Path(path)
    fmt = (fmt or path.suffix.lstrip(".")).lower()
    readers = {
        "csv": pd.read_csv, "txt": pd.read_csv,
        "pkl": pd.read_pickle, "pickle": pd.read_pickle,
        "parquet": pd.read_parquet, "feather": pd.read_feather,
    }
    if fmt not in readers:
        raise ValueError(f"Unsupported format {fmt!r}; choose from {sorted(readers)}")
    return readers[fmt](path, **kwargs)


def autocorrelation_matrix(df: pd.DataFrame, max_lag: int = 20,
                           columns: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Compute the autocorrelation of each column at lags 0 to ``max_lag``.

    Each column's NaNs are dropped, then the Pearson correlation between the series and itself shifted
    by k rows is computed for every lag k. The rows are used in their current order, so sort the
    DataFrame first (e.g. by profile and depth) if the order matters.

    Args:
        df (pd.DataFrame): Data to analyse.
        max_lag (int): Largest lag, in rows, to compute. Defaults to 20.
        columns (Sequence[str], optional): Columns to analyse. Defaults to all numeric columns.

    Returns:
        pd.DataFrame: One row per column and one column per lag (0 to ``max_lag``). The value at lag 0
        is always 1.

    Raises:
        ValueError: If there are no columns to analyse.
    """
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()
    if not len(columns):
        raise ValueError("No numeric columns to analyse.")
    lags = list(range(max_lag + 1))
    data = {c: [df[c].dropna().autocorr(lag=k) for k in lags] for c in columns}
    out = pd.DataFrame(data, index=lags).T
    out.columns.name = "lag"
    return out
