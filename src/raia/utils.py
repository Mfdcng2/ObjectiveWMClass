"""I/O and small diagnostics that are not tied to a specific workflow stage."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd


def load_dataframe(path, fmt: Optional[str] = None, **kwargs) -> pd.DataFrame:
    """Load a table, inferring the format from the extension unless ``fmt`` is given.

    Supported: csv/txt, pickle (.pkl/.pickle), parquet, feather. Only load pickle
    files you trust: unpickling can execute arbitrary code.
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
    """Pearson autocorrelation at lags 0..max_lag; rows = columns, columns = lags."""
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()
    if not len(columns):
        raise ValueError("No numeric columns to analyse.")
    lags = list(range(max_lag + 1))
    data = {c: [df[c].dropna().autocorr(lag=k) for k in lags] for c in columns}
    out = pd.DataFrame(data, index=lags).T
    out.columns.name = "lag"
    return out
