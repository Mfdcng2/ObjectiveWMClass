"""Shared configuration: column names, default prefixes and validation helpers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

import pandas as pd


@dataclass(frozen=True)
class Columns:
    """Names of the columns used throughout the package.

    Every public function takes ``cols: Columns = DEFAULT_COLUMNS`` so that a dataset
    with different column names only needs one ``Columns(...)`` object, not code edits.
    """

    lat: str = "Latitude_[deg_N]"
    lon: str = "Longitude_[deg_E]"
    depth: str = "Depth_[m]"
    temperature: str = "Conservative_Temperature_[deg_C]"
    salinity: str = "Absolute_Salinity_[PSU]"
    profile: str = "Profile_Number"
    source: str = "Source"
    year: str = "year"
    month: str = "month"


DEFAULT_COLUMNS = Columns()

# Column-name prefixes written by GMMEnsemble.add_to_dataframe and read by the plotting helpers.
PROB_PREFIX = "prob_cluster_"
VAR_PREFIX = "var_per_sample_"
LABEL_COL = "gmm_label"

# Dataset-specific water-mass fraction columns (Oglethorpe et al. 2026 naming, as in the original code).
OGLETHORPE_WATER_MASS_COLUMNS = [
    "Arctic_Surface_Water_[fraction]",
    "Modified_summer_Pacific_Water_[fraction]",
    "Summer_Pacific_Water_[fraction]",
    "Winter_Pacific_Water_[fraction]",
    "Norwegian_Current_Water_[fraction]",
    "Atlantic_Water_[fraction]",
    "Brine-enriched_Water_[fraction]",
]


def require_columns(df: pd.DataFrame, names: Iterable[str], what: str = "DataFrame") -> None:
    """Raise a KeyError that lists every missing column at once."""
    missing = [n for n in names if n not in df.columns]
    if missing:
        raise KeyError(f"{what} is missing required column(s): {missing}")


def resolve_profile_keys(df: pd.DataFrame, cols: Columns) -> List[str]:
    """Columns that jointly identify one profile (source + profile number when both exist)."""
    if cols.profile not in df.columns:
        raise KeyError(f"DataFrame is missing the profile column {cols.profile!r}")
    return [k for k in (cols.source, cols.profile) if k in df.columns]
