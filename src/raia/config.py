"""Shared configuration: column names, column-name prefixes and input validation.

Every public function in raia takes a ``cols`` argument holding a :class:`Columns` object. Describing your
dataset's column names once in a ``Columns`` object is all that is needed to use raia with data whose
columns are named differently from the defaults.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

import pandas as pd


@dataclass(frozen=True)
class Columns:
    """Names of the DataFrame columns that raia reads.

    The defaults match the Arctic profile dataset used to develop raia. Create your own instance when
    your columns are named differently, e.g. ``Columns(lat="lat", lon="lon")``; fields you do not set
    keep their default names.

    Attributes:
        lat (str): Latitude in degrees north.
        lon (str): Longitude in degrees east.
        depth (str): Depth in metres, positive downwards.
        temperature (str): Conservative Temperature in °C.
        salinity (str): Absolute Salinity in g/kg.
        profile (str): Identifier of each profile (cast).
        source (str): Identifier of the data source (cruise, platform, ...). Together with ``profile``
            it identifies a profile uniquely; it may be absent from the data.
        year (str): Year of each observation, used for time periods.
        month (str): Calendar month of each observation (1-12).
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
"""The default :class:`Columns` used when no ``cols`` argument is given."""

# Column-name prefixes written by GMMEnsemble.add_to_dataframe and read by the plotting functions.
PROB_PREFIX = "prob_cluster_"
VAR_PREFIX = "var_per_sample_"
LABEL_COL = "gmm_label"

# Water-mass fraction columns of the Oglethorpe et al. (2026) dataset, used as the default by
# raia.plotting.plot_section_water_masses.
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
    """Check that a DataFrame contains all the required columns.

    Args:
        df (pd.DataFrame): The table to check.
        names (Iterable[str]): Column names that must be present.
        what (str): How to refer to ``df`` in the error message. Defaults to "DataFrame".

    Raises:
        KeyError: If any column is missing. The message lists every missing column at once.
    """
    missing = [n for n in names if n not in df.columns]
    if missing:
        raise KeyError(f"{what} is missing required column(s): {missing}")


def resolve_profile_keys(df: pd.DataFrame, cols: Columns) -> List[str]:
    """Return the columns that together identify one profile.

    Profiles are identified by the source and profile-number columns when both are present, so that
    profile numbers repeated across sources are kept apart. Without a source column the profile number
    alone is used.

    Args:
        df (pd.DataFrame): Profile data.
        cols (Columns): Column names of ``df``.

    Returns:
        List[str]: ``[cols.source, cols.profile]`` or ``[cols.profile]``.

    Raises:
        KeyError: If ``df`` has no profile column.
    """
    if cols.profile not in df.columns:
        raise KeyError(f"DataFrame is missing the profile column {cols.profile!r}")
    return [k for k in (cols.source, cols.profile) if k in df.columns]
