"""Spatial / temporal binning and sampling.

Design: one set of bin-assignment functions (``xy_bin_ids``, ``latlon_bin_ids``) is shared
by the threshold finder, the samplers and the density plots, so they always agree on which
bin a point belongs to. Input DataFrames are never modified.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd

from .config import DEFAULT_COLUMNS, Columns, require_columns
from .geo import NORTH_POLAR_STEREO, lat_edges, lon_edges, project_lonlat

RandomState = Union[None, int, np.random.Generator]


# --------------------------------------------------------------------------- bin assignment
@dataclass(frozen=True)
class BinAssignment:
    ids: np.ndarray        # flat bin id = ix * n_y + iy
    ix: np.ndarray
    iy: np.ndarray
    x_edges: np.ndarray
    y_edges: np.ndarray

    @property
    def shape(self):
        return len(self.x_edges) - 1, len(self.y_edges) - 1

    def counts_grid(self) -> np.ndarray:
        nx, ny = self.shape
        return np.bincount(self.ids, minlength=nx * ny).reshape(nx, ny)


def _digitize(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.clip(np.digitize(values, edges) - 1, 0, len(edges) - 2)


def xy_bin_ids(df: pd.DataFrame, n_x_bins: int = 100, n_y_bins: int = 100,
               cols: Columns = DEFAULT_COLUMNS, crs: str = NORTH_POLAR_STEREO,
               extent: Optional[Sequence[float]] = None) -> BinAssignment:
    """Assign points to a regular grid in projected space.

    ``extent`` = (xmin, xmax, ymin, ymax); defaults to the data extent (as the original did).
    """
    require_columns(df, [cols.lon, cols.lat])
    x, y = project_lonlat(df[cols.lon].to_numpy(), df[cols.lat].to_numpy(), crs)
    if extent is None:
        extent = (x.min(), x.max(), y.min(), y.max())
    xe = np.linspace(extent[0], extent[1], n_x_bins + 1)
    ye = np.linspace(extent[2], extent[3], n_y_bins + 1)
    ix, iy = _digitize(x, xe), _digitize(y, ye)
    return BinAssignment(ix.astype(np.int64) * n_y_bins + iy, ix, iy, xe, ye)


def latlon_bin_ids(df: pd.DataFrame, lon_step: float = 5.0, lat_step: float = 5.0,
                   lat_range=(55.0, 90.0), lon_range=(-180.0, 180.0), equal_area: bool = True,
                   cols: Columns = DEFAULT_COLUMNS) -> BinAssignment:
    """Assign points to lon/lat bins (equal-area in latitude by default).

    Points outside ``lat_range`` are clipped into the nearest edge bin (as in the original
    code); a warning reports how many.
    """
    require_columns(df, [cols.lon, cols.lat])
    lon = np.asarray(df[cols.lon], dtype=float)
    lat = np.asarray(df[cols.lat], dtype=float)
    if not (np.isfinite(lon).all() and np.isfinite(lat).all()):
        raise ValueError("Non-finite longitude/latitude found; drop or fill NaNs before binning.")
    if np.isclose(lon_range[1] - lon_range[0], 360.0):
        lon = (lon - lon_range[0]) % 360.0 + lon_range[0]
    n_out = int(((lat < lat_range[0]) | (lat > lat_range[1])).sum())
    if n_out:
        warnings.warn(f"{n_out} point(s) lie outside lat_range={lat_range}; they were clipped into edge bins.")
    xe = lon_edges(lon_range[0], lon_range[1], lon_step)
    ye = lat_edges(lat_range[0], lat_range[1], lat_step, equal_area)
    ix, iy = _digitize(lon, xe), _digitize(lat, ye)
    return BinAssignment(ix.astype(np.int64) * (len(ye) - 1) + iy, ix, iy, xe, ye)


# --------------------------------------------------------------------------- thresholds
@dataclass(frozen=True)
class ThresholdResult:
    value: int                    # count at which to cap each bin
    index: Optional[int]          # position of the transition in ``sorted_counts`` (None if fallback used)
    sorted_counts: np.ndarray
    quantile: float


def bin_occupancy(ids: np.ndarray) -> np.ndarray:
    """Point counts of the occupied bins only."""
    return np.unique(ids, return_counts=True)[1]


def find_count_threshold(counts, quantile: float = 0.95, on_missing: str = "max") -> ThresholdResult:
    """Histogram-style transition detection on sorted bin counts.

    The first jump between consecutive sorted counts that exceeds the ``quantile`` of all
    jumps marks the transition; the count just below the jump is returned. If no jump
    qualifies, ``on_missing='max'`` returns the largest count (i.e. no capping) and
    ``'raise'`` raises ValueError.
    """
    if on_missing not in ("max", "raise"):
        raise ValueError("on_missing must be 'max' or 'raise'")
    s = np.sort(np.asarray(counts))
    if s.size > 1:
        d = np.diff(s)
        idx = np.flatnonzero(d > np.quantile(d, quantile))
        if idx.size:
            return ThresholdResult(int(s[idx[0]]), int(idx[0]), s, quantile)
    if on_missing == "raise" or s.size == 0:
        raise ValueError("No transition point found in the bin-count distribution.")
    return ThresholdResult(int(s[-1]), None, s, quantile)


def xy_count_threshold(df, n_x_bins=100, n_y_bins=100, quantile=0.95, cols=DEFAULT_COLUMNS,
                       crs=NORTH_POLAR_STEREO, on_missing="max") -> ThresholdResult:
    ba = xy_bin_ids(df, n_x_bins, n_y_bins, cols, crs)
    return find_count_threshold(bin_occupancy(ba.ids), quantile, on_missing)


def latlon_count_threshold(df, lon_step=5.0, lat_step=5.0, quantile=0.95, cols=DEFAULT_COLUMNS,
                           on_missing="max", **bin_kwargs) -> ThresholdResult:
    ba = latlon_bin_ids(df, lon_step, lat_step, cols=cols, **bin_kwargs)
    return find_count_threshold(bin_occupancy(ba.ids), quantile, on_missing)


# --------------------------------------------------------------------------- sampling
def cap_per_bin(df: pd.DataFrame, ids: np.ndarray, cap: int, random_state: RandomState = None) -> pd.DataFrame:
    """Keep at most ``cap`` randomly chosen rows per bin id (vectorised; original row order kept)."""
    cap = int(cap)
    if cap < 1:
        raise ValueError("cap must be >= 1")
    ids = np.asarray(ids)
    if len(ids) != len(df):
        raise ValueError("ids must have one entry per row of df")
    rng = np.random.default_rng(random_state)
    perm = rng.permutation(len(df))
    shuffled = ids[perm]
    rank = pd.Series(shuffled).groupby(shuffled).cumcount().to_numpy()
    keep = np.sort(perm[rank < cap])
    return df.iloc[keep].copy()


def cap_xy_bins(df, thresh, n_x_bins=100, n_y_bins=100, cols=DEFAULT_COLUMNS,
                crs=NORTH_POLAR_STEREO, random_state: RandomState = None):
    ba = xy_bin_ids(df, n_x_bins, n_y_bins, cols, crs)
    return cap_per_bin(df, ba.ids, thresh, random_state)


def cap_latlon_bins(df, thresh, lon_step=5.0, lat_step=5.0, cols=DEFAULT_COLUMNS,
                    random_state: RandomState = None, **bin_kwargs):
    ba = latlon_bin_ids(df, lon_step, lat_step, cols=cols, **bin_kwargs)
    return cap_per_bin(df, ba.ids, thresh, random_state)


@dataclass(frozen=True)
class Period:
    """Half-open interval [start, end) on the time column with its own threshold quantile."""
    start: float
    end: float
    quantile: float

    def __post_init__(self):
        if not self.start < self.end:
            raise ValueError("Period.start must be < Period.end")
        if not 0.0 < self.quantile <= 1.0:
            raise ValueError("Period.quantile must be in (0, 1]")


def stratified_sample(df: pd.DataFrame, periods: Sequence[Period], *, cols: Columns = DEFAULT_COLUMNS,
                      time_col: Optional[str] = None, month_col: Optional[str] = None,
                      n_x_bins: int = 100, n_y_bins: int = 100, crs: str = NORTH_POLAR_STEREO,
                      equalize_months: bool = True, on_missing_threshold: str = "max",
                      random_state: RandomState = 22) -> pd.DataFrame:
    """Generalisation of ``method34``.

    For each period: bin in projected space, find the occupancy threshold, cap every bin at
    it. Periods are concatenated; optionally every calendar month is then capped at the mean
    monthly count so the seasonal distribution is more uniform.
    """
    time_col = time_col or cols.year
    month_col = month_col or cols.month
    need = [time_col, cols.lon, cols.lat] + ([month_col] if equalize_months else [])
    require_columns(df, need)
    rng = np.random.default_rng(random_state)

    parts = []
    for p in periods:
        t = df[time_col]
        sub = df[(t >= p.start) & (t < p.end)]
        if sub.empty:
            warnings.warn(f"No rows in period [{p.start}, {p.end}); skipped.")
            continue
        ba = xy_bin_ids(sub, n_x_bins, n_y_bins, cols, crs)
        thr = find_count_threshold(bin_occupancy(ba.ids), p.quantile, on_missing_threshold)
        parts.append(cap_per_bin(sub, ba.ids, thr.value, rng))
    if not parts:
        raise ValueError("No rows fell inside any period.")
    out = pd.concat(parts, ignore_index=True)

    if equalize_months:
        cap = max(1, int(out.groupby(month_col).size().mean()))
        out = cap_per_bin(out, pd.factorize(out[month_col])[0], cap, rng).reset_index(drop=True)
    return out


def method34(df, seed=22, year_rng_0=(1980, 2000), year_rng_1=(2000, 2023),
             threshold_qtl_0=0.99, threshold_qtl_1=0.935, cols: Columns = DEFAULT_COLUMNS):
    """Backwards-compatible wrapper reproducing the original two-period configuration."""
    periods = [Period(*year_rng_0, threshold_qtl_0), Period(*year_rng_1, threshold_qtl_1)]
    return stratified_sample(df, periods, cols=cols, random_state=seed)


def sample_equal_per_bin(df: pd.DataFrame, n_x_bins: int = 100, n_y_bins: int = 100, n_depth_bins: int = 5,
                         depth_edges: Optional[Sequence[float]] = None, mode: Union[str, int] = "min",
                         cols: Columns = DEFAULT_COLUMNS, crs: str = NORTH_POLAR_STEREO,
                         random_state: RandomState = 22, keep_bin_columns: bool = False) -> pd.DataFrame:
    """Sample from (x, y, depth) bins. ``mode``: 'min' (smallest bin count), 'mean' (rounded mean
    count, small bins keep everything) or an int cap."""
    require_columns(df, [cols.depth])
    ba = xy_bin_ids(df, n_x_bins, n_y_bins, cols, crs)
    depth = df[cols.depth].to_numpy(dtype=float)
    if depth_edges is None:
        depth_edges = np.linspace(np.nanmin(depth), np.nanmax(depth), n_depth_bins + 1)
    depth_edges = np.asarray(depth_edges, dtype=float)
    iz = _digitize(depth, depth_edges)
    ids = ba.ids * (len(depth_edges) - 1) + iz
    counts = bin_occupancy(ids)
    if mode == "min":
        cap = counts.min()
    elif mode == "mean":
        cap = int(round(counts.mean()))
    elif isinstance(mode, (int, np.integer)):
        cap = int(mode)
    else:
        raise ValueError("mode must be 'min', 'mean' or an int")
    src = df.assign(x_bin=ba.ix, y_bin=ba.iy, depth_bin=iz) if keep_bin_columns else df
    return cap_per_bin(src, ids, max(1, cap), random_state)
