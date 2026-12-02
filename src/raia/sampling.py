"""Spatial and temporal binning and subsampling of unevenly sampled data.

Ocean observations are often crowded into a few well-visited regions and periods. The functions here
bin the data, find a per-bin cap from the distribution of bin counts, and randomly thin crowded bins
down to that cap, leaving sparse bins untouched.

All functions share one set of bin-assignment functions (:func:`xy_bin_ids` and :func:`latlon_bin_ids`),
so thresholds, samplers and density maps always agree on which bin a point belongs to. Input
DataFrames are never modified.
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
    """The bin of every point on a 2-D grid.

    Attributes:
        ids (np.ndarray): Flat bin index of each point, ``ix * n_y + iy``.
        ix (np.ndarray): Bin index of each point along the first axis (x or longitude).
        iy (np.ndarray): Bin index of each point along the second axis (y or latitude).
        x_edges (np.ndarray): Bin edges along the first axis.
        y_edges (np.ndarray): Bin edges along the second axis.
    """

    ids: np.ndarray
    ix: np.ndarray
    iy: np.ndarray
    x_edges: np.ndarray
    y_edges: np.ndarray

    @property
    def shape(self):
        """tuple[int, int]: Number of bins along each axis, (n_x, n_y)."""
        return len(self.x_edges) - 1, len(self.y_edges) - 1

    def counts_grid(self) -> np.ndarray:
        """Count the points in every bin.

        Returns:
            np.ndarray: Integer array of shape (n_x, n_y), including empty bins.
        """
        nx, ny = self.shape
        return np.bincount(self.ids, minlength=nx * ny).reshape(nx, ny)


def _digitize(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Bin index of each value; values on or beyond the outer edges go into the first or last bin."""
    return np.clip(np.digitize(values, edges) - 1, 0, len(edges) - 2)


def xy_bin_ids(df: pd.DataFrame, n_x_bins: int = 100, n_y_bins: int = 100,
               cols: Columns = DEFAULT_COLUMNS, crs: str = NORTH_POLAR_STEREO,
               extent: Optional[Sequence[float]] = None) -> BinAssignment:
    """Assign points to a regular grid in a projected coordinate system.

    Longitudes and latitudes are projected (by default onto the north polar stereographic projection),
    and the projected plane is divided into ``n_x_bins`` × ``n_y_bins`` equal rectangles. Points on the
    outer edges belong to the outermost bins.

    Args:
        df (pd.DataFrame): Data with longitude and latitude columns.
        n_x_bins (int): Number of bins along x. Defaults to 100.
        n_y_bins (int): Number of bins along y. Defaults to 100.
        cols (Columns): Column names of ``df``. Defaults to :data:`raia.DEFAULT_COLUMNS`.
        crs (str): Projection used for binning. Defaults to north polar stereographic.
        extent (Sequence[float], optional): Grid limits (xmin, xmax, ymin, ymax) in projected units.
            Defaults to the extent of the data. Fix it to compare bins between different datasets.

    Returns:
        BinAssignment: Bin of every point, and the bin edges.

    Raises:
        KeyError: If the longitude or latitude column is missing.
        ValueError: If a coordinate is NaN or infinite.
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
    """Assign points to longitude/latitude bins.

    Longitude bins are ``lon_step`` degrees wide. Latitude edges are evenly spaced in sin(latitude) by
    default, so all bins cover the same area (see :func:`raia.geo.lat_edges`). When ``lon_range`` spans
    360°, longitudes are first wrapped into it.

    Points outside ``lat_range`` are put into the nearest edge bin, and a warning says how many there are.

    Args:
        df (pd.DataFrame): Data with longitude and latitude columns.
        lon_step (float): Bin width in degrees of longitude. Defaults to 5.
        lat_step (float): Nominal bin height in degrees of latitude. Defaults to 5.
        lat_range (tuple[float, float]): Southern and northern grid limits. Defaults to (55, 90).
        lon_range (tuple[float, float]): Western and eastern grid limits. Defaults to (-180, 180).
        equal_area (bool): Use equal-area latitude bins. Defaults to True.
        cols (Columns): Column names of ``df``. Defaults to :data:`raia.DEFAULT_COLUMNS`.

    Returns:
        BinAssignment: Bin of every point, and the longitude (x) and latitude (y) edges.

    Raises:
        KeyError: If the longitude or latitude column is missing.
        ValueError: If a coordinate is NaN or infinite.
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
    """Result of a bin-count threshold search.

    Attributes:
        value (int): Number of points at which each bin should be capped.
        index (int or None): Position of the threshold in ``sorted_counts``, or None if no transition
            was found and the largest count was used instead.
        sorted_counts (np.ndarray): Counts of the occupied bins in increasing order.
        quantile (float): Quantile used to define a large jump.
    """

    value: int
    index: Optional[int]
    sorted_counts: np.ndarray
    quantile: float


def bin_occupancy(ids: np.ndarray) -> np.ndarray:
    """Count the points in each occupied bin.

    Args:
        ids (np.ndarray): Bin id of every point.

    Returns:
        np.ndarray: Number of points in each bin that has at least one point (empty bins are left out).
    """
    return np.unique(ids, return_counts=True)[1]


def find_count_threshold(counts, quantile: float = 0.95, on_missing: str = "max") -> ThresholdResult:
    """Find the bin count above which bins are considered oversampled.

    The bin counts are sorted and the jumps between consecutive counts are computed. The first jump
    larger than the ``quantile`` of all jumps marks the transition from ordinary bins to oversampled
    ones, and the count just below that jump is the threshold.

    Args:
        counts (array-like): Number of points in each occupied bin.
        quantile (float): Quantile of the jumps that a jump must exceed to count as a transition.
            Higher values find a later transition, i.e. a higher threshold and less thinning.
            Defaults to 0.95.
        on_missing (str): What to do when no jump qualifies: "max" returns the largest count (so no bin
            is capped); "raise" raises ValueError. Defaults to "max".

    Returns:
        ThresholdResult: The threshold and the sorted counts.

    Raises:
        ValueError: If ``on_missing`` is invalid, ``counts`` is empty, or no transition is found and
            ``on_missing="raise"``.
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
    """Find the per-bin cap for data binned on a projected grid.

    Combines :func:`xy_bin_ids` and :func:`find_count_threshold`.

    Args:
        df (pd.DataFrame): Data with longitude and latitude columns.
        n_x_bins (int): Number of bins along x. Defaults to 100.
        n_y_bins (int): Number of bins along y. Defaults to 100.
        quantile (float): Jump quantile defining the transition. Defaults to 0.95.
        cols (Columns): Column names of ``df``. Defaults to :data:`raia.DEFAULT_COLUMNS`.
        crs (str): Projection used for binning. Defaults to north polar stereographic.
        on_missing (str): "max" or "raise", see :func:`find_count_threshold`. Defaults to "max".

    Returns:
        ThresholdResult: The threshold and the sorted bin counts (plot them with
        :func:`raia.plotting.plot_bin_counts`).
    """
    ba = xy_bin_ids(df, n_x_bins, n_y_bins, cols, crs)
    return find_count_threshold(bin_occupancy(ba.ids), quantile, on_missing)


def latlon_count_threshold(df, lon_step=5.0, lat_step=5.0, quantile=0.95, cols=DEFAULT_COLUMNS,
                           on_missing="max", **bin_kwargs) -> ThresholdResult:
    """Find the per-bin cap for data binned on a longitude/latitude grid.

    Combines :func:`latlon_bin_ids` and :func:`find_count_threshold`.

    Args:
        df (pd.DataFrame): Data with longitude and latitude columns.
        lon_step (float): Bin width in degrees of longitude. Defaults to 5.
        lat_step (float): Nominal bin height in degrees of latitude. Defaults to 5.
        quantile (float): Jump quantile defining the transition. Defaults to 0.95.
        cols (Columns): Column names of ``df``. Defaults to :data:`raia.DEFAULT_COLUMNS`.
        on_missing (str): "max" or "raise", see :func:`find_count_threshold`. Defaults to "max".
        **bin_kwargs: Other :func:`latlon_bin_ids` arguments (``lat_range``, ``lon_range``, ``equal_area``).

    Returns:
        ThresholdResult: The threshold and the sorted bin counts.
    """
    ba = latlon_bin_ids(df, lon_step, lat_step, cols=cols, **bin_kwargs)
    return find_count_threshold(bin_occupancy(ba.ids), quantile, on_missing)


# --------------------------------------------------------------------------- sampling
def cap_per_bin(df: pd.DataFrame, ids: np.ndarray, cap: int, random_state: RandomState = None) -> pd.DataFrame:
    """Randomly keep at most ``cap`` rows in each bin.

    Bins with ``cap`` rows or fewer are kept whole. In larger bins, ``cap`` rows are chosen at random
    without replacement. The kept rows stay in the same order as in ``df``.

    Args:
        df (pd.DataFrame): Data to thin.
        ids (np.ndarray): Bin id of every row of ``df`` (any hashable integer labels).
        cap (int): Maximum number of rows per bin; must be at least 1.
        random_state (int, np.random.Generator or None): Seed or generator for reproducible sampling.

    Returns:
        pd.DataFrame: Copy of the selected rows, keeping the index of ``df``.

    Raises:
        ValueError: If ``cap`` < 1 or ``ids`` does not have one entry per row.
    """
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
    """Thin the data so that no bin of a projected grid holds more than ``thresh`` points.

    Args:
        df (pd.DataFrame): Data with longitude and latitude columns.
        thresh (int): Maximum number of points per bin, e.g. ``xy_count_threshold(df).value``.
        n_x_bins (int): Number of bins along x. Defaults to 100.
        n_y_bins (int): Number of bins along y. Defaults to 100.
        cols (Columns): Column names of ``df``. Defaults to :data:`raia.DEFAULT_COLUMNS`.
        crs (str): Projection used for binning. Defaults to north polar stereographic.
        random_state (int, np.random.Generator or None): Seed or generator for reproducible sampling.

    Returns:
        pd.DataFrame: Copy of the selected rows, keeping the index of ``df``.
    """
    ba = xy_bin_ids(df, n_x_bins, n_y_bins, cols, crs)
    return cap_per_bin(df, ba.ids, thresh, random_state)


def cap_latlon_bins(df, thresh, lon_step=5.0, lat_step=5.0, cols=DEFAULT_COLUMNS,
                    random_state: RandomState = None, **bin_kwargs):
    """Thin the data so that no longitude/latitude bin holds more than ``thresh`` points.

    Args:
        df (pd.DataFrame): Data with longitude and latitude columns.
        thresh (int): Maximum number of points per bin, e.g. ``latlon_count_threshold(df).value``.
        lon_step (float): Bin width in degrees of longitude. Defaults to 5.
        lat_step (float): Nominal bin height in degrees of latitude. Defaults to 5.
        cols (Columns): Column names of ``df``. Defaults to :data:`raia.DEFAULT_COLUMNS`.
        random_state (int, np.random.Generator or None): Seed or generator for reproducible sampling.
        **bin_kwargs: Other :func:`latlon_bin_ids` arguments (``lat_range``, ``lon_range``, ``equal_area``).

    Returns:
        pd.DataFrame: Copy of the selected rows, keeping the index of ``df``.
    """
    ba = latlon_bin_ids(df, lon_step, lat_step, cols=cols, **bin_kwargs)
    return cap_per_bin(df, ba.ids, thresh, random_state)


@dataclass(frozen=True)
class Period:
    """A time period with its own bin-count threshold quantile, for :func:`stratified_sample`.

    The period covers ``start <= t < end`` on the time column (by default the year).

    Attributes:
        start (float): First time value included.
        end (float): First time value excluded.
        quantile (float): Jump quantile used to find this period's threshold, in (0, 1].

    Raises:
        ValueError: If ``start >= end`` or ``quantile`` is outside (0, 1].
    """

    start: float
    end: float
    quantile: float

    def __post_init__(self):
        """Check that the period is non-empty and the quantile is valid."""
        if not self.start < self.end:
            raise ValueError("Period.start must be < Period.end")
        if not 0.0 < self.quantile <= 1.0:
            raise ValueError("Period.quantile must be in (0, 1]")


def stratified_sample(df: pd.DataFrame, periods: Sequence[Period], *, cols: Columns = DEFAULT_COLUMNS,
                      time_col: Optional[str] = None, month_col: Optional[str] = None,
                      n_x_bins: int = 100, n_y_bins: int = 100, crs: str = NORTH_POLAR_STEREO,
                      equalize_months: bool = True, on_missing_threshold: str = "max",
                      random_state: RandomState = 22) -> pd.DataFrame:
    """Subsample the data to reduce spatial, temporal and seasonal sampling bias.

    For each period separately:

    1. the rows in the period are binned on a projected grid (:func:`xy_bin_ids`);
    2. a cap is found from the distribution of bin counts with the period's own quantile
       (:func:`find_count_threshold`);
    3. every bin is randomly thinned to that cap (:func:`cap_per_bin`).

    The thinned periods are combined. With ``equalize_months=True``, every calendar month is then
    thinned to the mean number of rows per month, so that the seasonal cycle is sampled more evenly.

    Args:
        df (pd.DataFrame): Data with longitude, latitude, time and (if ``equalize_months``) month columns.
        periods (Sequence[Period]): Time periods to treat separately. Rows outside all periods are dropped.
        cols (Columns): Column names of ``df``. Defaults to :data:`raia.DEFAULT_COLUMNS`.
        time_col (str, optional): Column the periods refer to. Defaults to ``cols.year``.
        month_col (str, optional): Calendar-month column. Defaults to ``cols.month``.
        n_x_bins (int): Number of bins along x. Defaults to 100.
        n_y_bins (int): Number of bins along y. Defaults to 100.
        crs (str): Projection used for binning. Defaults to north polar stereographic.
        equalize_months (bool): Thin every month to the mean monthly count afterwards. Defaults to True.
        on_missing_threshold (str): "max" or "raise", see :func:`find_count_threshold`. Defaults to "max".
        random_state (int, np.random.Generator or None): Seed or generator for reproducible sampling.
            Defaults to 22.

    Returns:
        pd.DataFrame: The subsample, with a new 0..n-1 index.

    Raises:
        KeyError: If a required column is missing.
        ValueError: If no rows fall inside any period.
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
    """Subsample the data with two time periods, each with its own threshold quantile.

    A shortcut for :func:`stratified_sample` with two periods, a 100 × 100 polar-stereographic grid and
    month equalisation. The defaults are the settings used for the Arctic dataset: 1980-1999 with
    quantile 0.99 and 2000-2022 with quantile 0.935.

    Args:
        df (pd.DataFrame): Data with longitude, latitude, year and month columns.
        seed (int): Random seed. Defaults to 22.
        year_rng_0 (tuple[int, int]): First period as (start, end), end excluded. Defaults to (1980, 2000).
        year_rng_1 (tuple[int, int]): Second period as (start, end), end excluded. Defaults to (2000, 2023).
        threshold_qtl_0 (float): Jump quantile for the first period. Defaults to 0.99.
        threshold_qtl_1 (float): Jump quantile for the second period. Defaults to 0.935.
        cols (Columns): Column names of ``df``. Defaults to :data:`raia.DEFAULT_COLUMNS`.

    Returns:
        pd.DataFrame: The subsample, with a new 0..n-1 index.
    """
    periods = [Period(*year_rng_0, threshold_qtl_0), Period(*year_rng_1, threshold_qtl_1)]
    return stratified_sample(df, periods, cols=cols, random_state=seed)


def sample_equal_per_bin(df: pd.DataFrame, n_x_bins: int = 100, n_y_bins: int = 100, n_depth_bins: int = 5,
                         depth_edges: Optional[Sequence[float]] = None, mode: Union[str, int] = "min",
                         cols: Columns = DEFAULT_COLUMNS, crs: str = NORTH_POLAR_STEREO,
                         random_state: RandomState = 22, keep_bin_columns: bool = False) -> pd.DataFrame:
    """Subsample the data evenly across 3-D (x, y, depth) bins.

    Points are binned on a projected horizontal grid and into depth bins, and every occupied bin is
    randomly thinned to the same cap.

    Args:
        df (pd.DataFrame): Data with longitude, latitude and depth columns.
        n_x_bins (int): Number of bins along x. Defaults to 100.
        n_y_bins (int): Number of bins along y. Defaults to 100.
        n_depth_bins (int): Number of equal-width depth bins between the shallowest and deepest point.
            Ignored if ``depth_edges`` is given. Defaults to 5.
        depth_edges (Sequence[float], optional): Explicit depth-bin edges in metres.
        mode (str or int): The cap: "min" is the count of the least-populated bin (every bin ends up
            the same size); "mean" is the rounded mean count (bins smaller than that are kept whole);
            an int is used directly. Defaults to "min".
        cols (Columns): Column names of ``df``. Defaults to :data:`raia.DEFAULT_COLUMNS`.
        crs (str): Projection used for binning. Defaults to north polar stereographic.
        random_state (int, np.random.Generator or None): Seed or generator. Defaults to 22.
        keep_bin_columns (bool): Add ``x_bin``, ``y_bin`` and ``depth_bin`` columns with each row's bin
            indices to the result. Defaults to False.

    Returns:
        pd.DataFrame: Copy of the selected rows, keeping the index of ``df``.

    Raises:
        ValueError: If ``mode`` is invalid.
    """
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
