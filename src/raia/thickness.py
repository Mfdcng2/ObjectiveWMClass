"""Probability-weighted thickness of water masses on a projected grid.

Each cluster's thickness in a water column is the depth integral of its membership probability: a
layer 10 m thick in which a cluster has probability 0.4 contributes 4 m. Thicknesses are computed for
every grid cell and time step whose profile covers the whole water column, down to a target depth or
the seafloor, whichever is shallower.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd

from .config import DEFAULT_COLUMNS, PROB_PREFIX, Columns, require_columns
from .geo import get_transformer, normalise_crs

STANDARD_DEPTHS_800 = np.array([5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95,
                                100, 125, 150, 175, 200, 225, 250, 275, 300, 325, 350, 375, 400, 425, 450,
                                475, 500, 550, 600, 650, 700, 750, 800], dtype=float)
"""Default interpolation depths in metres: every 5 m to 100 m, every 25 m to 500 m, every 50 m to 800 m."""

GRID_KEYS = ["x_bin", "y_bin", "time_bin"]
"""Columns identifying one (grid cell, time) profile in the intermediate tables."""


@dataclass(frozen=True)
class CompletenessTolerances:
    """How close a profile must get to the surface and the bottom to count as complete.

    A (grid cell, time) profile is complete when both of these hold:

    * its shallowest sample is at most ``surface`` metres deep;
    * its deepest sample reaches the target depth minus ``deep`` metres (cells deeper than the target
      depth) or the local seafloor minus ``shallow`` metres (cells shallower than the target depth).

    Attributes:
        surface (float): Maximum depth of the shallowest sample, in m. Defaults to 15.
        shallow (float): Allowed gap above the seafloor in shallow cells, in m. Defaults to 15.
        deep (float): Allowed gap above the target depth in deep cells, in m. Defaults to 25.
    """

    surface: float = 15.0
    shallow: float = 15.0
    deep: float = 25.0


def load_bathymetry(path, columns: Sequence[str] = ("lon", "lat", "z"), stride: int = 1,
                    sep: str = r"\s+", verbose: bool = True) -> pd.DataFrame:
    """Read a gridded bathymetry text file such as an IBCAO ``.dat`` file.

    The file must hold one point per line with x, y and z values separated by whitespace (or ``sep``).
    Lines starting with "#" are ignored, and rows that are not numeric (e.g. a header line) are dropped.

    Args:
        path (str or Path): Path to the file.
        columns (Sequence[str]): Names given to the columns, in file order. Defaults to ("lon", "lat", "z").
        stride (int): Keep every ``stride``-th point to reduce memory use for large grids. Defaults to 1.
        sep (str): Column separator (regular expression). Defaults to any whitespace.
        verbose (bool): Print how many rows were dropped and kept. Defaults to True.

    Returns:
        pd.DataFrame: Numeric bathymetry points with the given column names.

    Raises:
        ValueError: If ``stride`` < 1.
    """
    if stride < 1:
        raise ValueError("stride must be >= 1")
    raw = pd.read_csv(Path(path), sep=sep, header=None, names=list(columns),
                      usecols=range(len(columns)), comment="#")
    num = raw.apply(pd.to_numeric, errors="coerce")
    out = num.dropna().iloc[::stride].reset_index(drop=True)
    if verbose:
        print(f"Bathymetry: dropped {len(num) - len(num.dropna()):,} non-numeric rows; kept {len(out):,}")
    return out


def _cell_centres(v: np.ndarray, res_m: float) -> np.ndarray:
    """Centre coordinate of the ``res_m``-wide grid cell that contains each value."""
    return np.floor(v / res_m) * res_m + res_m / 2


def grid_bathymetry(bathy: pd.DataFrame, res_m: float, columns: Sequence[str] = ("lon", "lat", "z"),
                    bathy_crs: str = "EPSG:4326", grid_crs: str = "EPSG:3413",
                    depth_target_m: float = 800.0) -> pd.DataFrame:
    """Average bathymetry onto square grid cells and compute each cell's target depth.

    Points are projected into ``grid_crs`` and grouped into square cells ``res_m`` metres wide, and the
    mean depth of each cell is taken. Depths are converted to positive values, so both negative-down
    (e.g. IBCAO) and positive-down files work. Land points are not removed.

    Args:
        bathy (pd.DataFrame): Bathymetry points, e.g. from :func:`load_bathymetry`.
        res_m (float): Grid cell size in metres.
        columns (Sequence[str]): Names of the x, y and depth columns of ``bathy``. Defaults to
            ("lon", "lat", "z").
        bathy_crs (str): CRS of the bathymetry coordinates. Defaults to "EPSG:4326" (lon/lat).
        grid_crs (str): CRS of the grid. Defaults to "EPSG:3413" (NSIDC polar stereographic north).
        depth_target_m (float): Maximum depth of the thickness calculation in m. Defaults to 800.

    Returns:
        pd.DataFrame: One row per cell with columns ``x_bin`` and ``y_bin`` (cell centres in grid units),
        ``bathymetry_m`` (mean depth, positive) and ``target_depth`` (the smaller of ``bathymetry_m`` and
        ``depth_target_m``).

    Raises:
        KeyError: If a bathymetry column is missing.
    """
    xcol, ycol, zcol = columns
    require_columns(bathy, columns, "bathymetry")
    if normalise_crs(bathy_crs).upper() == normalise_crs(grid_crs).upper():
        x, y = bathy[xcol].to_numpy(float), bathy[ycol].to_numpy(float)
    else:
        x, y = get_transformer(bathy_crs, grid_crs).transform(bathy[xcol].to_numpy(float), bathy[ycol].to_numpy(float))
    g = pd.DataFrame({"x_bin": _cell_centres(np.asarray(x), res_m), "y_bin": _cell_centres(np.asarray(y), res_m),
                      "z": bathy[zcol].to_numpy(float)})
    out = g.groupby(["x_bin", "y_bin"])["z"].mean().abs().rename("bathymetry_m").reset_index()
    out["target_depth"] = out["bathymetry_m"].clip(upper=depth_target_m)
    return out


def layer_edges(depths: np.ndarray, max_depth: Optional[float] = None):
    """Compute the top and bottom of the layer represented by each depth level.

    Layer boundaries lie halfway between neighbouring levels. The top layer extends upwards by half the
    first spacing (but not above the surface), and the bottom layer extends downwards by half the last
    spacing. If ``max_depth`` is given, the bottom of the deepest layer is limited to it, but never
    placed above the deepest level.

    Args:
        depths (np.ndarray): Increasing depth levels in m; at least two.
        max_depth (float, optional): Depth limit for the bottom of the deepest layer, in m.

    Returns:
        tuple[np.ndarray, np.ndarray]: Top and bottom depth of each layer, in m.
    """
    d = np.asarray(depths, float)
    mids = (d[:-1] + d[1:]) / 2
    top = np.concatenate([[max(0.0, d[0] - (d[1] - d[0]) / 2)], mids])
    bot = np.concatenate([mids, [d[-1] + (d[-1] - d[-2]) / 2]])
    if max_depth is not None:
        bot[-1] = max(d[-1], min(bot[-1], max_depth))
    return top, bot


def interpolate_profile(z: np.ndarray, values: np.ndarray, standard_depths: np.ndarray):
    """Linearly interpolate one profile onto standard depths, without extrapolating.

    Values at repeated depths are averaged first. Only the standard depths between the shallowest and
    the deepest observation are returned.

    Args:
        z (np.ndarray): Observed depths in m, in any order.
        values (np.ndarray): Observed values, shape (n_levels, n_variables).
        standard_depths (np.ndarray): Increasing target depths in m.

    Returns:
        tuple[np.ndarray, np.ndarray]: The standard depths inside the observed range and the
        interpolated values, shape (n_depths, n_variables). With fewer than two distinct observed
        depths, the (averaged) observations are returned unchanged.
    """
    order = np.argsort(z)
    z, values = z[order], values[order]
    uz, inv = np.unique(z, return_inverse=True)
    if len(uz) < len(z):
        sums = np.zeros((len(uz), values.shape[1]))
        np.add.at(sums, inv, values)
        values = sums / np.bincount(inv)[:, None]
        z = uz
    if len(z) < 2:
        return z, values
    target = standard_depths[(standard_depths >= z[0]) & (standard_depths <= z[-1])]
    return target, np.column_stack([np.interp(target, z, values[:, j]) for j in range(values.shape[1])])


def calculate_thickness(df: pd.DataFrame, bathymetry: Union[str, Path, pd.DataFrame], *,
                        prob_cols: Optional[Sequence[str]] = None, cols: Columns = DEFAULT_COLUMNS,
                        time_col: Optional[str] = None, res_m: float = 150_000, depth_target_m: float = 800.0,
                        standard_depths: Optional[np.ndarray] = None,
                        tolerances: CompletenessTolerances = CompletenessTolerances(),
                        bathy_columns: Sequence[str] = ("lon", "lat", "z"), bathy_crs: str = "EPSG:4326",
                        data_crs: str = "EPSG:4326", grid_crs: str = "EPSG:3413", stride: int = 1,
                        verbose: bool = True) -> pd.DataFrame:
    """Compute the probability-weighted thickness of every cluster in every grid cell and time step.

    1. The bathymetry is averaged onto square cells of ``res_m`` metres in ``grid_crs``
       (:func:`grid_bathymetry`), and the data points are assigned to the same cells.
    2. All points in one cell and one time step form one profile. Profiles that do not reach both the
       surface and the bottom (see :class:`CompletenessTolerances`) are discarded, as are profiles in
       cells without bathymetry.
    3. Each remaining profile's cluster probabilities are interpolated onto ``standard_depths``
       (:func:`interpolate_profile`) and cut off at the cell's target depth (the smaller of
       ``depth_target_m`` and the seafloor depth).
    4. Each standard depth represents a layer (:func:`layer_edges`), and each cluster's thickness is
       the sum over layers of probability × layer thickness.

    Because the probabilities sum to 1 at every depth, the thicknesses of all clusters in a profile add
    up to roughly the cell's target depth.

    Args:
        df (pd.DataFrame): Data with longitude, latitude, depth, time and cluster-probability columns,
            e.g. from :meth:`raia.GMMEnsemble.add_to_dataframe`.
        bathymetry (str, Path or pd.DataFrame): Path to a bathymetry text file (read with
            :func:`load_bathymetry`) or a DataFrame of bathymetry points.
        prob_cols (Sequence[str], optional): Probability columns to integrate. Defaults to all columns
            starting with "prob_cluster_", in cluster order.
        cols (Columns): Column names of ``df``. Defaults to :data:`raia.DEFAULT_COLUMNS`.
        time_col (str, optional): Column defining time steps. Defaults to ``cols.year``.
        res_m (float): Grid cell size in metres. Defaults to 150,000 (150 km).
        depth_target_m (float): Maximum integration depth in m. Defaults to 800.
        standard_depths (np.ndarray, optional): Interpolation depths in m. Defaults to
            :data:`STANDARD_DEPTHS_800`.
        tolerances (CompletenessTolerances): Profile completeness criteria. Defaults to 15 m at the
            surface, 15 m above the seafloor and 25 m above the target depth.
        bathy_columns (Sequence[str]): Names of the bathymetry x, y and depth columns.
            Defaults to ("lon", "lat", "z").
        bathy_crs (str): CRS of the bathymetry coordinates. Defaults to "EPSG:4326".
        data_crs (str): CRS of the data coordinates. Defaults to "EPSG:4326".
        grid_crs (str): CRS of the grid. Defaults to "EPSG:3413".
        stride (int): Keep every ``stride``-th bathymetry point when reading from a file. Defaults to 1.
        verbose (bool): Print how many profiles are kept. Defaults to True.

    Returns:
        pd.DataFrame: One row per complete (cell, time) profile with columns ``x_bin`` and ``y_bin``
        (cell centres in grid units), the time column, ``bathymetry_m``, ``target_depth``, and
        ``thickness_<prob_col>`` (in m) for each probability column. The input DataFrame is not modified.

    Raises:
        KeyError: If no probability columns are found or a required column is missing.
    """
    time_col = time_col or cols.year
    if prob_cols is None:
        prob_cols = sorted((c for c in df.columns if c.startswith(PROB_PREFIX)),
                           key=lambda c: (len(c), c))
        if not prob_cols:
            raise KeyError(f"No '{PROB_PREFIX}*' columns found; pass prob_cols explicitly.")
    prob_cols = list(prob_cols)
    require_columns(df, [cols.lon, cols.lat, cols.depth, time_col] + prob_cols)
    std = np.sort(np.asarray(STANDARD_DEPTHS_800 if standard_depths is None else standard_depths, float))

    bathy = bathymetry if isinstance(bathymetry, pd.DataFrame) else load_bathymetry(
        bathymetry, bathy_columns, stride, verbose=verbose)
    cells = grid_bathymetry(bathy, res_m, bathy_columns, bathy_crs, grid_crs, depth_target_m)

    x, y = get_transformer(data_crs, grid_crs).transform(df[cols.lon].to_numpy(float), df[cols.lat].to_numpy(float))
    d = pd.DataFrame({"x_bin": _cell_centres(np.asarray(x), res_m), "y_bin": _cell_centres(np.asarray(y), res_m),
                      "time_bin": df[time_col].to_numpy(), "z": df[cols.depth].to_numpy(float)})
    d[prob_cols] = df[prob_cols].to_numpy(float)
    d = d.merge(cells, on=["x_bin", "y_bin"], how="left")

    # Completeness check per (cell, time)
    chk = d.groupby(GRID_KEYS).agg(zmin=("z", "min"), zmax=("z", "max"), bathy=("bathymetry_m", "first")).reset_index()
    deep = chk["bathy"] >= depth_target_m
    shallow = chk["bathy"] < depth_target_m  # NaN bathymetry -> neither -> incomplete
    bottom_ok = (deep & (chk["zmax"] >= depth_target_m - tolerances.deep)) | \
                (shallow & (chk["zmax"] >= chk["bathy"] - tolerances.shallow))
    chk["complete"] = bottom_ok & (chk["zmin"] <= tolerances.surface)
    if verbose:
        n, k = len(chk), int(chk["complete"].sum())
        print(f"Keeping {k:,} / {n:,} (cell, time) profiles ({k / max(n, 1):.1%})")
    d = d.merge(chk.loc[chk["complete"], GRID_KEYS], on=GRID_KEYS, how="inner")

    rows = []
    for keys, g in d.groupby(GRID_KEYS, sort=True):
        target_depth = g["target_depth"].iloc[0]
        zs, vals = interpolate_profile(g["z"].to_numpy(float), g[prob_cols].to_numpy(float), std)
        keep = zs <= target_depth
        zs, vals = zs[keep], vals[keep]
        rec = dict(zip(GRID_KEYS, keys), bathymetry_m=g["bathymetry_m"].iloc[0], target_depth=target_depth)
        if len(zs) < 2:
            rec.update({f"thickness_{c}": np.nan for c in prob_cols})
        else:
            top, bot = layer_edges(zs, max_depth=target_depth)
            dz = bot - top
            rec.update({f"thickness_{c}": float(np.nansum(vals[:, j] * dz)) for j, c in enumerate(prob_cols)})
        rows.append(rec)
    out = pd.DataFrame(rows)
    if out.empty:
        out = pd.DataFrame(columns=GRID_KEYS + ["bathymetry_m", "target_depth"] + [f"thickness_{c}" for c in prob_cols])
    return out.rename(columns={"time_bin": time_col})
