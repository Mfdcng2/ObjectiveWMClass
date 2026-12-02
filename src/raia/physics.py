"""Potential vorticity (PV) of ocean profiles.

Two methods are provided:

* :func:`calc_pv_basic` computes PV from the buoyancy frequency, PV = -f N² / g.
* :func:`calc_pv` computes PV from an exponential fit to each potential-density profile, PV = f / h_d,
  together with its vertical gradient.

Both work profile by profile, return a new DataFrame and never modify the input. They need the
``gsw`` (TEOS-10) package.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .config import DEFAULT_COLUMNS, Columns, require_columns, resolve_profile_keys

OMEGA = 7.292115e-5  # Earth's rotation rate [rad s^-1]


def _gsw():
    """Import and return the gsw module, with an install hint if it is missing."""
    try:
        import gsw
    except ImportError as e:  # pragma: no cover
        raise ImportError("PV functions need the 'gsw' package: pip install gsw") from e
    return gsw


def calc_pv_basic(df: pd.DataFrame, cols: Columns = DEFAULT_COLUMNS, out_col: str = "Pv",
                  g: float = 9.81, min_levels: int = 3, dropna: bool = True) -> pd.DataFrame:
    """Compute potential vorticity from the buoyancy frequency, PV = -f N² / g.

    For each profile, rows with missing temperature, salinity, depth or latitude are dropped, the rest
    are sorted by depth and duplicate depths are removed. Depth is converted to pressure, the squared
    buoyancy frequency N² is computed between each pair of adjacent levels with ``gsw.Nsquared``, and the
    Coriolis parameter f = 2Ω sin(latitude) is taken at the profile's first latitude.

    Each N² value lies between two levels and is stored on the upper level of the pair, so the deepest
    level of every profile has no PV value.

    Profiles are identified by source and profile number when the data have a source column, otherwise
    by profile number alone.

    Args:
        df (pd.DataFrame): Profile data with temperature, salinity, depth, latitude and profile columns.
        cols (Columns): Column names of ``df``. Defaults to :data:`raia.DEFAULT_COLUMNS`.
        out_col (str): Name of the output PV column. Defaults to "Pv".
        g (float): Gravitational acceleration in m s⁻². Defaults to 9.81.
        min_levels (int): Profiles with fewer valid levels are skipped (PV left as NaN). Defaults to 3.
        dropna (bool): If True, drop rows without a PV value (deepest levels, skipped profiles and rows
            with missing inputs). Defaults to True.

    Returns:
        pd.DataFrame: A copy of ``df`` with the PV column added, in s⁻¹ m⁻¹.

    Raises:
        KeyError: If a required column is missing.
        ImportError: If ``gsw`` is not installed.
    """
    gsw = _gsw()
    need = [cols.temperature, cols.salinity, cols.depth, cols.lat]
    require_columns(df, need)
    keys = resolve_profile_keys(df, cols)

    pv = pd.Series(np.nan, index=df.index, dtype=float)
    for _, prof in df.groupby(keys, sort=False):
        prof = prof.dropna(subset=need).sort_values(cols.depth).drop_duplicates(subset=cols.depth)
        if len(prof) < min_levels:
            continue
        lat = float(prof[cols.lat].iloc[0])
        p = gsw.p_from_z(-prof[cols.depth].to_numpy(float), lat)
        n2, _ = gsw.Nsquared(prof[cols.salinity].to_numpy(float), prof[cols.temperature].to_numpy(float), p, lat)
        f = 2 * OMEGA * np.sin(np.deg2rad(lat))
        pv.loc[prof.index[:-1]] = -f * np.asarray(n2) / g

    out = df.assign(**{out_col: pv})
    return out.dropna(subset=[out_col]) if dropna else out


def minmax_scale(arr, range_min: float, range_max: float) -> np.ndarray:
    """Linearly rescale values so that they span a given range.

    The smallest value maps to ``range_min`` and the largest to ``range_max``. NaNs are ignored when
    finding the extremes and stay NaN.

    Args:
        arr (array-like): Values to rescale.
        range_min (float): Value assigned to the minimum of ``arr``.
        range_max (float): Value assigned to the maximum of ``arr``.

    Returns:
        np.ndarray: Rescaled values as floats. All NaN if ``arr`` is constant, since a constant
        series cannot be rescaled.
    """
    a = np.asarray(arr, dtype=float)
    span = np.nanmax(a) - np.nanmin(a)
    if span == 0 or not np.isfinite(span):
        return np.full_like(a, np.nan)
    return (a - np.nanmin(a)) * (range_max - range_min) / span + range_min


def _backward_gradient(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Compute dy/dx with backward differences.

    Point i gets (y[i] - y[i-1]) / (x[i] - x[i-1]). The first point has no point above it and gets the
    forward difference between the first two points, which is the same as the backward difference at
    point 1. Division by zero (repeated x) gives inf or NaN.

    Args:
        y (np.ndarray): Values, ordered by ``x``.
        x (np.ndarray): Coordinates (e.g. depth), same length as ``y``.

    Returns:
        np.ndarray: Gradient at every point; all NaN if there are fewer than two points.
    """
    if len(y) < 2:
        return np.full(len(y), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        grad = np.empty(len(y))
        grad[1:] = np.diff(y) / np.diff(x)
        grad[0] = grad[1]  # forward difference at the top equals the first backward one
    return grad


def calc_pv(df: pd.DataFrame, cols: Columns = DEFAULT_COLUMNS, *, mld_density_threshold: float = 0.1,
            surface_max_depth: float = 10.0, norm_range=(10.0, 100.0), gradient: str = "backward",
            pv_col: str = "PV", grad_col: str = "dPVdz", min_levels: int = 2,
            keep_dropped_rows: bool = False) -> pd.DataFrame:
    """Compute potential vorticity from an exponential fit to potential-density profiles.

    Potential density anomaly σ₀ is computed from Absolute Salinity and Conservative Temperature with
    ``gsw.sigma0``. Then, for each profile:

    1. Rows with missing σ₀, depth or latitude are dropped and the profile is sorted by depth.
    2. **Mixed layer removal.** If the profile starts shallower than ``surface_max_depth``, the mixed
       layer depth is the deepest level whose σ₀ is within ``mld_density_threshold`` of the surface
       value, and all levels above it are removed.
    3. Profiles with fewer than ``min_levels`` levels or with constant σ₀ are skipped.
    4. σ₀ is linearly rescaled to ``norm_range`` (ρ), and the density length scale is
       h_d = z / ln(ρ / ρ_min), where z is depth.
    5. PV = f / h_d, where f is the Coriolis parameter at each level's latitude (``gsw.f``).
    6. The vertical gradient dPV/dz is computed with backward or central differences.

    Infinite PV or gradient values (e.g. at the level where ρ = ρ_min, where h_d is infinite or
    undefined) are replaced by NaN.

    Profiles are identified by source and profile number when the data have a source column, otherwise
    by profile number alone.

    Args:
        df (pd.DataFrame): Profile data with temperature, salinity, depth, latitude and profile columns.
        cols (Columns): Column names of ``df``. Defaults to :data:`raia.DEFAULT_COLUMNS`.
        mld_density_threshold (float): Density difference from the surface (kg m⁻³) that defines the
            mixed layer depth. Defaults to 0.1.
        surface_max_depth (float): Mixed layer removal is applied only to profiles whose shallowest level
            is above this depth in metres. Defaults to 10.
        norm_range (tuple[float, float]): Range that σ₀ is rescaled to before the fit. Defaults to (10, 100).
        gradient (str): "backward" for backward differences (the first level uses the forward difference),
            or "central" for ``numpy.gradient``. Defaults to "backward".
        pv_col (str): Name of the output PV column. Defaults to "PV".
        grad_col (str): Name of the output gradient column. Defaults to "dPVdz".
        min_levels (int): Minimum number of levels left after mixed layer removal. Defaults to 2.
        keep_dropped_rows (bool): If False, rows removed as mixed layer and rows of skipped profiles are
            left out of the result. If True, all rows are kept and those rows get NaN. Defaults to False.

    Returns:
        pd.DataFrame: A copy of ``df`` (or of its retained rows) with the PV column (s⁻¹ m⁻¹) and the
        gradient column (s⁻¹ m⁻²) added.

    Raises:
        ValueError: If ``gradient`` is not "backward" or "central".
        KeyError: If a required column is missing.
        ImportError: If ``gsw`` is not installed.
    """
    gsw = _gsw()
    if gradient not in ("backward", "central"):
        raise ValueError("gradient must be 'backward' or 'central'")
    require_columns(df, [cols.temperature, cols.salinity, cols.depth, cols.lat])
    keys = resolve_profile_keys(df, cols)

    sigma0 = pd.Series(np.asarray(gsw.sigma0(df[cols.salinity], df[cols.temperature]), float), index=df.index)
    pv = pd.Series(np.nan, index=df.index)
    dpv = pd.Series(np.nan, index=df.index)
    kept = pd.Series(False, index=df.index)

    for _, prof in df.groupby(keys, sort=False):
        prof = prof.assign(_s0=sigma0.loc[prof.index]).dropna(subset=["_s0", cols.depth, cols.lat])
        prof = prof.sort_values(cols.depth)
        if prof.empty:
            continue
        z = prof[cols.depth].to_numpy(float)
        s0 = prof["_s0"].to_numpy(float)
        if z[0] < surface_max_depth:
            mld = z[s0 <= s0[0] + mld_density_threshold].max()
            keep = z >= mld
            prof, z, s0 = prof[keep], z[keep], s0[keep]
        if len(prof) < min_levels or np.all(s0 == s0[0]):
            continue
        rho = minmax_scale(s0, *norm_range)
        with np.errstate(divide="ignore", invalid="ignore"):
            h_d = z / np.log(rho / np.nanmin(rho))
            pv_vals = np.asarray(gsw.f(prof[cols.lat].to_numpy(float))) / h_d
        pv_vals[~np.isfinite(pv_vals)] = np.nan
        if gradient == "backward":
            g = _backward_gradient(pv_vals, z)
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                g = np.gradient(pv_vals, z) if len(z) > 1 else np.full(len(z), np.nan)
        g[~np.isfinite(g)] = np.nan
        pv.loc[prof.index] = pv_vals
        dpv.loc[prof.index] = g
        kept.loc[prof.index] = True

    out = df.assign(**{pv_col: pv, grad_col: dpv})
    return out if keep_dropped_rows else out[kept.to_numpy()]
