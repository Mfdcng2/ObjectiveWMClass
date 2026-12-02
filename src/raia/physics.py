"""Potential vorticity (PV) calculations on profile data.

Both functions return a new DataFrame and never modify the input.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .config import DEFAULT_COLUMNS, Columns, require_columns, resolve_profile_keys

OMEGA = 7.292115e-5  # Earth's rotation rate [rad s^-1]


def _gsw():
    try:
        import gsw
    except ImportError as e:  # pragma: no cover
        raise ImportError("PV functions need the 'gsw' package: pip install gsw") from e
    return gsw


def calc_pv_basic(df: pd.DataFrame, cols: Columns = DEFAULT_COLUMNS, out_col: str = "Pv",
                  g: float = 9.81, min_levels: int = 3, dropna: bool = True) -> pd.DataFrame:
    """PV = -f N^2 / g for every profile.

    N^2 is evaluated between adjacent levels and stored on the upper level of each pair, as in
    the original; the deepest level of each profile therefore gets NaN. Profiles are identified
    by (Source, Profile_Number) when a Source column exists, so profile numbers that repeat
    across sources are no longer merged.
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
    """Linearly rescale ``arr`` to [range_min, range_max]; all-NaN if ``arr`` is constant."""
    a = np.asarray(arr, dtype=float)
    span = np.nanmax(a) - np.nanmin(a)
    if span == 0 or not np.isfinite(span):
        return np.full_like(a, np.nan)
    return (a - np.nanmin(a)) * (range_max - range_min) / span + range_min


def _backward_gradient(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Backward differences with one-sided ends, matching the original ``compute_gradient``."""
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
    """Exponential-fit PV from sigma0 profiles.

    For each profile: sort by depth; if it starts shallower than ``surface_max_depth`` remove
    the mixed layer (depths where sigma0 is within ``mld_density_threshold`` of the surface
    value); rescale sigma0 to ``norm_range``; h_d = z / ln(rho/rho_min); PV = f / h_d; then
    dPV/dz. Infinite values become NaN.

    ``gradient``: 'backward' reproduces the original differences, 'central' uses np.gradient.
    ``keep_dropped_rows``: if False (original behaviour) mixed-layer rows and skipped profiles
    are removed; if True they are kept with NaN PV.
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
