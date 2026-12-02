"""Probability-weighted water-mass thickness on a projected grid."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd

from .config import DEFAULT_COLUMNS, PROB_PREFIX, Columns, require_columns
from .geo import get_transformer, normalise_crs

# Standard depths (m) used in the original code for interpolation down to 800 m.
STANDARD_DEPTHS_800 = np.array([5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95,
                                100, 125, 150, 175, 200, 225, 250, 275, 300, 325, 350, 375, 400, 425, 450,
                                475, 500, 550, 600, 650, 700, 750, 800], dtype=float)

GRID_KEYS = ["x_bin", "y_bin", "time_bin"]


@dataclass(frozen=True)
class CompletenessTolerances:
    """A (cell, time) profile counts as complete when its shallowest sample is <= ``surface`` m
    and its deepest sample reaches the target depth minus ``deep`` m (deep cells) or the local
    seafloor minus ``shallow`` m (cells shallower than the target)."""
    surface: float = 15.0
    shallow: float = 15.0
    deep: float = 25.0


def load_bathymetry(path, columns: Sequence[str] = ("lon", "lat", "z"), stride: int = 1,
                    sep: str = r"\s+", verbose: bool = True) -> pd.DataFrame:
    """Read a whitespace-separated x/y/z bathymetry file (e.g. IBCAO .dat), dropping non-numeric rows."""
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
    return np.floor(v / res_m) * res_m + res_m / 2


def grid_bathymetry(bathy: pd.DataFrame, res_m: float, columns: Sequence[str] = ("lon", "lat", "z"),
                    bathy_crs: str = "EPSG:4326", grid_crs: str = "EPSG:3413",
                    depth_target_m: float = 800.0) -> pd.DataFrame:
    """Mean |z| per grid cell with the target depth min(bathymetry, depth_target_m).

    Depths are taken as absolute values, so files with negative (IBCAO) or positive depths
    both work. Land points (z > 0 in a negative-down file) are not removed automatically.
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
    """Top/bottom edges of the layer around each depth (midpoint rule, top clipped at 0)."""
    d = np.asarray(depths, float)
    mids = (d[:-1] + d[1:]) / 2
    top = np.concatenate([[max(0.0, d[0] - (d[1] - d[0]) / 2)], mids])
    bot = np.concatenate([mids, [d[-1] + (d[-1] - d[-2]) / 2]])
    if max_depth is not None:
        bot[-1] = max(d[-1], min(bot[-1], max_depth))
    return top, bot


def interpolate_profile(z: np.ndarray, values: np.ndarray, standard_depths: np.ndarray):
    """Linear interpolation onto the standard depths inside the observed range (no extrapolation).
    ``values`` has shape (n_levels, n_vars). Duplicate depths are averaged first."""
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
    """Probability-weighted thickness (m) of every cluster in every (cell, time) profile.

    Steps: grid the bathymetry and the data in ``grid_crs`` at ``res_m``; keep (cell, time)
    profiles that reach the surface and the bottom (see :class:`CompletenessTolerances`);
    interpolate the probabilities onto ``standard_depths`` without extrapolating; truncate at
    each cell's target depth; integrate probability x layer thickness.

    ``bathymetry`` may be a path (read with :func:`load_bathymetry`) or a DataFrame.
    ``prob_cols`` defaults to every column starting with ``prob_cluster_``.
    The input DataFrame is not modified (the original renamed its columns in place).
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
