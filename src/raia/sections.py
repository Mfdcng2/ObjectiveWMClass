"""Trans-polar cross sections: point selection, along-track distance and gridding.

Kept separate from plotting so the numbers can be used (and tested) without matplotlib.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from .config import DEFAULT_COLUMNS, Columns, require_columns
from .geo import geodesic_distance_km, lon_within, wrap_lon


def antipodal_lon(lon: float) -> float:
    return float(wrap_lon(lon + 180.0))


@dataclass
class Section:
    data: pd.DataFrame      # selected rows plus 'dist_km' (along-track) and 'leg' ('start'/'end')
    start_lat: float
    start_lon: float
    end_lon: float
    pole_km: float          # along-track position of the North Pole

    @property
    def start_label(self) -> str:
        ns = "N" if self.start_lat >= 0 else "S"
        ew = "E" if self.start_lon >= 0 else "W"
        return f"{abs(self.start_lat):g}°{ns}, {abs(self.start_lon):g}°{ew}"


def extract_section(df: pd.DataFrame, start_lat: float = 70.0, start_lon: float = -140.0,
                    end_lon: Optional[float] = None, tol: float = 0.5,
                    cols: Columns = DEFAULT_COLUMNS) -> Section:
    """Select points within ``tol`` degrees of the start meridian and of ``end_lon`` and give
    each a signed along-track distance (km) from (start_lat, start_lon) through the pole.

    ``end_lon`` defaults to the meridian opposite ``start_lon``. Distances on the start leg are
    pole_km - d(pole, point) (negative south of the start point); on the end leg they are
    pole_km + d(pole, point). The original measured straight distance from the start point,
    which folded points south of the start back onto positive distances.
    Longitude matching is dateline-safe.
    """
    require_columns(df, [cols.lat, cols.lon, cols.depth])
    end_lon = antipodal_lon(start_lon) if end_lon is None else float(wrap_lon(end_lon))
    sep = abs((end_lon - start_lon + 180.0) % 360.0 - 180.0)
    if sep <= 2 * tol:
        raise ValueError("start_lon and end_lon are within 2*tol of each other; the two legs would overlap.")

    lon = df[cols.lon].to_numpy(float)
    on_start = lon_within(lon, start_lon, tol)
    on_end = lon_within(lon, end_lon, tol) & ~on_start
    sel = df[on_start | on_end].copy()
    leg = np.where(on_start[on_start | on_end], "start", "end")

    pole_km = float(geodesic_distance_km(90.0, 0.0, [start_lat], [start_lon])[0])
    from_pole = geodesic_distance_km(90.0, 0.0, sel[cols.lat].to_numpy(float), sel[cols.lon].to_numpy(float))
    sel["dist_km"] = np.where(leg == "start", pole_km - from_pole, pole_km + from_pole)
    sel["leg"] = leg
    return Section(sel.reset_index(drop=True), float(start_lat), float(start_lon), end_lon, pole_km)


def nan_gaussian_filter(z: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing that ignores NaNs (normalised convolution) and keeps NaN cells NaN.
    Plain ``gaussian_filter`` spreads every NaN over its neighbourhood."""
    from scipy.ndimage import gaussian_filter
    if sigma <= 0:
        return z
    mask = np.isfinite(z)
    num = gaussian_filter(np.where(mask, z, 0.0), sigma)
    den = gaussian_filter(mask.astype(float), sigma)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[~mask] = np.nan
    return out


@dataclass
class GriddedSection:
    x: np.ndarray                      # along-track grid (km)
    z: np.ndarray                      # depth grid (m)
    fields: Dict[str, np.ndarray]      # column -> (len(z), len(x)) array


def grid_section(section: Section, value_cols: Sequence[str], depth_bin_size: float = 10.0,
                 dist_bin_size: float = 2.2, max_depth: float = 850.0, scale: float = 1.0,
                 smooth_sigma: float = 1.0, method: str = "linear",
                 cols: Columns = DEFAULT_COLUMNS) -> GriddedSection:
    """Average ``value_cols`` in (distance, depth) bins, interpolate onto a regular grid with
    ``scipy.interpolate.griddata`` and smooth (NaN-aware). ``scale`` multiplies the values
    (100 turns fractions into %)."""
    from scipy.interpolate import griddata
    d = section.data
    require_columns(d, list(value_cols))
    if d.empty:
        raise ValueError("Section contains no points; widen `tol` or check the longitudes.")
    b = pd.DataFrame({
        "dist_bin": np.floor(d["dist_km"] / dist_bin_size) * dist_bin_size,
        "depth_bin": np.floor(d[cols.depth] / depth_bin_size) * depth_bin_size,
    })
    b[list(value_cols)] = d[list(value_cols)].to_numpy(float)
    binned = b.groupby(["dist_bin", "depth_bin"])[list(value_cols)].mean().reset_index()

    xi = np.arange(binned["dist_bin"].min(), binned["dist_bin"].max() + dist_bin_size, dist_bin_size)
    zi = np.arange(0.0, max_depth + depth_bin_size, depth_bin_size)
    XI, ZI = np.meshgrid(xi, zi)
    pts = binned[["dist_bin", "depth_bin"]].to_numpy()
    fields = {}
    for c in value_cols:
        good = np.isfinite(binned[c].to_numpy())
        if good.sum() < 3:
            fields[c] = np.full(XI.shape, np.nan)
            continue
        try:
            g = griddata(pts[good], binned[c].to_numpy()[good] * scale, (XI, ZI), method=method)
        except Exception:  # degenerate geometry (e.g. all points collinear) -> nearest
            g = griddata(pts[good], binned[c].to_numpy()[good] * scale, (XI, ZI), method="nearest")
        fields[c] = nan_gaussian_filter(g, smooth_sigma)
    return GriddedSection(xi, zi, fields)
