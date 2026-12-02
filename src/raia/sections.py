"""Trans-polar cross sections: point selection, along-track distance and gridding.

A section runs from a start point up its meridian to the North Pole and down the opposite (or another)
meridian. These functions do the numerical work behind the section plots in :mod:`raia.plotting` and
can be used without matplotlib.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from .config import DEFAULT_COLUMNS, Columns, require_columns
from .geo import geodesic_distance_km, lon_within, wrap_lon


def antipodal_lon(lon: float) -> float:
    """Return the longitude of the meridian opposite ``lon``.

    Args:
        lon (float): Longitude in degrees.

    Returns:
        float: ``lon + 180`` wrapped into [-180, 180).
    """
    return float(wrap_lon(lon + 180.0))


@dataclass
class Section:
    """Points along a trans-polar section, as returned by :func:`extract_section`.

    Attributes:
        data (pd.DataFrame): The selected rows plus two columns: ``dist_km`` (along-track distance from
            the start point in km) and ``leg`` ("start" for the start meridian, "end" for the other one).
        start_lat (float): Latitude of the start point in degrees north.
        start_lon (float): Longitude of the start meridian in degrees east.
        end_lon (float): Longitude of the end meridian in degrees east.
        pole_km (float): Along-track distance of the North Pole from the start point, in km.
    """

    data: pd.DataFrame
    start_lat: float
    start_lon: float
    end_lon: float
    pole_km: float

    @property
    def start_label(self) -> str:
        """str: The start point formatted for axis labels, e.g. "70°N, 140°W"."""
        ns = "N" if self.start_lat >= 0 else "S"
        ew = "E" if self.start_lon >= 0 else "W"
        return f"{abs(self.start_lat):g}°{ns}, {abs(self.start_lon):g}°{ew}"


def extract_section(df: pd.DataFrame, start_lat: float = 70.0, start_lon: float = -140.0,
                    end_lon: Optional[float] = None, tol: float = 0.5,
                    cols: Columns = DEFAULT_COLUMNS) -> Section:
    """Select the points along a section through the North Pole and compute their along-track distance.

    Points within ``tol`` degrees of longitude of the start meridian form the "start" leg, and points
    within ``tol`` of ``end_lon`` form the "end" leg. Longitudes are compared by angular difference, so
    sections across the dateline work.

    Distance is measured along the track start point → North Pole → end meridian:

    * start leg: ``pole_km - d``, where d is the geodesic distance of the point from the pole. Points
      south of the start point get negative distances;
    * end leg: ``pole_km + d``.

    Args:
        df (pd.DataFrame): Data with latitude, longitude and depth columns.
        start_lat (float): Latitude of the start point in degrees north. Defaults to 70.
        start_lon (float): Longitude of the start meridian in degrees east. Defaults to -140.
        end_lon (float, optional): Longitude of the end meridian. Defaults to the meridian opposite
            ``start_lon``.
        tol (float): Half-width of each leg in degrees of longitude. Defaults to 0.5.
        cols (Columns): Column names of ``df``. Defaults to :data:`raia.DEFAULT_COLUMNS`.

    Returns:
        Section: The selected points with ``dist_km`` and ``leg`` columns, and the section geometry.

    Raises:
        KeyError: If a required column is missing.
        ValueError: If the two meridians are within ``2 * tol`` of each other, so the legs would overlap.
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
    """Smooth a 2-D field with a Gaussian filter, ignoring NaN cells.

    Uses normalised convolution: the field with NaNs set to zero and the mask of valid cells are
    smoothed separately and then divided, so every smoothed value is a weighted mean of valid
    neighbours only. Cells that were NaN stay NaN.

    Args:
        z (np.ndarray): Field to smooth.
        sigma (float): Standard deviation of the Gaussian kernel in grid cells. 0 or less returns ``z``
            unchanged.

    Returns:
        np.ndarray: Smoothed field with the same shape as ``z``.
    """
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
    """Section values on a regular distance-depth grid, as returned by :func:`grid_section`.

    Attributes:
        x (np.ndarray): Along-track grid positions in km.
        z (np.ndarray): Depth grid positions in m.
        fields (Dict[str, np.ndarray]): For each value column, an array of shape (len(z), len(x)).
    """

    x: np.ndarray
    z: np.ndarray
    fields: Dict[str, np.ndarray]


def grid_section(section: Section, value_cols: Sequence[str], depth_bin_size: float = 10.0,
                 dist_bin_size: float = 2.2, max_depth: float = 850.0, scale: float = 1.0,
                 smooth_sigma: float = 1.0, method: str = "linear",
                 cols: Columns = DEFAULT_COLUMNS) -> GriddedSection:
    """Turn scattered section points into smooth fields on a regular distance-depth grid.

    1. Points are grouped into bins of ``dist_bin_size`` km × ``depth_bin_size`` m and each value
       column is averaged within each bin.
    2. The bin means (multiplied by ``scale``) are interpolated onto a regular grid from the first to
       the last distance bin and from 0 m to ``max_depth`` with ``scipy.interpolate.griddata``. If the
       chosen method fails (e.g. all points lie on one line), nearest-neighbour interpolation is used.
    3. Each field is smoothed with :func:`nan_gaussian_filter`.

    Grid cells outside the area covered by data are NaN.

    Args:
        section (Section): Output of :func:`extract_section`.
        value_cols (Sequence[str]): Columns to grid, e.g. cluster-probability columns.
        depth_bin_size (float): Bin and grid spacing in depth, in m. Defaults to 10.
        dist_bin_size (float): Bin and grid spacing along the track, in km. Defaults to 2.2.
        max_depth (float): Deepest grid level in m. Defaults to 850.
        scale (float): Factor applied to the values, e.g. 100 to turn fractions into percentages.
            Defaults to 1.
        smooth_sigma (float): Smoothing width in grid cells; 0 disables smoothing. Defaults to 1.
        method (str): ``griddata`` interpolation method: "linear", "nearest" or "cubic". Defaults to "linear".
        cols (Columns): Column names of the section data. Defaults to :data:`raia.DEFAULT_COLUMNS`.

    Returns:
        GriddedSection: The grid coordinates and one field per value column. Columns with fewer than
        three valid bins give an all-NaN field.

    Raises:
        KeyError: If a value column is missing.
        ValueError: If the section contains no points.
    """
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
