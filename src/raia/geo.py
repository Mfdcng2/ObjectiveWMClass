"""Geometry helpers: projections, longitude handling, geodesic distances, bin edges."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from pyproj import Geod, Transformer

# North polar stereographic, true scale at the pole.
NORTH_POLAR_STEREO = "+proj=stere +lat_0=90 +lat_ts=90 +lon_0=0 +datum=WGS84 +units=m +no_defs"


def normalise_crs(crs):
    """Accept the legacy 'espg:' misspelling that appeared in the original defaults."""
    if isinstance(crs, str) and crs.lower().startswith("espg:"):
        return "EPSG:" + crs.split(":", 1)[1]
    return crs


@lru_cache(maxsize=32)
def _transformer(crs_from: str, crs_to: str) -> Transformer:
    return Transformer.from_crs(normalise_crs(crs_from), normalise_crs(crs_to), always_xy=True)


def get_transformer(crs_from: str, crs_to: str) -> Transformer:
    return _transformer(str(crs_from), str(crs_to))


def project_lonlat(lon, lat, crs: str = NORTH_POLAR_STEREO, source_crs: str = "EPSG:4326"):
    """Project lon/lat (degrees) into ``crs``; raises on non-finite input."""
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    if not (np.isfinite(lon).all() and np.isfinite(lat).all()):
        raise ValueError("Non-finite longitude/latitude found; drop or fill NaNs before binning.")
    x, y = get_transformer(source_crs, crs).transform(lon, lat)
    return np.asarray(x), np.asarray(y)


def wrap_lon(lon, convention: int = 180):
    """Wrap longitudes to [-180, 180) (convention=180) or [0, 360) (convention=360)."""
    lon = np.asarray(lon, dtype=float)
    if convention == 180:
        return (lon + 180.0) % 360.0 - 180.0
    if convention == 360:
        return lon % 360.0
    raise ValueError("convention must be 180 or 360")


def lon_within(lon, centre: float, tol: float):
    """Boolean mask: |lon - centre| <= tol using angular difference (safe across the dateline)."""
    d = (np.asarray(lon, dtype=float) - centre + 180.0) % 360.0 - 180.0
    return np.abs(d) <= tol


def geodesic_distance_km(lat_ref: float, lon_ref: float, lats, lons, ellps: str = "WGS84"):
    """Ellipsoidal geodesic distance (km) from one reference point to arrays of points."""
    lats = np.asarray(lats, dtype=float)
    lons = np.asarray(lons, dtype=float)
    geod = Geod(ellps=ellps)
    _, _, dist_m = geod.inv(np.full(lats.shape, lon_ref), np.full(lats.shape, lat_ref), lons, lats)
    return np.asarray(dist_m) / 1000.0


def lon_edges(lon_min: float, lon_max: float, lon_step: float) -> np.ndarray:
    edges = np.arange(lon_min, lon_max, lon_step, dtype=float)
    if edges.size and lon_max - edges[-1] < 1e-9:
        edges = edges[:-1]
    return np.append(edges, float(lon_max))


def lat_edges(lat_min: float, lat_max: float, lat_step: float, equal_area: bool = True) -> np.ndarray:
    """Latitude bin edges. With ``equal_area`` the edges are uniform in sin(lat)."""
    if not equal_area:
        return lon_edges(lat_min, lat_max, lat_step)
    s_min, s_max = np.sin(np.radians([lat_min, lat_max]))
    s_step = np.sin(np.radians(lat_step))
    e = np.arange(s_min, s_max, s_step)
    if e.size and s_max - e[-1] < 1e-9:
        e = e[:-1]
    e = np.append(e, s_max)
    return np.degrees(np.arcsin(np.clip(e, -1.0, 1.0)))
