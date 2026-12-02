"""Geometry helpers: map projections, longitude handling, geodesic distances and bin edges."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from pyproj import Geod, Transformer

NORTH_POLAR_STEREO = "+proj=stere +lat_0=90 +lat_ts=90 +lon_0=0 +datum=WGS84 +units=m +no_defs"
"""PROJ string of the north polar stereographic projection (true scale at the pole) used for binning."""


def normalise_crs(crs):
    """Correct the common 'espg:' misspelling of 'EPSG:' in a CRS string.

    Args:
        crs: Any CRS specification accepted by pyproj (string, integer EPSG code, ``pyproj.CRS``...).

    Returns:
        The same specification, with a leading 'espg:' (any case) replaced by 'EPSG:'. Inputs that are
        not strings are returned unchanged.
    """
    if isinstance(crs, str) and crs.lower().startswith("espg:"):
        return "EPSG:" + crs.split(":", 1)[1]
    return crs


@lru_cache(maxsize=32)
def _transformer(crs_from: str, crs_to: str) -> Transformer:
    """Create a pyproj Transformer (cached, because creating one is slow)."""
    return Transformer.from_crs(normalise_crs(crs_from), normalise_crs(crs_to), always_xy=True)


def get_transformer(crs_from: str, crs_to: str) -> Transformer:
    """Return a cached pyproj Transformer between two coordinate reference systems.

    Coordinates are always ordered (x, y), i.e. (longitude, latitude) for geographic systems.

    Args:
        crs_from (str): Source CRS, e.g. "EPSG:4326".
        crs_to (str): Target CRS, e.g. "EPSG:3413".

    Returns:
        pyproj.Transformer: Transformer whose ``transform(x, y)`` converts from ``crs_from`` to ``crs_to``.
    """
    return _transformer(str(crs_from), str(crs_to))


def project_lonlat(lon, lat, crs: str = NORTH_POLAR_STEREO, source_crs: str = "EPSG:4326"):
    """Project longitude/latitude coordinates into a projected coordinate system.

    Args:
        lon (array-like): Longitudes in degrees east.
        lat (array-like): Latitudes in degrees north.
        crs (str): Target CRS. Defaults to the north polar stereographic projection.
        source_crs (str): CRS of the input coordinates. Defaults to "EPSG:4326" (WGS84 lon/lat).

    Returns:
        tuple[np.ndarray, np.ndarray]: Projected x and y coordinates (metres for the default projection).

    Raises:
        ValueError: If any longitude or latitude is NaN or infinite.
    """
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    if not (np.isfinite(lon).all() and np.isfinite(lat).all()):
        raise ValueError("Non-finite longitude/latitude found; drop or fill NaNs before binning.")
    x, y = get_transformer(source_crs, crs).transform(lon, lat)
    return np.asarray(x), np.asarray(y)


def wrap_lon(lon, convention: int = 180):
    """Wrap longitudes into a standard range.

    Args:
        lon (array-like or float): Longitudes in degrees.
        convention (int): 180 to wrap into [-180, 180), or 360 to wrap into [0, 360). Defaults to 180.

    Returns:
        np.ndarray: Wrapped longitudes.

    Raises:
        ValueError: If ``convention`` is not 180 or 360.
    """
    lon = np.asarray(lon, dtype=float)
    if convention == 180:
        return (lon + 180.0) % 360.0 - 180.0
    if convention == 360:
        return lon % 360.0
    raise ValueError("convention must be 180 or 360")


def lon_within(lon, centre: float, tol: float):
    """Find longitudes within a tolerance of a central meridian.

    The angular difference is used, so the test works across the dateline (e.g. 179.8° and -179.8° are
    both within 0.5° of 180°).

    Args:
        lon (array-like): Longitudes in degrees.
        centre (float): Central longitude in degrees.
        tol (float): Half-width of the band in degrees.

    Returns:
        np.ndarray: Boolean mask, True where ``|lon - centre| <= tol``.
    """
    d = (np.asarray(lon, dtype=float) - centre + 180.0) % 360.0 - 180.0
    return np.abs(d) <= tol


def geodesic_distance_km(lat_ref: float, lon_ref: float, lats, lons, ellps: str = "WGS84"):
    """Compute geodesic (shortest-path) distances on the ellipsoid from one point to many points.

    Args:
        lat_ref (float): Latitude of the reference point in degrees north.
        lon_ref (float): Longitude of the reference point in degrees east.
        lats (array-like): Latitudes of the target points in degrees north.
        lons (array-like): Longitudes of the target points in degrees east.
        ellps (str): Ellipsoid name understood by pyproj. Defaults to "WGS84".

    Returns:
        np.ndarray: Distances in kilometres, one per target point.
    """
    lats = np.asarray(lats, dtype=float)
    lons = np.asarray(lons, dtype=float)
    geod = Geod(ellps=ellps)
    _, _, dist_m = geod.inv(np.full(lats.shape, lon_ref), np.full(lats.shape, lat_ref), lons, lats)
    return np.asarray(dist_m) / 1000.0


def lon_edges(lon_min: float, lon_max: float, lon_step: float) -> np.ndarray:
    """Build evenly spaced bin edges between two values.

    The last edge is always exactly ``lon_max``, so the final bin is narrower when the range is not a
    multiple of the step.

    Args:
        lon_min (float): First edge.
        lon_max (float): Last edge.
        lon_step (float): Spacing between edges.

    Returns:
        np.ndarray: Increasing bin edges from ``lon_min`` to ``lon_max``.
    """
    edges = np.arange(lon_min, lon_max, lon_step, dtype=float)
    if edges.size and lon_max - edges[-1] < 1e-9:
        edges = edges[:-1]
    return np.append(edges, float(lon_max))


def lat_edges(lat_min: float, lat_max: float, lat_step: float, equal_area: bool = True) -> np.ndarray:
    """Build latitude bin edges, optionally giving bins of equal area.

    With ``equal_area=True`` the edges are evenly spaced in sin(latitude), so lon/lat bins of the same
    longitude width cover the same area on the sphere. The spacing in sin(latitude) equals
    sin(``lat_step``), so bins are about ``lat_step`` degrees tall near the equator and taller towards the pole.

    Args:
        lat_min (float): Southern edge in degrees north.
        lat_max (float): Northern edge in degrees north.
        lat_step (float): Nominal bin height in degrees.
        equal_area (bool): Space the edges evenly in sin(latitude) instead of in degrees. Defaults to True.

    Returns:
        np.ndarray: Increasing latitude edges from ``lat_min`` to ``lat_max`` in degrees.
    """
    if not equal_area:
        return lon_edges(lat_min, lat_max, lat_step)
    s_min, s_max = np.sin(np.radians([lat_min, lat_max]))
    s_step = np.sin(np.radians(lat_step))
    e = np.arange(s_min, s_max, s_step)
    if e.size and s_max - e[-1] < 1e-9:
        e = e[:-1]
    e = np.append(e, s_max)
    return np.degrees(np.arcsin(np.clip(e, -1.0, 1.0)))
