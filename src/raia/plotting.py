"""Plotting. Every function returns its figure and accepts ``save_path`` / ``show``.

matplotlib is required; cartopy (maps) and plotly (interactive plots) are optional and are
imported only by the functions that need them.
"""
from __future__ import annotations

import math
import warnings
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from .config import (DEFAULT_COLUMNS, LABEL_COL, OGLETHORPE_WATER_MASS_COLUMNS, PROB_PREFIX, VAR_PREFIX,
                     Columns, require_columns)
from .geo import NORTH_POLAR_STEREO
from .sampling import ThresholdResult, latlon_bin_ids, xy_bin_ids
from .sections import Section, extract_section, grid_section


# --------------------------------------------------------------------------- helpers
def _plt():
    import matplotlib.pyplot as plt
    return plt


def _cartopy():
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
    except ImportError as e:
        raise ImportError("Map plots need cartopy: pip install 'raia[maps]'") from e
    return ccrs, cfeature


def _plotly():
    try:
        import plotly.express as px
        import plotly.graph_objects as go
    except ImportError as e:
        raise ImportError("Interactive plots need plotly: pip install 'raia[interactive]'") from e
    return px, go


def _finish(fig, save_path=None, show=True, dpi=300):
    plt = _plt()
    if save_path is not None:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def discrete_cmap(n: int, base: str = "viridis_r"):
    """ListedColormap with ``n`` colours and a BoundaryNorm centred on integers 0..n-1."""
    plt = _plt()
    from matplotlib.colors import BoundaryNorm, ListedColormap
    cmap = ListedColormap(plt.get_cmap(base)(np.linspace(0, 1, n)))
    return cmap, BoundaryNorm(np.arange(-0.5, n + 0.5, 1), cmap.N)


def infer_cluster_columns(df: pd.DataFrame, prefix: str) -> list:
    found = sorted((c for c in df.columns if c.startswith(prefix) and c[len(prefix):].isdigit()),
                   key=lambda c: int(c[len(prefix):]))
    if not found:
        raise KeyError(f"No columns named '{prefix}<k>' found.")
    return found


def _cartopy_crs_from(crs_str):
    ccrs, _ = _cartopy()
    import pyproj
    return ccrs.Projection(pyproj.CRS.from_user_input(crs_str))


# Set to False to skip land/coastline layers (cartopy downloads them from Natural Earth on first
# use, which fails on machines without internet access).
DRAW_MAP_FEATURES = True


def _polar_axes(fig, spec, lat_min: float):
    ccrs, cfeature = _cartopy()
    ax = fig.add_subplot(spec, projection=ccrs.NorthPolarStereo())
    ax.set_extent([-180, 180, lat_min, 90], crs=ccrs.PlateCarree())
    if DRAW_MAP_FEATURES:
        ax.add_feature(cfeature.LAND, facecolor="lightgrey", zorder=2)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5, zorder=3)
    ax.gridlines(linewidth=0.3, color="grey", alpha=0.5)
    return ax


# --------------------------------------------------------------------------- binning diagnostics
def plot_bin_counts(result: ThresholdResult, show_threshold: bool = True, ax=None,
                    save_path=None, show: bool = True):
    """Sorted bin occupancy with the detected transition."""
    plt = _plt()
    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(7, 4))
    ax.plot(np.arange(len(result.sorted_counts)), result.sorted_counts)
    if show_threshold and result.index is not None:
        ax.plot(result.index, result.sorted_counts[result.index], "o", color="red",
                label=f"threshold = {result.value} (q={result.quantile})")
        ax.legend()
    ax.set_xlabel("Bin no. (sorted)")
    ax.set_ylabel("Number of points per bin")
    return _finish(fig, save_path, show)


def plot_bin_heatmap(df: pd.DataFrame, binning: str = "xy", *, n_x_bins: int = 100, n_y_bins: int = 100,
                     lon_step: float = 5.0, lat_step: float = 5.0, lat_range=(55.0, 90.0),
                     crs: str = NORTH_POLAR_STEREO, vmax: Optional[float] = None, cmap: str = "Wistia",
                     draw_grid: bool = True, cols: Columns = DEFAULT_COLUMNS, figsize=(8, 8),
                     save_path=None, show: bool = True):
    """Map of point counts per bin. ``binning='xy'`` (projected grid) or ``'latlon'``
    (equal-area lon/lat grid).
    Uses exactly the same bin assignment as the samplers."""
    plt = _plt()
    ccrs, cfeature = _cartopy()
    if binning == "xy":
        ba = xy_bin_ids(df, n_x_bins, n_y_bins, cols, crs)
        data_crs = _cartopy_crs_from(crs)
        lat_min = float(df[cols.lat].min())
        title = "Number of points per bin (projected grid)"
    elif binning == "latlon":
        ba = latlon_bin_ids(df, lon_step, lat_step, lat_range=lat_range, cols=cols)
        data_crs = ccrs.PlateCarree()
        lat_min = lat_range[0]
        title = f"Number of points per bin ({lon_step}° lon × ~{lat_step}° lat equal-area)"
    else:
        raise ValueError("binning must be 'xy' or 'latlon'")
    counts = ba.counts_grid().astype(float)
    counts[counts == 0] = np.nan

    fig = plt.figure(figsize=figsize)
    ax = _polar_axes(fig, 111, lat_min)
    pcm = ax.pcolormesh(ba.x_edges, ba.y_edges, counts.T, cmap=cmap, vmin=1,
                        vmax=vmax or np.nanmax(counts), transform=data_crs, zorder=1,
                        edgecolors="grey" if draw_grid else "none", linewidth=0.05 if draw_grid else 0)
    fig.colorbar(pcm, ax=ax, orientation="horizontal", pad=0.05, label="Number of points per bin")
    ax.set_title(title)
    return _finish(fig, save_path, show)


# --------------------------------------------------------------------------- cluster overviews
def plot_feature_histograms(df: pd.DataFrame, feature_col: str, label_col: str = LABEL_COL,
                            xlabel: Optional[str] = None, bins: int = 50, xlim=None, figsize=None,
                            save_path=None, show: bool = True):
    """One histogram per cluster label (labels need not be 0..n-1)."""
    plt = _plt()
    require_columns(df, [feature_col, label_col])
    labels = np.sort(df[label_col].dropna().unique())
    n = len(labels)
    colours = plt.get_cmap("viridis_r")(np.linspace(0, 1, n))
    fig, axes = plt.subplots(n, 1, figsize=figsize or (12, 1.8 * n + 1), sharex=True, squeeze=False)
    edges = np.histogram_bin_edges(df[feature_col].dropna(), bins=bins, range=xlim)
    for ax, lab, c in zip(axes[:, 0], labels, colours):
        ax.hist(df.loc[df[label_col] == lab, feature_col].dropna(), bins=edges, color=c, alpha=0.7,
                label=f"Cluster {lab}")
        ax.legend(loc="upper right")
        ax.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))
    xlabel = xlabel or feature_col
    fig.supxlabel(xlabel)
    fig.supylabel("Frequency")
    fig.suptitle(f"{xlabel} by cluster")
    fig.tight_layout()
    return _finish(fig, save_path, show)


def plot_autocorrelation_matrix(acf_df: pd.DataFrame, title: str = "Autocorrelation matrix", figsize=(14, 6),
                                cmap: str = "coolwarm", annot: bool = True, fmt: str = ".2f",
                                save_path=None, show: bool = True):
    """Heatmap of :func:`raia.utils.autocorrelation_matrix` output (no seaborn needed)."""
    plt = _plt()
    from matplotlib.colors import TwoSlopeNorm
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(acf_df.to_numpy(float), cmap=cmap, norm=TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1), aspect="auto")
    ax.set_xticks(range(acf_df.shape[1]), acf_df.columns)
    ax.set_yticks(range(acf_df.shape[0]), acf_df.index)
    if annot:
        for (i, j), v in np.ndenumerate(acf_df.to_numpy(float)):
            if np.isfinite(v):
                ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Autocorrelation")
    ax.set_xlabel("Lag")
    ax.set_ylabel("Feature")
    ax.set_title(title, fontweight="bold")
    fig.tight_layout()
    return _finish(fig, save_path, show)


def plot_information_criteria(selection, save_path=None, show: bool = True):
    """BIC/AIC curves per seed with the selected k (output of :func:`select_n_clusters`)."""
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True)
    for ax, (name, tab) in zip(axes, [("BIC", selection.bic), ("AIC", selection.aic)]):
        for _, row in tab.iterrows():
            ax.plot(selection.ks, row.to_numpy(), color="grey", alpha=0.4)
        ax.plot(selection.ks, tab.mean().to_numpy(), color="black", lw=2, label="mean")
        ax.axvline(selection.best_k, color="red", ls="--", label=f"k = {selection.best_k}")
        ax.set_title(name)
        ax.set_xlabel("Number of clusters")
        ax.legend()
    fig.tight_layout()
    return _finish(fig, save_path, show)


def _plotly_show(fig, show, renderer):
    if show:
        fig.show(renderer=renderer) if renderer else fig.show()
    return fig


def plot_geo(df: pd.DataFrame, label_col: str = LABEL_COL, title: str = "GMM clusters",
             marker_size: int = 5, renderer: Optional[str] = None, show: bool = True,
             cols: Columns = DEFAULT_COLUMNS):
    """Interactive orthographic map of hard labels (plotly). ``renderer='browser'`` opens a tab."""
    px, _ = _plotly()
    require_columns(df, [cols.lat, cols.lon, label_col])
    labels = np.sort(df[label_col].unique())
    colours = px.colors.sample_colorscale("Viridis_r", np.linspace(0, 1, len(labels)))
    d = df.assign(_cluster=df[label_col].astype(str))
    fig = px.scatter_geo(d, lat=cols.lat, lon=cols.lon, color="_cluster", title=title,
                         category_orders={"_cluster": [str(l) for l in labels]},
                         color_discrete_sequence=colours)
    fig.update_traces(marker=dict(size=marker_size, opacity=0.9))
    fig.update_geos(projection_type="orthographic", showcoastlines=True, showcountries=True,
                    projection_rotation=dict(lat=float(df[cols.lat].mean()), lon=float(df[cols.lon].mean())))
    fig.update_layout(height=800, width=800, legend_title_text="Cluster")
    return _plotly_show(fig, show, renderer)


def plot_3d(df: pd.DataFrame, label_col: str = LABEL_COL, title: str = "Lat–lon–depth view of clusters",
            marker_size: int = 3, renderer: Optional[str] = None, show: bool = True,
            cols: Columns = DEFAULT_COLUMNS):
    """Interactive 3-D scatter (lat, lon, depth); depth axis points down."""
    px, _ = _plotly()
    require_columns(df, [cols.lat, cols.lon, cols.depth, label_col])
    labels = np.sort(df[label_col].unique())
    colours = px.colors.sample_colorscale("Viridis_r", np.linspace(0, 1, len(labels)))
    d = df.assign(_cluster=df[label_col].astype(str))
    fig = px.scatter_3d(d, x=cols.lat, y=cols.lon, z=cols.depth, color="_cluster", title=title,
                        category_orders={"_cluster": [str(l) for l in labels]},
                        color_discrete_sequence=colours)
    fig.update_traces(marker=dict(size=marker_size))
    fig.update_layout(scene=dict(xaxis_title="Latitude", yaxis_title="Longitude", zaxis_title="Depth (m)",
                                 zaxis=dict(autorange="reversed")),
                      height=800, width=800, legend_title_text="Cluster")
    return _plotly_show(fig, show, renderer)


# --------------------------------------------------------------------------- cross sections
def add_section_map(ax, section: Section):
    """Draw the section track (start → pole → end) on a cartopy polar axes."""
    ccrs, _ = _cartopy()
    ax.plot([section.start_lon, section.start_lon, section.end_lon], [section.start_lat, 90.0, section.start_lat],
            color="black", lw=1.5, transform=ccrs.Geodetic(), zorder=4)
    for lon, txt in [(section.start_lon, "Start"), (section.end_lon, "End")]:
        ax.text(lon, section.start_lat - 3, txt, transform=ccrs.PlateCarree(), fontsize=7, ha="center", zorder=5)
    ax.set_title("Section location", fontsize=9)


def plot_section(df: pd.DataFrame, value_cols: Sequence[str], *, kind: str = "gridded",
                 titles: Optional[Sequence[str]] = None, start_lat: float = 70.0, start_lon: float = -140.0,
                 end_lon: Optional[float] = None, tol: float = 0.5, max_depth: float = 850.0,
                 depth_bin_size: float = 10.0, dist_bin_size: float = 2.2, smooth_sigma: float = 1.0,
                 scale: float = 1.0, vmin: Optional[float] = 0.0, vmax: Optional[float] = None,
                 cmap: str = "viridis", cbar_label: str = "", suptitle: str = "", ncols: int = 2,
                 point_size: float = 8, show_pole: bool = True, show_map: bool = False, panel_size=(5.5, 3.5),
                 cols: Columns = DEFAULT_COLUMNS, save_path=None, show: bool = True):
    """Generic multi-panel trans-polar section: one panel per column in ``value_cols`` with a
    shared colour bar. ``kind='gridded'`` bins/interpolates/smooths; ``kind='points'`` scatters
    raw points. The layout adapts to any number of panels (the original grid only worked for 6).
    """
    plt = _plt()
    if kind not in ("gridded", "points"):
        raise ValueError("kind must be 'gridded' or 'points'")
    value_cols = list(value_cols)
    titles = list(titles) if titles is not None else value_cols
    if len(titles) != len(value_cols):
        raise ValueError("titles must match value_cols in length")
    sec = extract_section(df, start_lat, start_lon, end_lon, tol, cols)
    if sec.data.empty:
        raise ValueError("No points fall on the section; widen `tol` or check longitudes.")
    require_columns(sec.data, value_cols)

    if kind == "gridded":
        grid = grid_section(sec, value_cols, depth_bin_size, dist_bin_size, max_depth, scale, smooth_sigma, cols=cols)
        all_vals = np.concatenate([f[np.isfinite(f)] for f in grid.fields.values()] or [np.array([0.0])])
    else:
        all_vals = sec.data[value_cols].to_numpy(float).ravel() * scale
        all_vals = all_vals[np.isfinite(all_vals)]
    vmax = vmax if vmax is not None else (float(all_vals.max()) if all_vals.size else 1.0)

    n = len(value_cols)
    ncols = max(1, min(ncols, n))
    nrows = math.ceil(n / ncols)
    extra = 2 if show_map else 1
    fig = plt.figure(figsize=(panel_size[0] * ncols + 1.5 * extra, panel_size[1] * nrows + 0.8))
    gs = fig.add_gridspec(nrows, ncols + extra, width_ratios=[1] * ncols + [0.05] + ([0.6] if show_map else []),
                          wspace=0.35, hspace=0.55)
    mappable = None
    for i, (c, t) in enumerate(zip(value_cols, titles)):
        ax = fig.add_subplot(gs[i // ncols, i % ncols])
        if kind == "gridded":
            mappable = ax.pcolormesh(grid.x, grid.z, grid.fields[c], shading="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        else:
            mappable = ax.scatter(sec.data["dist_km"], sec.data[cols.depth], c=sec.data[c] * scale, cmap=cmap,
                                  vmin=vmin, vmax=vmax, s=point_size, edgecolors="none")
        if show_pole:
            ax.axvline(sec.pole_km, color="white", ls="--", lw=1)
        ax.set_ylim(max_depth, 0)
        ax.set_title(t)
        ax.set_xlabel(f"Distance (km) from {sec.start_label}")
        ax.set_ylabel("Depth (m)")
    cax = fig.add_subplot(gs[:, ncols])
    fig.colorbar(mappable, cax=cax).set_label(cbar_label)
    if show_map:
        try:
            add_section_map(_polar_axes(fig, gs[:, ncols + 1], 55.0), sec)
        except ImportError as e:
            warnings.warn(str(e))
    if suptitle:
        fig.suptitle(suptitle, fontsize=15)
    return _finish(fig, save_path, show)


def plot_section_probabilities(df, n_clusters: Optional[int] = None, prefix: str = PROB_PREFIX,
                               kind: str = "gridded", **kwargs):
    """Cluster-probability section in %."""
    cols_ = infer_cluster_columns(df, prefix)[:n_clusters] if n_clusters is None else [f"{prefix}{k}" for k in range(n_clusters)]
    kwargs.setdefault("titles", [f"Cluster {c[len(prefix):]} probability" for c in cols_])
    kwargs.setdefault("suptitle", "GMM cluster probabilities — section through the North Pole")
    kwargs.setdefault("cbar_label", "Probability (%)")
    kwargs.setdefault("vmax", 100.0)
    return plot_section(df, cols_, kind=kind, scale=kwargs.pop("scale", 100.0), **kwargs)


def plot_section_variance(df, n_clusters: Optional[int] = None, prefix: str = VAR_PREFIX,
                          kind: str = "gridded", **kwargs):
    """Across-member probability variance. Values are
    shown unscaled; the original multiplied variances by 100 and, in the raw-points version, clipped the
    colour scale at 1."""
    cols_ = infer_cluster_columns(df, prefix) if n_clusters is None else [f"{prefix}{k}" for k in range(n_clusters)]
    kwargs.setdefault("titles", [f"Cluster {c[len(prefix):]} variance" for c in cols_])
    kwargs.setdefault("suptitle", "GMM ensemble variance — section through the North Pole")
    kwargs.setdefault("cbar_label", "Variance")
    return plot_section(df, cols_, kind=kind, **kwargs)


def plot_section_water_masses(df, columns: Sequence[str] = tuple(OGLETHORPE_WATER_MASS_COLUMNS),
                              kind: str = "gridded", **kwargs):
    """Water-mass fraction section in % for any set of fraction columns."""
    columns = list(columns)
    kwargs.setdefault("titles", [c.replace("_[fraction]", "").replace("_", " ") for c in columns])
    kwargs.setdefault("suptitle", "Water-mass fractions — section through the North Pole")
    kwargs.setdefault("cbar_label", "Fraction (%)")
    kwargs.setdefault("vmax", 100.0)
    return plot_section(df, columns, kind=kind, scale=kwargs.pop("scale", 100.0), **kwargs)


def plot_section_labels(df, label_col: str = LABEL_COL, n_clusters: Optional[int] = None, *,
                        start_lat: float = 70.0, start_lon: float = -140.0, end_lon: Optional[float] = None,
                        tol: float = 0.5, max_depth: Optional[float] = None, point_size: float = 8,
                        alpha: float = 0.3, show_map: bool = True, show_pole: bool = True,
                        cols: Columns = DEFAULT_COLUMNS, save_path=None, show: bool = True):
    """Hard cluster labels along the section with an optional location map."""
    plt = _plt()
    sec = extract_section(df, start_lat, start_lon, end_lon, tol, cols)
    require_columns(sec.data, [label_col])
    n = n_clusters or int(df[label_col].max()) + 1
    cmap, norm = discrete_cmap(n)
    fig = plt.figure(figsize=(16, 5))
    gs = fig.add_gridspec(1, 2 if show_map else 1, width_ratios=[3, 1] if show_map else [1], wspace=0.05)
    ax = fig.add_subplot(gs[0])
    sc = ax.scatter(sec.data["dist_km"], sec.data[cols.depth], c=sec.data[label_col], cmap=cmap, norm=norm,
                    s=point_size, alpha=alpha)
    if show_pole:
        ax.axvline(sec.pole_km, color="grey", ls="--", lw=1)
    ax.invert_yaxis()
    if max_depth is not None:
        ax.set_ylim(max_depth, 0)
    ax.set_xlabel(f"Distance (km) from {sec.start_label}")
    ax.set_ylabel("Depth (m)")
    ax.set_title("GMM clusters — section through the North Pole")
    cb = fig.colorbar(sc, ax=ax, pad=0.02, ticks=range(n))
    cb.set_ticklabels([f"Cluster {i}" for i in range(n)])
    if show_map:
        try:
            add_section_map(_polar_axes(fig, gs[1], 55.0), sec)
        except ImportError as e:
            warnings.warn(str(e))
    return _finish(fig, save_path, show)
