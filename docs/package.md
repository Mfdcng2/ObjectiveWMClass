# raia package

Spatial sampling, Gaussian-mixture-model (GMM) ensembles and diagnostics for ocean profile data
(T/S/depth profiles, e.g. the Arctic water-mass work inspired by Oglethorpe et al., 2026).

## Install

```bash
pip install -e .                 # core: numpy, pandas, scipy, scikit-learn, joblib, pyproj
pip install -e ".[all]"          # + gsw (PV), matplotlib, cartopy (maps), plotly (interactive)
pip install -e ".[dev]" && pytest   # run the test suite
```

## Quick start

```python
import raia as wm
from raia import plotting as wplot

df = wm.load_dataframe("profiles.pkl")

# 1. De-cluster the sampling (the original "method 34")
periods = [wm.Period(1980, 2000, quantile=0.99), wm.Period(2000, 2023, quantile=0.935)]
df_s = wm.stratified_sample(df, periods, random_state=22)

# 2. How many clusters?
feats = ["Conservative_Temperature_[deg_C]", "Absolute_Salinity_[PSU]", "Depth_[m]"]
sel = wm.select_n_clusters(df_s, feats, k_range=(2, 12), seeds=20, random_state=0)
wplot.plot_information_criteria(sel)

# 3. Ensemble of GMMs with aligned labels
ens = wm.GMMEnsemble(sel.best_k, feats, ensemble_size=100, random_state=0).fit(df_s)
df_out = ens.add_to_dataframe(df_s)   # prob_cluster_k, var_per_sample_k, gmm_label

# 4. Diagnostics
wplot.plot_section_probabilities(df_out, start_lat=70, start_lon=-140)
wplot.plot_section_variance(df_out, kind="points")
thick = wm.calculate_thickness(df_out, "IBCAO.dat", res_m=150_000)
```

### Different column names?

Every function takes `cols=`. Describe your columns once:

```python
cols = wm.Columns(lat="lat", lon="lon", depth="depth", temperature="CT", salinity="SA",
                  profile="cast_id", source="cruise", year="yr", month="mon")
wm.stratified_sample(df, periods, cols=cols)
```

## Modules

| module | contents |
|---|---|
| `config` | `Columns`, column prefixes, input validation |
| `geo` | pyproj projections (replaces Basemap), longitude wrapping, geodesic distances, bin edges |
| `sampling` | one shared bin assignment, threshold detection, per-bin capping, `stratified_sample` |
| `physics` | `calc_pv_basic`, `calc_pv` (needs `gsw`) |
| `gmm` | `GMMEnsemble`, `select_n_clusters`, `make_seeds`, `elbow_k` |
| `sections` | `extract_section`, `grid_section` (cross sections without plotting) |
| `thickness` | `calculate_thickness`, bathymetry loading and gridding |
| `plotting` | all figures (matplotlib; cartopy/plotly optional) |
| `utils` | `load_dataframe`, `autocorrelation_matrix` |

## Old function → new function

| original | new |
|---|---|
| `sample_bins_of_bins_proj` | `sample_equal_per_bin(mode="min" / "mean" / int)` |
| `profileNo_vs_xy_bins`, `profileNo_vs_latlon_bins` | `xy_count_threshold` / `latlon_count_threshold` → `ThresholdResult`; plot with `plotting.plot_bin_counts` |
| `sample_cap_bins_xy`, `sample_cap_bins` | `cap_xy_bins`, `cap_latlon_bins` (both use `cap_per_bin`) |
| `plot_heatmap_npts_xy`, `plot_heatmap_npts` | `plotting.plot_bin_heatmap(binning="xy" / "latlon")` |
| `method34` | `stratified_sample(periods=[...])`; `method34` kept as a wrapper |
| `plot_geo`, `plot_3d` | `plotting.plot_geo`, `plotting.plot_3d` |
| `compute_great_circle_distance_km` | `geo.geodesic_distance_km` |
| `cross_sec_lon` | `plotting.plot_section_labels` |
| `cross_sec_lon_prob`, `_prob2`, `_prob3` | `plotting.plot_section_probabilities(kind="points" / "gridded")` |
| `cross_sec_lon_var`, `_var2` | `plotting.plot_section_variance(kind=...)` |
| `water_mass_fraction_plot_kate` | `plotting.plot_section_water_masses(columns=...)` |
| (any other columns) | `plotting.plot_section(df, value_cols, ...)` |
| `calc_PV_basic` | `calc_pv_basic` |
| `calc_PV`, `normalize`, `calculate_h_and_PV_from_rho`, `compute_gradient` | `calc_pv`, `minmax_scale` |
| `feature_histograms` | `plotting.plot_feature_histograms` |
| `autocorrelation_matrix`, `plot_autocorrelation_matrix` | same names (`utils`, `plotting`) |
| `fit_member`, `gmm_ensemble`, `match_labels`, `gmm_probs`, `gmm_vars` | `GMMEnsemble` (`.fit`, `.stats`, `.add_to_dataframe`) |
| `fit_gmm_seed`, `cluster_number_finder` | `select_n_clusters` → `ClusterSelection` |
| `calculate_thickness` | `calculate_thickness` (keyword arguments, see docstring) |
| `df_conversion` | `load_dataframe` (csv / pickle / parquet / feather) |
| `seed_maker` | `make_seeds` |

## Behaviour changes vs. the original code

These were bugs or fragile spots in the original. Results can differ from old runs where noted.

**Results can change**
- **Label matching** (`match_labels`): the original matched each member's clusters to the reference
  by greedy nearest neighbour on the first two features only, so two clusters could map to the same
  reference cluster. Its docstring said Hungarian algorithm, and that is what is used now, on
  standardised means over all features (configurable: `match_features`, `standardize_matching`).
- **Reproducibility**: `gmm_ensemble` drew seeds with an unseeded `random.sample` and ignored
  `random_state`; the capping samplers used unseeded `np.random`. Everything now takes `random_state`.
- **Section distance**: the original measured straight distance from the start point, so points
  south of the start were folded onto positive distances. Distance is now signed along the track
  through the pole, and the pole marker is computed rather than fixed at 2200 km.
- **`calc_pv_basic`** groups by (Source, Profile_Number) when a Source column exists; the original
  grouped by Profile_Number alone, merging different casts that share a number.
- **Mixed-layer removal** in `calc_pv` sorts each profile by depth first.
- **Smoothing** of gridded sections ignores NaNs instead of spreading them.
- **Variance sections** are shown unscaled; the original multiplied by 100 and, in the
  raw-points version, capped the colour scale at 1.
- Bin counting used for thresholds now includes points on the far grid edge, matching the samplers.
  The original counted them in the sampler but dropped them from the threshold count.

**Crashes and silent problems fixed**
- `profileNo_vs_*` raised `TypeError` when no transition was found (`list[None]`); now a fallback or a clear error (`on_missing`).
- Multi-panel section plots only worked for 6 clusters (hard-coded grid); layout now adapts to any number.
- `gmm_probs` wrote `prob_mean_cluster_k` while the plots read `prob_cluster_k`; names are now shared constants.
- `cross_sec_lon` coloured by the label column of ensemble member *n*, not a consensus label.
- `calculate_thickness` raised `NameError` for bathymetry already in EPSG:3413, used the `'espg'`
  typo, hard-coded 6 clusters, read `'z'` regardless of `bath_cols`, and renamed the caller's columns in place.
- `method34` added a stray `level_1` column via `reset_index(drop=False)`.
- `plt.show(renderer='browser')` is not a matplotlib option; matplotlib functions now take `save_path` / `show`, plotly ones take `renderer`.
- `tempfile.mktemp` (unsafe) is gone; joblib memory-maps large arrays to workers automatically.
- `gmm_probs` and `gmm_vars` each ran every member's prediction; `GMMEnsemble.stats` gets mean and variance in one pass.
- Functions no longer modify the DataFrame you pass in, and all return their figure or result.
- Basemap (deprecated) is replaced by pyproj for projections and cartopy for maps.

## Notes
- Cartopy downloads coastline data on first use. Offline, set `raia.plotting.DRAW_MAP_FEATURES = False`.
- `load_dataframe` can read pickles; only load pickle files you trust.
