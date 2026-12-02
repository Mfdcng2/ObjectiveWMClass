"""raia: objective water-mass classification of ocean profile data with Gaussian Mixture Models.

raia takes temperature/salinity profiles (e.g. Arctic Ocean CTD and ITP data) through the whole
classification workflow:

* :mod:`raia.sampling`: thin oversampled regions, periods and months to reduce sampling bias;
* :mod:`raia.physics`: compute potential vorticity;
* :mod:`raia.gmm`: choose the number of clusters and fit an ensemble of GMMs with consistent labels;
* :mod:`raia.sections`: extract and grid trans-polar sections;
* :mod:`raia.thickness`: compute probability-weighted water-mass thickness;
* :mod:`raia.plotting`: figures for every step (import separately: ``from raia import plotting``);
* :mod:`raia.config`, :mod:`raia.geo`, :mod:`raia.utils`: column names, geometry and data loading.

The most-used functions and classes can be imported directly from ``raia``.

Example:
    >>> import raia
    >>> df = raia.load_dataframe("profiles.pkl")
    >>> df_s = raia.stratified_sample(df, [raia.Period(1980, 2000, 0.99), raia.Period(2000, 2023, 0.935)])
    >>> ens = raia.GMMEnsemble(6, features=["SA_z", "CT_z", "PV_z"], random_state=0).fit(df_s)
    >>> df_out = ens.add_to_dataframe(df_s)
"""
from .config import (DEFAULT_COLUMNS, LABEL_COL, OGLETHORPE_WATER_MASS_COLUMNS, PROB_PREFIX, VAR_PREFIX,
                     Columns)
from .gmm import (ClusterSelection, EnsembleStats, GMMEnsemble, align_to_reference, elbow_k, gmm_ensemble,
                  make_seeds, select_n_clusters)
from .physics import calc_pv, calc_pv_basic, minmax_scale
from .sampling import (BinAssignment, Period, ThresholdResult, cap_latlon_bins, cap_per_bin, cap_xy_bins,
                       find_count_threshold, latlon_bin_ids, latlon_count_threshold, method34,
                       sample_equal_per_bin, stratified_sample, xy_bin_ids, xy_count_threshold)
from .sections import Section, extract_section, grid_section
from .thickness import STANDARD_DEPTHS_800, CompletenessTolerances, calculate_thickness, load_bathymetry
from .utils import autocorrelation_matrix, load_dataframe

__version__ = "0.1.0"

# Plotting is imported lazily (``from raia import plotting``) so that the core package
# works without matplotlib/cartopy/plotly installed.
