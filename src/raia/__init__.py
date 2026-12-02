"""raia: spatial sampling, GMM ensembles and diagnostics for ocean profile data."""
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
