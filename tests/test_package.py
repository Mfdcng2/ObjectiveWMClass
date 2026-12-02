import numpy as np
import pandas as pd
import pytest

import raia as wm
from raia.geo import lat_edges, lon_within, wrap_lon


@pytest.fixture
def profiles():
    """Synthetic Arctic profiles: 3 water masses stacked in depth, 2 sources, repeated profile numbers."""
    rng = np.random.default_rng(0)
    rows = []
    for src in ["A", "B"]:
        for p in range(60):
            lat = rng.uniform(70, 89)
            lon = rng.choice([-140.0, 40.0, 0.0]) + rng.uniform(-0.3, 0.3)
            for z in np.arange(2, 800, 25.0):
                T = -1.5 + 2.5 * np.exp(-((z - 400) / 150) ** 2) + rng.normal(0, 0.05)
                S = 30 + 5 * (1 - np.exp(-z / 200)) + rng.normal(0, 0.02)
                rows.append(dict(Source=src, Profile_Number=p, year=1990 + p % 30, month=1 + p % 12,
                                 **{"Latitude_[deg_N]": lat, "Longitude_[deg_E]": lon, "Depth_[m]": z,
                                    "Conservative_Temperature_[deg_C]": T, "Absolute_Salinity_[PSU]": S}))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- geo
def test_wrap_and_lon_within():
    assert np.allclose(wrap_lon([190, -190, 180]), [-170, 170, -180])
    assert lon_within(np.array([179.8, -179.8]), 180.0, 0.5).all()


def test_equal_area_lat_edges():
    e = lat_edges(55, 90, 5)
    assert e[0] == pytest.approx(55) and e[-1] == pytest.approx(90)
    assert np.allclose(np.diff(np.sin(np.radians(e)))[:-1], np.sin(np.radians(5)))


# ---------------------------------------------------------------- sampling
def test_threshold_and_cap(profiles):
    thr = wm.xy_count_threshold(profiles, 20, 20, quantile=0.9)
    out = wm.cap_xy_bins(profiles, thr.value, 20, 20, random_state=1)
    ba = wm.xy_bin_ids(out, 20, 20)  # extent changes slightly, so re-check with the original grid instead
    ids_orig = wm.xy_bin_ids(profiles, 20, 20).ids
    kept = ids_orig[profiles.index.get_indexer(out.index)]
    assert np.bincount(kept).max() <= thr.value
    # reproducible
    out2 = wm.cap_xy_bins(profiles, thr.value, 20, 20, random_state=1)
    assert out.index.equals(out2.index)


def test_threshold_fallback_and_raise():
    assert wm.find_count_threshold([5, 5, 5]).value == 5
    with pytest.raises(ValueError):
        wm.find_count_threshold([5, 5, 5], on_missing="raise")


def test_cap_per_bin_validates():
    df = pd.DataFrame({"a": range(4)})
    with pytest.raises(ValueError):
        wm.cap_per_bin(df, np.zeros(3), 1)
    out = wm.cap_per_bin(df, np.array([0, 0, 1, 1]), 1, random_state=0)
    assert len(out) == 2


def test_stratified_sample_and_method34(profiles):
    out = wm.method34(profiles, seed=3)
    assert 0 < len(out) <= len(profiles)
    assert "level_1" not in out.columns and "index" not in out.columns
    counts = out.groupby("month").size()
    assert counts.max() <= int(wm.stratified_sample(profiles, [wm.Period(1980, 2000, 0.99), wm.Period(2000, 2023, 0.935)],
                                                    equalize_months=False, random_state=3).groupby("month").size().mean())


def test_latlon_binning_warns_outside(profiles):
    df = profiles.copy()
    df.loc[0, "Latitude_[deg_N]"] = 40
    with pytest.warns(UserWarning):
        wm.latlon_bin_ids(df)


def test_sample_equal_per_bin(profiles):
    out = wm.sample_equal_per_bin(profiles, 10, 10, 4, mode="mean", keep_bin_columns=True)
    assert {"x_bin", "y_bin", "depth_bin"} <= set(out.columns)
    assert "x_bin" not in profiles.columns  # input untouched


def test_missing_column_message():
    with pytest.raises(KeyError, match="Latitude"):
        wm.xy_bin_ids(pd.DataFrame({"Longitude_[deg_E]": [0.0]}))


def test_custom_columns(profiles):
    cols = wm.Columns(lat="lat", lon="lon")
    df = profiles.rename(columns={"Latitude_[deg_N]": "lat", "Longitude_[deg_E]": "lon"})
    assert wm.xy_bin_ids(df, 5, 5, cols=cols).ids.shape == (len(df),)


# ---------------------------------------------------------------- physics
def test_pv_functions(profiles):
    pytest.importorskip("gsw")
    basic = wm.calc_pv_basic(profiles)
    assert basic["Pv"].notna().all() and len(basic) < len(profiles)
    full = wm.calc_pv(profiles)
    assert {"PV", "dPVdz"} <= set(full.columns)
    assert np.isfinite(full["PV"].dropna()).all()
    assert "PV" not in profiles.columns


def test_minmax_scale():
    assert np.allclose(wm.minmax_scale([0, 5, 10], 10, 100), [10, 55, 100])
    assert np.isnan(wm.minmax_scale([1, 1], 0, 1)).all()


# ---------------------------------------------------------------- gmm
def _blobs(n=300, seed=0):
    rng = np.random.default_rng(seed)
    centres = np.array([[0, 0], [6, 0], [0, 6]])
    X = np.vstack([c + rng.normal(0, 0.5, (n, 2)) for c in centres])
    return pd.DataFrame(X, columns=["T", "S"]), np.repeat([0, 1, 2], n)


def test_seeds_reproducible():
    assert wm.make_seeds(5, 1) == wm.make_seeds(5, 1)
    assert len(set(wm.make_seeds(50, 2))) == 50


def test_alignment_is_permutation():
    ref = np.array([[0, 0], [5, 0], [0, 5.0]])
    m = wm.align_to_reference(ref[[2, 0, 1]] + 0.1, ref)
    assert list(m) == [2, 0, 1]


def test_ensemble(profiles):
    df, truth = _blobs()
    ens = wm.GMMEnsemble(3, ["T", "S"], ensemble_size=6, random_state=0, n_jobs=1, verbose=False).fit(df)
    out = ens.add_to_dataframe(df, member_label_prefix="gmm_label_")
    probs = out[[f"prob_cluster_{k}" for k in range(3)]].to_numpy()
    assert np.allclose(probs.sum(1), 1)
    assert (out[[f"var_per_sample_{k}" for k in range(3)]].to_numpy() >= 0).all()
    assert ens.label_agreement().mean() > 0.99  # aligned members agree on well separated blobs
    ari = pd.crosstab(out["gmm_label"], truth).max(axis=1).sum() / len(truth)
    assert ari > 0.99


def test_select_n_clusters():
    df, _ = _blobs(200)
    sel = wm.select_n_clusters(df, ["T", "S"], k_range=(1, 6), seeds=3, random_state=0, n_jobs=1, verbose=False)
    assert sel.best_k in sel.ks and sel.bic.shape == (3, 6)
    with pytest.raises(ValueError):
        wm.select_n_clusters(df, ["T", "S"], k_range=(2, 3), seeds=1)


def _original_elbow_k(ks, scores):
    """Verbatim copy of `_elbow_k` from the original cluster_number_finder."""
    ks = np.asarray(ks, dtype=float)
    y = np.asarray(scores, dtype=float)
    y_range = y.max() - y.min()
    if y_range == 0:
        return None
    x = (ks - ks.min()) / (ks.max() - ks.min())
    yn = (y - y.min()) / y_range
    d1 = np.gradient(yn, x)
    d2 = np.gradient(d1, x)
    curvature = np.abs(d2) / (1.0 + d1 ** 2) ** 1.5
    interior = np.arange(1, len(ks) - 1)
    valid = interior[d2[interior] > 0]
    if valid.size == 0:
        return None
    return int(ks[valid[np.argmax(curvature[valid])]])


def test_elbow_matches_original():
    ks = np.arange(1, 9)
    rng = np.random.default_rng(0)
    for _ in range(50):
        y = np.sort(rng.normal(size=8))[::-1] * rng.uniform(1, 100)
        assert wm.elbow_k(ks, y) == _original_elbow_k(ks, y)
    assert wm.elbow_k(ks, np.ones(8)) is None


# ---------------------------------------------------------------- sections
def test_section_distances(profiles):
    sec = wm.extract_section(profiles, 70, -140, tol=0.5)
    assert sec.end_lon == pytest.approx(40.0)
    start = sec.data[sec.data.leg == "start"]
    end = sec.data[sec.data.leg == "end"]
    assert (start.dist_km <= sec.pole_km + 1e-6).all() and (end.dist_km >= sec.pole_km - 1e-6).all()
    assert 2200 < sec.pole_km < 2250  # 20° of meridian ≈ 2230 km
    g = wm.grid_section(sec, ["Depth_[m]"], max_depth=800)
    assert g.fields["Depth_[m]"].shape == (len(g.z), len(g.x))


def test_section_overlap_rejected(profiles):
    with pytest.raises(ValueError):
        wm.extract_section(profiles, 70, -140, end_lon=-140.2)


# ---------------------------------------------------------------- thickness
def test_thickness_uniform_probability():
    """With probability 1 everywhere on a deep cell, thickness ~= target depth."""
    lon, lat = np.meshgrid(np.linspace(-150, -130, 30), np.linspace(75, 80, 30))
    bathy = pd.DataFrame({"lon": lon.ravel(), "lat": lat.ravel(), "z": -3000.0})
    z = np.arange(0, 801, 5.0)
    df = pd.DataFrame({"Longitude_[deg_E]": -140.0, "Latitude_[deg_N]": 77.0, "Depth_[m]": z, "year": 2000,
                       "prob_cluster_0": 1.0, "prob_cluster_1": 0.0})
    th = wm.calculate_thickness(df, bathy, res_m=200_000, verbose=False)
    assert len(th) == 1
    assert th["thickness_prob_cluster_0"].iloc[0] == pytest.approx(800, abs=5)
    assert th["thickness_prob_cluster_1"].iloc[0] == 0
    assert "x" not in df.columns  # input untouched


def test_thickness_projected_bathymetry_no_nameerror():
    """Original raised NameError when bathymetry was already in EPSG:3413."""
    from raia.geo import get_transformer
    x, y = get_transformer("EPSG:4326", "EPSG:3413").transform(np.full(50, -140.0), np.linspace(76, 78, 50))
    bathy = pd.DataFrame({"x": x, "y": y, "z": -3000.0})
    df = pd.DataFrame({"Longitude_[deg_E]": -140.0, "Latitude_[deg_N]": 77.0, "Depth_[m]": np.arange(0, 801, 10.0),
                       "year": 2000, "prob_cluster_0": 0.5})
    th = wm.calculate_thickness(df, bathy, bathy_columns=("x", "y", "z"), bathy_crs="EPSG:3413",
                                res_m=200_000, verbose=False)
    assert th["thickness_prob_cluster_0"].iloc[0] == pytest.approx(400, abs=5)


# ---------------------------------------------------------------- utils
def test_autocorrelation_and_loader(tmp_path):
    df = pd.DataFrame({"a": np.arange(30.0), "b": np.sin(np.arange(30.0))})
    acf = wm.autocorrelation_matrix(df, 3)
    assert acf.shape == (2, 4) and acf.loc["a", 0] == pytest.approx(1)
    p = tmp_path / "x.csv"
    df.to_csv(p, index=False)
    assert wm.load_dataframe(p).shape == df.shape
    with pytest.raises(ValueError):
        wm.load_dataframe(tmp_path / "x.xyz")
