"""Ensembles of Gaussian Mixture Models with label alignment, and cluster-number selection."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import linear_sum_assignment
from sklearn.mixture import GaussianMixture

from .config import LABEL_COL, PROB_PREFIX, VAR_PREFIX, require_columns

ArrayOrFrame = Union[np.ndarray, pd.DataFrame]


def make_seeds(n: int, random_state: Optional[int] = None, high: int = 10_000) -> List[int]:
    """``n`` unique integer seeds in [1, high), reproducible for a given ``random_state``."""
    if n > high - 1:
        raise ValueError(f"Cannot draw {n} unique seeds from [1, {high}).")
    rng = np.random.default_rng(random_state)
    return (rng.choice(np.arange(1, high), size=n, replace=False)).tolist()


def _to_matrix(data: ArrayOrFrame, features: Optional[Sequence[str]]) -> np.ndarray:
    if isinstance(data, pd.DataFrame):
        if features is None:
            raise ValueError("`features` is required when passing a DataFrame.")
        require_columns(data, features)
        X = data[list(features)].to_numpy(dtype=float)
    else:
        X = np.asarray(data, dtype=float)
    if X.ndim != 2:
        raise ValueError("Feature matrix must be 2-D.")
    if not np.isfinite(X).all():
        raise ValueError("Feature matrix contains NaN/inf; drop or impute them first.")
    return X


def fit_member(seed: int, n_clusters: int, X: np.ndarray, **gmm_kwargs):
    """Fit one GMM; returns (model, int labels). int8 only when K fits, unlike the original."""
    params = dict(covariance_type="full")
    params.update(gmm_kwargs)
    gmm = GaussianMixture(n_components=n_clusters, random_state=seed, **params).fit(X)
    dtype = np.int8 if n_clusters <= 127 else np.int32
    return gmm, gmm.predict(X).astype(dtype)


def align_to_reference(means: np.ndarray, ref_means: np.ndarray, scale: Optional[np.ndarray] = None) -> np.ndarray:
    """One-to-one mapping member-cluster j -> reference cluster via the Hungarian algorithm on
    (optionally scaled) Euclidean distances between cluster means.

    The original code used greedy nearest-neighbour on the first two features only, which
    could send two member clusters to the same reference cluster.
    """
    a, b = np.asarray(means, float), np.asarray(ref_means, float)
    if scale is not None:
        a, b = a / scale, b / scale
    cost = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    rows, cols = linear_sum_assignment(cost)
    mapping = np.empty(len(a), dtype=int)
    mapping[rows] = cols
    return mapping


def _aligned_proba(gmm: GaussianMixture, mapping: np.ndarray, X: np.ndarray) -> np.ndarray:
    p = gmm.predict_proba(X)
    out = np.zeros_like(p)
    out[:, mapping] = p  # mapping is a permutation, so this is a column reorder
    return out


@dataclass
class EnsembleStats:
    mean: np.ndarray            # (n_samples, K) mean aligned membership probability
    var: np.ndarray             # (n_samples, K) across-member variance
    var_per_cluster: np.ndarray  # (K,) mean of ``var`` over samples


class GMMEnsemble:
    """Fit ``ensemble_size`` GMMs from different seeds and align their labels.

    Example
    -------
    >>> ens = GMMEnsemble(n_clusters=6, features=[...], ensemble_size=100, random_state=0).fit(df)
    >>> df_out = ens.add_to_dataframe(df)        # prob_cluster_k, var_per_sample_k, gmm_label
    """

    def __init__(self, n_clusters: int, features: Optional[Sequence[str]] = None, ensemble_size: int = 100,
                 random_state: Optional[int] = None, seeds: Optional[Sequence[int]] = None,
                 n_jobs: int = -1, reference: int = 0, match_features: Optional[Sequence[int]] = None,
                 standardize_matching: bool = True, verbose: bool = True, **gmm_kwargs):
        if n_clusters < 1:
            raise ValueError("n_clusters must be >= 1")
        self.n_clusters = int(n_clusters)
        self.features = list(features) if features is not None else None
        self.seeds = list(seeds) if seeds is not None else make_seeds(ensemble_size, random_state)
        self.ensemble_size = len(self.seeds)
        if not 0 <= reference < self.ensemble_size:
            raise ValueError("reference must index an ensemble member")
        self.n_jobs, self.reference, self.verbose = n_jobs, reference, verbose
        self.match_features = match_features
        self.standardize_matching = standardize_matching
        self.gmm_kwargs = gmm_kwargs

    # ------------------------------------------------------------------ fitting
    def fit(self, data: ArrayOrFrame) -> "GMMEnsemble":
        X = _to_matrix(data, self.features)
        if self.verbose:
            print(f"Fitting {self.ensemble_size} members on {X.shape} at K={self.n_clusters}")
        # joblib memory-maps large arrays to workers automatically, so no manual temp file is needed.
        fitted = Parallel(n_jobs=self.n_jobs, backend="loky", verbose=5 if self.verbose else 0)(
            delayed(fit_member)(s, self.n_clusters, X, **self.gmm_kwargs) for s in self.seeds)
        self.models_ = [g for g, _ in fitted]
        raw_labels = [lab for _, lab in fitted]

        idx = slice(None) if self.match_features is None else list(self.match_features)
        scale = X.std(axis=0)[idx] if self.standardize_matching else None
        if scale is not None:
            scale = np.where(scale > 0, scale, 1.0)
        ref = self.models_[self.reference].means_[:, idx]
        self.mappings_ = [align_to_reference(m.means_[:, idx], ref, scale) for m in self.models_]
        self.member_labels_ = np.stack([mp[lab] for mp, lab in zip(self.mappings_, raw_labels)])
        return self

    def _check_fitted(self):
        if not hasattr(self, "models_"):
            raise RuntimeError("Call fit() first.")

    # ------------------------------------------------------------------ prediction
    def stats(self, data: ArrayOrFrame, batch_size: int = 4, ddof: int = 0) -> EnsembleStats:
        """Mean and variance of aligned membership probabilities, streamed over members
        (memory O(n_samples*K), independent of ensemble size). One pass gives both, whereas the
        original ``gmm_probs`` and ``gmm_vars`` each predicted with every member separately."""
        self._check_fitted()
        X = _to_matrix(data, self.features)
        n_members = self.ensemble_size
        if ddof >= n_members:
            raise ValueError("ddof must be smaller than the ensemble size")
        s1 = np.zeros((len(X), self.n_clusters))
        s2 = np.zeros_like(s1)
        for start in range(0, n_members, batch_size):
            batch = range(start, min(start + batch_size, n_members))
            res = Parallel(n_jobs=min(len(batch), self.n_jobs if self.n_jobs > 0 else len(batch)), backend="loky")(
                delayed(_aligned_proba)(self.models_[i], self.mappings_[i], X) for i in batch)
            arr = np.asarray(res)
            s1 += arr.sum(axis=0)
            s2 += (arr ** 2).sum(axis=0)
        mean = s1 / n_members
        var = np.clip(s2 / n_members - mean ** 2, 0, None)
        if ddof:
            var *= n_members / (n_members - ddof)
        return EnsembleStats(mean, var, var.mean(axis=0))

    def predict_proba(self, data: ArrayOrFrame, **kw) -> np.ndarray:
        return self.stats(data, **kw).mean

    def predict(self, data: ArrayOrFrame, **kw) -> np.ndarray:
        return self.predict_proba(data, **kw).argmax(axis=1)

    def add_to_dataframe(self, df: pd.DataFrame, prob_prefix: str = PROB_PREFIX, var_prefix: str = VAR_PREFIX,
                         label_col: str = LABEL_COL, member_label_prefix: Optional[str] = None,
                         **stats_kwargs) -> pd.DataFrame:
        """Return a copy of ``df`` with ensemble probabilities, variances and a hard label.

        ``member_label_prefix='gmm_label_'`` additionally writes one aligned label column per
        member (only valid when ``df`` is the data the ensemble was fitted on)."""
        st = self.stats(df, **stats_kwargs)
        new = {f"{prob_prefix}{k}": st.mean[:, k] for k in range(self.n_clusters)}
        new.update({f"{var_prefix}{k}": st.var[:, k] for k in range(self.n_clusters)})
        new[label_col] = st.mean.argmax(axis=1)
        if member_label_prefix is not None:
            if self.member_labels_.shape[1] != len(df):
                raise ValueError("Member labels exist only for the fitted data; lengths differ.")
            new.update({f"{member_label_prefix}{i}": self.member_labels_[i] for i in range(self.ensemble_size)})
        return pd.concat([df.reset_index(drop=True), pd.DataFrame(new)], axis=1).set_axis(df.index)

    def label_agreement(self) -> np.ndarray:
        """Per-sample fraction of members agreeing with the majority aligned label."""
        self._check_fitted()
        L = self.member_labels_.astype(np.int64)
        counts = np.stack([(L == k).sum(axis=0) for k in range(self.n_clusters)], axis=1)
        return counts.max(axis=1) / self.ensemble_size


def gmm_ensemble(df, n_clusters, features, ensemble_size=100, random_state=None, **kwargs) -> GMMEnsemble:
    """Functional shortcut kept for familiarity; returns a fitted :class:`GMMEnsemble`."""
    return GMMEnsemble(n_clusters, features, ensemble_size, random_state, **kwargs).fit(df)


# ====================================================================== cluster-number selection
def elbow_k(ks: Sequence[float], scores: Sequence[float]) -> Optional[int]:
    """Max-curvature elbow of an information-criterion curve; None if no convex interior point."""
    ks = np.asarray(ks, float)
    y = np.asarray(scores, float)
    if len(ks) < 3 or y.max() == y.min():
        return None
    x = (ks - ks.min()) / (ks.max() - ks.min())
    yn = (y - y.min()) / (y.max() - y.min())
    d1 = np.gradient(yn, x)
    d2 = np.gradient(d1, x)
    curv = np.abs(d2) / (1 + d1 ** 2) ** 1.5
    interior = np.arange(1, len(ks) - 1)
    valid = interior[d2[interior] > 0]
    return None if valid.size == 0 else int(ks[valid[np.argmax(curv[valid])]])


def _fit_seed_scores(seed, ks, subsample_size, X, gmm_kwargs):
    rng = np.random.default_rng(seed)
    size = min(subsample_size, len(X))
    Xs = np.asarray(X[np.sort(rng.choice(len(X), size=size, replace=False))])
    bic, aic = [], []
    for k in ks:
        params = dict(covariance_type="full", max_iter=10_000, n_init=1)
        params.update(gmm_kwargs)
        g = GaussianMixture(n_components=k, random_state=seed, **params).fit(Xs)
        bic.append(g.bic(Xs))
        aic.append(g.aic(Xs))
    return bic, aic


@dataclass
class ClusterSelection:
    ks: List[int]
    bic: pd.DataFrame   # rows = seeds, columns = k
    aic: pd.DataFrame
    elbows: Dict[str, Dict[int, Optional[int]]]
    tally: Dict[int, int]
    best_k: int
    used_fallback: bool = False


def select_n_clusters(data: ArrayOrFrame, features: Optional[Sequence[str]] = None,
                      k_range: Union[int, Sequence[int]] = 10, seeds: Union[int, Sequence[int]] = 10,
                      subsample_size: int = 500_000, criteria: Iterable[str] = ("bic", "aic"),
                      random_state: Optional[int] = None, n_jobs: int = -1, verbose: bool = True,
                      **gmm_kwargs) -> ClusterSelection:
    """BIC/AIC elbow voting over several seeds.

    ``k_range``: int K -> 2..K; (lo, hi) tuple -> lo..hi inclusive; any other sequence is used as-is.
    ``seeds``: list of seeds, or an int number of seeds generated from ``random_state``.
    Each seed fits on its own random subsample of at most ``subsample_size`` rows. Every valid
    elbow is one vote; ties go to the smaller k. If no curve has an elbow, the per-seed BIC
    minima vote instead (``used_fallback=True``).
    """
    if isinstance(k_range, (int, np.integer)):
        ks = list(range(2, int(k_range) + 1))
    elif isinstance(k_range, tuple) and len(k_range) == 2:
        ks = list(range(k_range[0], k_range[1] + 1))
    else:
        ks = sorted(int(k) for k in k_range)
    if len(ks) < 3:
        raise ValueError("Need at least 3 candidate cluster numbers to locate an elbow.")
    criteria = tuple(c.lower() for c in criteria)
    if not set(criteria) <= {"bic", "aic"} or not criteria:
        raise ValueError("criteria must be a non-empty subset of ('bic', 'aic')")
    seeds = make_seeds(seeds, random_state) if isinstance(seeds, (int, np.integer)) else list(seeds)

    X = _to_matrix(data, features)
    if verbose:
        print(f"Fitting {len(seeds) * len(ks)} GMMs ({len(seeds)} seeds x {len(ks)} k) on {X.shape}")
    res = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_fit_seed_scores)(s, ks, subsample_size, X, gmm_kwargs) for s in seeds)
    bic = pd.DataFrame([r[0] for r in res], index=pd.Index(seeds, name="seed"), columns=ks)
    aic = pd.DataFrame([r[1] for r in res], index=pd.Index(seeds, name="seed"), columns=ks)

    tables = {"bic": bic, "aic": aic}
    elbows = {c: {s: elbow_k(ks, tables[c].loc[s]) for s in seeds} for c in criteria}
    votes = [k for c in criteria for k in elbows[c].values() if k is not None]
    fallback = not votes
    if fallback:
        votes = [int(bic.loc[s].idxmin()) for s in seeds]
    tally = Counter(votes)
    top = max(tally.values())
    best = min(k for k, v in tally.items() if v == top)
    if verbose:
        print(f"Votes: {dict(sorted(tally.items()))} -> k = {best}" + (" (BIC-minimum fallback)" if fallback else ""))
    return ClusterSelection(ks, bic, aic, elbows, dict(sorted(tally.items())), best, fallback)
