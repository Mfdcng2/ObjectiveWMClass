"""Ensembles of Gaussian Mixture Models (GMMs) and selection of the number of clusters.

* :class:`GMMEnsemble` fits many GMMs that differ only in their random seed, matches their cluster
  numbering to a reference member, and summarises them as a mean membership probability, an
  across-member variance and a most-likely label for every sample.
* :func:`select_n_clusters` picks the number of clusters by voting on the elbows of BIC and AIC curves
  computed with several seeds.
"""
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
    """Draw unique integer seeds, reproducibly.

    Args:
        n (int): Number of seeds.
        random_state (int, optional): Seed of the generator that draws the seeds. The same value always
            gives the same list. None gives a different list each call.
        high (int): Seeds are drawn from [1, ``high``). Defaults to 10,000.

    Returns:
        List[int]: ``n`` distinct seeds.

    Raises:
        ValueError: If ``n`` is larger than the number of available values.
    """
    if n > high - 1:
        raise ValueError(f"Cannot draw {n} unique seeds from [1, {high}).")
    rng = np.random.default_rng(random_state)
    return (rng.choice(np.arange(1, high), size=n, replace=False)).tolist()


def _to_matrix(data: ArrayOrFrame, features: Optional[Sequence[str]]) -> np.ndarray:
    """Convert a DataFrame (selecting ``features``) or an array into a finite 2-D float matrix.

    Raises:
        ValueError: If ``features`` is missing for a DataFrame, the result is not 2-D, or it contains
            NaN or infinite values.
        KeyError: If a feature column is missing.
    """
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
    """Fit one Gaussian Mixture Model and label the data it was fitted on.

    Args:
        seed (int): Random seed for the GMM initialisation.
        n_clusters (int): Number of mixture components.
        X (np.ndarray): Feature matrix of shape (n_samples, n_features).
        **gmm_kwargs: Extra arguments for ``sklearn.mixture.GaussianMixture`` (e.g. ``max_iter``).
            ``covariance_type`` defaults to "full".

    Returns:
        tuple[GaussianMixture, np.ndarray]: The fitted model, and the most likely component of each
        sample as small integers (int8 when ``n_clusters`` <= 127, otherwise int32, to save memory).
    """
    params = dict(covariance_type="full")
    params.update(gmm_kwargs)
    gmm = GaussianMixture(n_components=n_clusters, random_state=seed, **params).fit(X)
    dtype = np.int8 if n_clusters <= 127 else np.int32
    return gmm, gmm.predict(X).astype(dtype)


def align_to_reference(means: np.ndarray, ref_means: np.ndarray, scale: Optional[np.ndarray] = None) -> np.ndarray:
    """Match the clusters of one GMM to those of a reference GMM.

    GMM cluster numbers are arbitrary, so cluster 2 of one fit can correspond to cluster 0 of another.
    The clusters are matched one-to-one by solving an assignment problem (the Hungarian algorithm, via
    ``scipy.optimize.linear_sum_assignment``) that minimises the total Euclidean distance between matched
    cluster means. No two clusters are ever assigned to the same reference cluster.

    Args:
        means (np.ndarray): Cluster means to align, shape (K, n_features).
        ref_means (np.ndarray): Reference cluster means, shape (K, n_features).
        scale (np.ndarray, optional): Per-feature divisor applied to both sets of means before measuring
            distances (e.g. the feature standard deviations), so features in large units do not dominate.

    Returns:
        np.ndarray: Integer array ``mapping`` of length K: cluster ``j`` of this model corresponds to
        reference cluster ``mapping[j]``.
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
    """Membership probabilities of one GMM with columns reordered to the reference cluster numbering."""
    p = gmm.predict_proba(X)
    out = np.zeros_like(p)
    out[:, mapping] = p  # mapping is a permutation, so this is a column reorder
    return out


@dataclass
class EnsembleStats:
    """Summary of the membership probabilities predicted by all ensemble members.

    Attributes:
        mean (np.ndarray): Mean probability that each sample belongs to each cluster, shape
            (n_samples, K). Each row sums to 1.
        var (np.ndarray): Variance of that probability across members, shape (n_samples, K). High values
            mark samples whose cluster membership depends on the random initialisation.
        var_per_cluster (np.ndarray): Mean of ``var`` over all samples, one value per cluster, shape (K,).
    """

    mean: np.ndarray
    var: np.ndarray
    var_per_cluster: np.ndarray


class GMMEnsemble:
    """An ensemble of Gaussian Mixture Models with consistent cluster numbering.

    All members are fitted to the same data with the same number of clusters and differ only in their
    random seed. After fitting, each member's clusters are matched to those of a reference member
    (see :func:`align_to_reference`), so that cluster k means the same water mass in every member. The
    ensemble then provides, for every sample, the mean membership probability across members, its
    variance across members (an uncertainty measure) and the most likely cluster.

    Example:
        >>> ens = GMMEnsemble(n_clusters=6, features=["SA", "CT", "PV"], ensemble_size=100,
        ...                   random_state=0).fit(df)
        >>> df_out = ens.add_to_dataframe(df)   # adds prob_cluster_k, var_per_sample_k and gmm_label

    Args:
        n_clusters (int): Number of clusters (mixture components) in every member.
        features (Sequence[str], optional): Feature columns to use when DataFrames are passed to
            ``fit`` and the prediction methods. Not needed if you pass arrays.
        ensemble_size (int): Number of members. Ignored if ``seeds`` is given. Defaults to 100.
        random_state (int, optional): Seed used to draw the members' seeds with :func:`make_seeds`, which
            makes the whole ensemble reproducible. Ignored if ``seeds`` is given.
        seeds (Sequence[int], optional): Explicit seeds, one per member.
        n_jobs (int): Number of parallel worker processes (joblib); -1 uses all cores. Defaults to -1.
        reference (int): Index of the member whose cluster numbering the others are matched to.
            Defaults to 0.
        match_features (Sequence[int], optional): Indices of the features used to match clusters.
            Defaults to all features.
        standardize_matching (bool): Divide cluster means by the feature standard deviations before
            matching. Defaults to True.
        verbose (bool): Print progress while fitting. Defaults to True.
        **gmm_kwargs: Extra arguments for every ``sklearn.mixture.GaussianMixture`` (e.g.
            ``covariance_type``, ``max_iter``, ``reg_covar``).

    Attributes:
        seeds (List[int]): Seed of each member.
        ensemble_size (int): Number of members.
        models_ (List[GaussianMixture]): Fitted members (available after ``fit``).
        mappings_ (List[np.ndarray]): For each member, the mapping from its cluster numbers to the
            reference numbering (available after ``fit``).
        member_labels_ (np.ndarray): Aligned most-likely cluster of every fitted sample for every member,
            shape (ensemble_size, n_samples) (available after ``fit``).

    Raises:
        ValueError: If ``n_clusters`` < 1 or ``reference`` is not a valid member index.
    """

    def __init__(self, n_clusters: int, features: Optional[Sequence[str]] = None, ensemble_size: int = 100,
                 random_state: Optional[int] = None, seeds: Optional[Sequence[int]] = None,
                 n_jobs: int = -1, reference: int = 0, match_features: Optional[Sequence[int]] = None,
                 standardize_matching: bool = True, verbose: bool = True, **gmm_kwargs):
        """Set up an unfitted ensemble. The arguments are described in the class docstring."""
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
        """Fit all ensemble members in parallel and align their cluster numbering.

        Large feature matrices are memory-mapped to the worker processes automatically by joblib.

        Args:
            data (pd.DataFrame or np.ndarray): Training data. A DataFrame must contain the ``features``
                columns; an array must have shape (n_samples, n_features). NaN and infinite values are
                not allowed.

        Returns:
            GMMEnsemble: The fitted ensemble (``self``), so calls can be chained.

        Raises:
            ValueError: If the features contain NaN or infinite values.
        """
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
        """Raise RuntimeError if ``fit`` has not been called yet."""
        if not hasattr(self, "models_"):
            raise RuntimeError("Call fit() first.")

    # ------------------------------------------------------------------ prediction
    def stats(self, data: ArrayOrFrame, batch_size: int = 4, ddof: int = 0) -> EnsembleStats:
        """Compute the mean and variance of the aligned membership probabilities across members.

        Members are evaluated in parallel batches, and only running sums of the probabilities and their
        squares are kept, so memory use is proportional to n_samples × K whatever the ensemble size.

        Args:
            data (pd.DataFrame or np.ndarray): Samples to evaluate, with the same features (and scaling)
                as the training data.
            batch_size (int): Number of members evaluated in parallel at a time. Defaults to 4.
            ddof (int): Delta degrees of freedom of the variance: 0 for the population variance,
                1 for the sample variance. Defaults to 0.

        Returns:
            EnsembleStats: Mean probabilities, variances, and the mean variance per cluster.

        Raises:
            RuntimeError: If the ensemble has not been fitted.
            ValueError: If ``ddof`` is not smaller than the ensemble size, or the features contain NaN.
        """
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
        """Return the ensemble-mean probability of each sample belonging to each cluster.

        Args:
            data (pd.DataFrame or np.ndarray): Samples to evaluate.
            **kw: Passed to :meth:`stats` (``batch_size``, ``ddof``).

        Returns:
            np.ndarray: Probabilities of shape (n_samples, K); each row sums to 1.
        """
        return self.stats(data, **kw).mean

    def predict(self, data: ArrayOrFrame, **kw) -> np.ndarray:
        """Return the most likely cluster of each sample according to the ensemble-mean probability.

        Args:
            data (pd.DataFrame or np.ndarray): Samples to evaluate.
            **kw: Passed to :meth:`stats` (``batch_size``, ``ddof``).

        Returns:
            np.ndarray: Cluster number (0 to K-1) of each sample.
        """
        return self.predict_proba(data, **kw).argmax(axis=1)

    def add_to_dataframe(self, df: pd.DataFrame, prob_prefix: str = PROB_PREFIX, var_prefix: str = VAR_PREFIX,
                         label_col: str = LABEL_COL, member_label_prefix: Optional[str] = None,
                         **stats_kwargs) -> pd.DataFrame:
        """Return a copy of ``df`` with the ensemble results added as columns.

        Added columns (with the default names):

        * ``prob_cluster_k``: ensemble-mean probability of belonging to cluster k, for k = 0..K-1;
        * ``var_per_sample_k``: variance of that probability across members;
        * ``gmm_label``: most likely cluster.

        Args:
            df (pd.DataFrame): Samples to evaluate; must contain the ``features`` columns.
            prob_prefix (str): Prefix of the probability columns. Defaults to "prob_cluster_".
            var_prefix (str): Prefix of the variance columns. Defaults to "var_per_sample_".
            label_col (str): Name of the label column. Defaults to "gmm_label".
            member_label_prefix (str, optional): If given (e.g. "gmm_label_"), also add one column per
                member with that member's aligned label. Only possible when ``df`` is the data the
                ensemble was fitted on.
            **stats_kwargs: Passed to :meth:`stats` (``batch_size``, ``ddof``).

        Returns:
            pd.DataFrame: Copy of ``df`` with the new columns; the index is preserved.

        Raises:
            ValueError: If member labels are requested for data other than the fitted data.
        """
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
        """Measure how consistently the members label each fitted sample.

        Returns:
            np.ndarray: For each sample the ensemble was fitted on, the fraction of members (between
            1/K and 1) that give it the most common aligned label. 1 means all members agree.

        Raises:
            RuntimeError: If the ensemble has not been fitted.
        """
        self._check_fitted()
        L = self.member_labels_.astype(np.int64)
        counts = np.stack([(L == k).sum(axis=0) for k in range(self.n_clusters)], axis=1)
        return counts.max(axis=1) / self.ensemble_size


def gmm_ensemble(df, n_clusters, features, ensemble_size=100, random_state=None, **kwargs) -> GMMEnsemble:
    """Create and fit a :class:`GMMEnsemble` in one call.

    Args:
        df (pd.DataFrame): Training data containing the ``features`` columns.
        n_clusters (int): Number of clusters.
        features (Sequence[str]): Feature columns.
        ensemble_size (int): Number of members. Defaults to 100.
        random_state (int, optional): Seed that makes the ensemble reproducible.
        **kwargs: Any other :class:`GMMEnsemble` argument (``n_jobs``, ``verbose``, GMM options...).

    Returns:
        GMMEnsemble: The fitted ensemble.
    """
    return GMMEnsemble(n_clusters, features, ensemble_size, random_state, **kwargs).fit(df)


# ====================================================================== cluster-number selection
def elbow_k(ks: Sequence[float], scores: Sequence[float]) -> Optional[int]:
    """Find the elbow of an information-criterion curve (e.g. BIC against number of clusters).

    Both axes are rescaled to [0, 1], first and second derivatives are estimated with
    ``numpy.gradient``, and the curvature |y''| / (1 + y'²)^1.5 is computed. The elbow is the interior
    point with the largest curvature among those where the curve is convex (y'' > 0), i.e. where it
    starts to flatten. The two end points are never chosen.

    Args:
        ks (Sequence[float]): Candidate numbers of clusters, in increasing order.
        scores (Sequence[float]): Criterion value for each candidate.

    Returns:
        int or None: The elbow's number of clusters, or None if there are fewer than three candidates,
        the curve is flat, or no interior point is convex.
    """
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
    """Fit GMMs for every k on one random subsample and return their BIC and AIC values.

    The subsample (at most ``subsample_size`` rows, drawn with ``seed``) is reused for every k.

    Returns:
        tuple[list, list]: BIC values and AIC values, one per entry of ``ks``.
    """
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
    """Result of :func:`select_n_clusters`.

    Attributes:
        ks (List[int]): Candidate numbers of clusters.
        bic (pd.DataFrame): BIC values; one row per seed, one column per k.
        aic (pd.DataFrame): AIC values; same layout as ``bic``.
        elbows (Dict[str, Dict[int, Optional[int]]]): Elbow found on each curve, as
            ``elbows[criterion][seed]`` (None where a curve has no elbow).
        tally (Dict[int, int]): Number of votes for each k.
        best_k (int): Selected number of clusters.
        used_fallback (bool): True if no curve had an elbow, so the per-seed BIC minima voted instead.
    """

    ks: List[int]
    bic: pd.DataFrame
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
    """Choose the number of GMM clusters by voting on the elbows of BIC and AIC curves.

    For each seed, a random subsample of the data is drawn and a GMM is fitted for every candidate k,
    giving one BIC curve and one AIC curve per seed. The elbow of each curve (:func:`elbow_k`) counts as
    one vote, and the k with most votes is selected; ties go to the smaller k. If no curve has an elbow,
    each seed's BIC minimum votes instead.

    Args:
        data (pd.DataFrame or np.ndarray): Training data.
        features (Sequence[str], optional): Feature columns; required when ``data`` is a DataFrame.
        k_range (int, tuple or Sequence[int]): Candidate numbers of clusters. An int K means 2..K; a
            two-element tuple (lo, hi) means lo..hi inclusive; any other sequence is used as given.
            At least three candidates are needed. Defaults to 10 (i.e. 2..10).
        seeds (int or Sequence[int]): Seeds to use, or the number of seeds to draw with
            :func:`make_seeds`. Defaults to 10.
        subsample_size (int): Maximum number of rows each seed fits on. Defaults to 500,000.
        criteria (Iterable[str]): Which criteria vote: any of "bic" and "aic". Defaults to both.
        random_state (int, optional): Seed used to draw the seeds when ``seeds`` is an int.
        n_jobs (int): Number of parallel worker processes; -1 uses all cores. Defaults to -1.
        verbose (bool): Print progress and the vote tally. Defaults to True.
        **gmm_kwargs: Extra arguments for ``sklearn.mixture.GaussianMixture``. Defaults used here:
            ``covariance_type="full"``, ``max_iter=10000``, ``n_init=1``.

    Returns:
        ClusterSelection: The BIC/AIC tables, elbows, vote tally and selected k.

    Raises:
        ValueError: If fewer than three candidates are given, ``criteria`` is invalid, or the features
            contain NaN.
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
