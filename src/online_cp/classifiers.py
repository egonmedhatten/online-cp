r"""Online conformal classifiers.

Conformal classifiers output, for each test object, a *prediction set* of labels
rather than a single point prediction. Given a *nonconformity measure* $A$ that
scores how unusual a candidate labelled example looks, the predictor includes
every label whose conformal p-value exceeds the significance level $\epsilon$.
Under exchangeability the set is *valid*,

$$
\mathbb{P}\bigl(y_n \in \Gamma^\epsilon(x_n)\bigr) \geq 1 - \epsilon ,
$$

and in the online setting the long-run error rate converges to $\epsilon$
([ALRW2 Ch.2–3]).

The classifiers differ in the underlying model and nonconformity measure:

- :class:`ConformalNearestNeighboursClassifier` — NCM is the ratio of the
  ($k$ nearest) same-class distance to the nearest different-class distance.
- :class:`ConformalSupportVectorMachine` — NCM is the SVM signed margin
  (default) or the Lagrange multiplier $\alpha_i$ ([ALRW2 Ch.3]); multiclass
  via one-vs-rest.

References
----------
[ALRW2] Vovk, Gammerman & Shafer, *Algorithmic Learning in a Random World*,
2nd ed., Springer, 2022.
"""

from __future__ import annotations

import copy
import time
import warnings
from typing import Any

import numpy as np
from joblib import Parallel, delayed
from numpy.typing import NDArray
from scipy.spatial.distance import cdist, pdist, squareform

try:
    from ._serialization import SerializableMixin
except ImportError:
    from _serialization import SerializableMixin

try:
    from ._pruning import _evict_distance_matrix, _evict_masked_distance, _make_strategy_buffer
except ImportError:
    from _pruning import _evict_distance_matrix, _evict_masked_distance, _make_strategy_buffer

# Numba is optional — provides ~10x speedup for the SMO solver
try:
    from numba import njit

    HAS_NUMBA = True
except ImportError:

    def njit(*args, **kwargs):
        """No-op decorator when numba is not installed."""
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

    HAS_NUMBA = False

from online_cp.mondrian._inspection import _MondrianClassifierInspection
from online_cp.mondrian.tree import (
    MondrianTree,
    _assign_counts,
    _build_tree_summary,
    _collect_leaves,
    _find_leaf,
    _resolve_lifetime,
    _summarize_tree,
)
from online_cp.prediction_set import (
    DiscretePredictionSet,
    MultiLevelPredictionSet,
)

__all__ = [
    "ConformalNearestNeighboursClassifier",
    "ConformalSupportVectorMachine",
    "ConformalLogisticRegression",
    "ConformalPredictionSet",  # deprecated (use DiscretePredictionSet)
    "MultiLevelPredictionSet",
    "ConformalMondrianTreeClassifier",
    "ConformalMondrianForestClassifier",
]

default_epsilon = 0.1


def _deprecation_msg(old: str, new: str) -> None:
    warnings.warn(
        f"`{old}` is deprecated and will be removed in a future release. "
        f"Use `{new}` from `online_cp.prediction_set` instead.",
        DeprecationWarning,
        stacklevel=2,
    )


class ConformalPredictionSet(DiscretePredictionSet):
    """Deprecated. Use :class:`DiscretePredictionSet` instead.

    The old classifier prediction set is now the
    :class:`online_cp.prediction_set.DiscretePredictionSet` class. This name
    is kept for backward compatibility and emits a :class:`DeprecationWarning`
    on construction.
    """

    def __init__(self, Gamma: NDArray[Any], epsilon: float) -> None:
        _deprecation_msg("ConformalPredictionSet", "DiscretePredictionSet")
        super().__init__(Gamma, epsilon)


# ``MultiLevelPredictionSet`` is already the new, canonical name imported from
# ``online_cp.prediction_set`` and re-exported here. The old classifier and
# regressor multi-level classes have been unified into this single class.


class ConformalClassifier(SerializableMixin):
    """Base class for online conformal classifiers.

    Provides shared methods for computing p-values and constructing prediction sets.
    """

    _SAVE_PARAMS: tuple = ("epsilon",)
    _SAVE_STATE: tuple = ()

    def __init__(self, epsilon: float | NDArray[np.floating[Any]] = default_epsilon) -> None:
        self.epsilon = epsilon

    @staticmethod
    def _compute_p_value(Alpha, tau=1, score_type="nonconformity", return_string=False):
        """
        Assumes that the (non) conformity scores are organised so that the
        test example is the last element.
        If tau is not provided, the non-smoothed p-value is computed.
        """
        alpha_n = Alpha[-1]
        if score_type == "nonconformity":
            gt = np.sum(Alpha > alpha_n)
            eq = np.sum(Alpha == alpha_n)
            p = (gt + tau * eq) / Alpha.shape[0]
            string = f"({gt} + {eq}*tau)/{Alpha.shape[0]}"

        elif score_type == "conformity":
            lt = np.sum(Alpha < alpha_n)
            eq = np.sum(Alpha == alpha_n)
            p = (lt + tau * eq) / Alpha.shape[0]
            string = f"({lt} + {eq}*tau)/{Alpha.shape[0]}"

        else:
            raise ValueError(f"score_type must be 'nonconformity' or 'conformity', got '{score_type}'")

        if return_string:
            return float(p), string
        else:
            return float(p)

    def _compute_Gamma(self, p_values, epsilon):
        if hasattr(epsilon, "__iter__"):
            predictions = {}
            for eps in epsilon:
                Gamma = []
                for y in self.label_space:
                    if p_values[y] > eps:
                        Gamma.append(y)
                predictions[eps] = DiscretePredictionSet(np.array(Gamma), eps)
            return MultiLevelPredictionSet(predictions)
        Gamma = []
        for y in self.label_space:
            if p_values[y] > epsilon:
                Gamma.append(y)
        return DiscretePredictionSet(np.array(Gamma), epsilon)

    def predict_batch(
        self,
        X: NDArray,
        epsilon: float | NDArray[np.floating[Any]] = default_epsilon,
        **kwargs: Any,
    ) -> list:
        r"""Predict a batch of test objects.

        Default implementation: call :meth:`predict` once per row of ``X``. The
        result ``i`` is **bit-identical** to ``predict(X[i], epsilon=epsilon,
        **kwargs)`` by construction. Subclasses that can vectorise the
        nonconformity computation override this to be faster while still
        returning the same values.

        Parameters
        ----------
        X : ndarray, shape (m, d)
            ``m`` test objects, one per row.
        epsilon : float or array-like
            Significance level (or levels). Passed through to :meth:`predict`.
        **kwargs
            Forwarded to :meth:`predict`.

        Returns
        -------
        list
            A list of ``m`` prediction sets, ``results[i] == predict(X[i], ...)``.
        """
        X = np.atleast_2d(np.asarray(X))
        return [self.predict(x, epsilon=epsilon, **kwargs) for x in X]


class ConformalNearestNeighboursClassifier(ConformalClassifier):
    r"""Conformal $k$-nearest-neighbours classifier ([ALRW2 §2.3]).

    The nonconformity measure of a labelled example is the ratio

    $$
    A\bigl(x, y\bigr) =
        \frac{\text{distance to the } k \text{ nearest same-class objects}}
             {\text{distance to the } k \text{ nearest different-class objects}},
    $$

    aggregated by mean or median. An example is *nonconforming* (large score)
    when it sits far from its own class but close to another — exactly the
    1-NN measure of [ALRW2 §2.3] generalised to $k$ neighbours. Under
    exchangeability the prediction sets are valid at every $\epsilon$.

    >>> cp = ConformalNearestNeighboursClassifier(k=1, label_space=[-1, 1], rnd_state=1337, epsilon=0.1)
    >>> Gamma, p_values = cp.predict(3, return_p_values=True)
    >>> Gamma  # predict both labels, as this is the first
    array([-1,  1])
    >>> tuple(round(p_values[i], 4) for i in (-1, 1))
    (0.8781, 0.8781)

    >>> cp.learn_one(np.int64(3), 1)

    >>> Gamma, p_values = cp.predict(-2, return_p_values=True)
    >>> Gamma  # predict both labels, as this is the first
    array([-1,  1])
    >>> tuple(round(p_values[i], 4) for i in (-1, 1))
    (0.1855, 0.1855)
    """

    _SAVE_PARAMS: tuple = (
        "k",
        "label_space",
        "distance",
        "distance_func",
        "aggregation",
        "verbose",
        "rnd_state",
        "n_jobs",
        "epsilon",
        "pruning",
        "budget",
    )
    _SAVE_STATE: tuple = (
        "X",
        "y",
        "D",
        "_label_indices",
        "_label_space_fixed",
        "label_space",
        "_reservoir_n_seen",
    )
    _SAVE_CALLABLES: tuple = ("distance_func",)
    _PARAM_MAP: dict = {"distance_func": "_distance_func_arg"}

    def __init__(
        self,
        k=1,
        label_space=None,
        distance="euclidean",
        distance_func=None,
        aggregation="mean",
        verbose=0,
        rnd_state=None,
        n_jobs=None,
        epsilon=default_epsilon,
        pruning: str | None = None,
        budget: int | None = None,
    ):
        """Create a conformal nearest-neighbours classifier.

        Parameters
        ----------
        k : int, default 1
            Number of nearest neighbours used in the nonconformity ratio.
        label_space : array-like or None, default None
            The set of possible labels. If None, it is inferred (and grows)
            from the data seen so far.
        distance : str, default "euclidean"
            Distance metric passed to ``scipy.spatial.distance``.
        distance_func : callable, optional
            Custom distance ``(X, y=None) -> ndarray``. If given, ``distance``
            is ignored.
        aggregation : {"mean", "median"}, default "mean"
            How to aggregate the k nearest same/different-class distances.
        verbose : int, default 0
            Verbosity level.
        rnd_state : int, np.random.Generator, or None, default None
            Seed or Generator for the smoothing-variable generator.
        n_jobs : int or None, default None
            Number of parallel jobs for per-label p-value computation in
            :meth:`predict`.
        epsilon : float, default 0.1
            Default significance level.
        pruning : {'reservoir', 'window'} or PruningStrategy or None, default None
            Stream-pruning strategy that bounds the retained training bag.
            Only **strictly-valid** (data-blind) strategies are accepted, so the
            exact finite-sample coverage guarantee is preserved unchanged:
            ``'reservoir'`` keeps a uniform random sample of ``budget`` examples;
            ``'window'`` keeps the most recent ``budget`` examples (FIFO). The
            window is less robust than the reservoir on drifting / non-i.i.d.
            streams but is trivial to maintain. A custom ``PruningStrategy``
            (or an object exposing ``decide(n_seen)``) is accepted if it is
            data-blind, per :func:`online_cp.validate_strategy`. Model-state /
            value-dependent selectors break exchangeability and are rejected.
            ``None`` (default) keeps every example. See :mod:`online_cp._pruning`.
        budget : int or None, default None
            Retained-bag size for reservoir pruning. Must be set together with
            ``pruning='reservoir'``. With ``budget >= n`` seen, behaviour is
            identical to no pruning (exact, not just close).
        """
        super().__init__(epsilon=epsilon)
        self._label_space_fixed = label_space is not None
        self.label_space = np.asarray(label_space) if label_space is not None else None

        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        self.k = k

        if aggregation not in ("mean", "median"):
            raise ValueError(f"aggregation must be 'mean' or 'median', got '{aggregation}'")
        self.aggregation = aggregation

        self.distance = distance
        if distance_func is None:
            self.distance_func = self._standard_distance_func
        else:
            self.distance_func = distance_func
            self.distance = "custom"

        self.y = np.empty(0)
        self.X = None
        self._D_cache = None
        self._label_indices = {}

        # --- Test-free per-point score cache (Section 7.5 speedup) ---
        # same_d[i] / diff_d[i] : aggregated k-nearest same-label / different-label
        #   distances of point i *excluding the test point* (used to form
        #   alpha[i] = same_d[i] / diff_d[i]).
        # same_kth[i] / diff_kth[i] : the k-th (or last) such distance, used to
        #   detect which training points are semi-neighbours of the test point.
        # same_count[i] / diff_count[i] : number of available same/diff neighbours
        #   (to handle the warm-up regime n < k+1 where every point is a
        #   semi-neighbour).
        # _alpha[i] : same_d[i] / diff_d[i] (the per-point score, test-free).
        self._same_d = None
        self._diff_d = None
        self._same_kth = None
        self._diff_kth = None
        self._same_count = None
        self._diff_count = None
        self._alpha = None

        self.verbose = verbose
        self.rnd_state = rnd_state
        self._distance_func_arg = distance_func
        if isinstance(rnd_state, np.random.Generator):
            self.rnd_gen = rnd_state
        else:
            self.rnd_gen = np.random.default_rng(rnd_state)

        self.n_jobs = n_jobs

        # --- Pruning (budget-bounded stream) ---
        self.pruning = pruning
        self.budget = budget
        if pruning is not None:
            # Enforce the data-blind (strictly-valid) contract at the boundary.
            from ._pruning import validate_strategy
            validate_strategy(pruning)
            if budget is None:
                raise ValueError(f"pruning={pruning!r} requires a positive integer budget")
        self._reservoir = (
            _make_strategy_buffer(pruning, int(budget), self.rnd_gen)
            if pruning is not None
            else None
        )
        self._reservoir_n_seen = 0

    def _standard_distance_func(self, X, y=None):
        """
        By default we use scipy to compute distances
        """
        X = np.atleast_2d(X)
        if y is None:
            dists = squareform(pdist(X, metric=self.distance))
        else:
            y = np.atleast_2d(y)
            dists = cdist(X, y, metric=self.distance)
        return dists

    @property
    def D(self):
        """
        n x n pairwise distance matrix, cached lazily (Section 7.5 speedup).

        Built on first access (typically during ``predict``); kept valid across
        streaming ``learn_one`` calls because the matrix is only used read-only
        there to refresh the semi-neighbour scores.
        """
        if self._D_cache is None:
            if self.X is None:
                self._D_cache = np.empty((0, 0))
            else:
                self._D_cache = self.distance_func(self.X)
        return self._D_cache

    @D.setter
    def D(self, value):
        """Set the distance-matrix cache (used by :meth:`_set_state` on load)."""
        self._D_cache = value

    def _ensure_D(self):
        """Materialise ``self.D`` if not already cached."""
        _ = self.D

    def _ensure_cache(self):
        """Build the per-point score cache if it has not been populated yet.

        The cache is derived state (not persisted) and is (re)built lazily
        after a :meth:`load` (where only ``D`` and the label index are
        restored) or before the first prediction on a fresh model.
        """
        if self.X is not None and self.X.shape[0] > 0:
            if self._alpha is None or self._alpha.shape[0] != self.X.shape[0]:
                self._find_nearest_distances(
                    D=self._D_cache if self._D_cache is not None else self.D,
                    label_indices=self._label_indices,
                    update_cache=True,
                )

    def learn_initial_training_set(self, X, y):
        """Batch-learn an initial training set.

        Stores the objects/labels, precomputes the pairwise distance matrix,
        and indexes examples by label. Updates the inferred label space unless
        a fixed ``label_space`` was supplied.

        Parameters
        ----------
        X : ndarray of shape (n, d)
            Training objects.
        y : ndarray of shape (n,)
            Training labels.
        """
        if X.shape[0] > 0:
            self.X = X
            self.y = y
            self._D_cache = self.distance_func(X)
            self._label_indices = self._build_label_indices(y)
            if self._label_space_fixed:
                unknown = set(np.unique(y)) - set(self.label_space)
                if unknown:
                    raise ValueError(
                        f"Labels {sorted(unknown)} not in declared label_space {self.label_space.tolist()}"
                    )
            elif self.label_space is None:
                self.label_space = np.unique(y)
            else:
                self.label_space = np.sort(np.unique(np.concatenate([self.label_space, np.unique(y)])))
            # Reservoir pruning: seed the reservoir from a uniform random subset
            # of the initial bag (valid when the bag is a sample of the stream).
            if self._reservoir is not None:
                n = self.X.shape[0]
                self._reservoir_n_seen = n
                if n > self.budget:
                    if self.pruning == "reservoir":
                        keep = np.sort(self.rnd_gen.choice(n, size=self.budget, replace=False))
                    else:  # window: keep the most recent `budget` examples
                        keep = np.arange(n - self.budget, n)
                    self.X = self.X[keep]
                    self.y = self.y[keep]
                    self._D_cache = _evict_masked_distance(self._D_cache, keep)
                    self._label_indices = self._build_label_indices(self.y)

        # Section 7.5: build the per-point score cache for the initial bag. The
        # initial bag is set from scratch (and may be pruned), so invalidate any
        # prior cache first; _refresh_cache then rebuilds it from the current D.
        self._alpha = None
        self._refresh_cache()

    @staticmethod
    def update_distance_matrix(D, d):
        d = np.asarray(d).reshape(-1)
        n = D.shape[0]
        D_new = np.empty((n + 1, n + 1), dtype=np.result_type(D.dtype, d.dtype))
        D_new[:n, :n] = D
        D_new[:n, n] = d
        D_new[n, :n] = d
        D_new[n, n] = 0
        return D_new

    @staticmethod
    def _build_label_indices(y):
        return {label: np.flatnonzero(y == label) for label in np.unique(y)}

    @staticmethod
    def _extend_label_indices(label_indices, label, new_index):
        extended = label_indices.copy()
        if label in extended:
            extended[label] = np.concatenate((extended[label], np.array([new_index], dtype=int)))
        else:
            extended[label] = np.array([new_index], dtype=int)
        return extended

    def _find_nearest_distances(self, D=None, y=None, label_indices=None, update_cache=False):
        """Vectorized nearest same/different class distances for any k.

        Aggregates the k nearest distances using self.aggregation ('mean' or 'median').
        This extends the 1-NN nonconformity measure of ALRW2 §2.3 to k-NN.

        Parameters
        ----------
        D : ndarray of shape (n, n), optional
            Distance matrix. If None, the cached ``self.D`` is used.
        y : array-like, optional
            Labels. Only used if ``label_indices`` is also None.
        label_indices : dict, optional
            Mapping of label -> index array. If None, built from ``y`` (or
            ``self.y`` if ``y`` is None).
        update_cache : bool, default False
            Store the per-point score cache (same/diff distances, k-th
            distances, neighbour counts, and the alpha values) as a side
            effect. This should only be ``True`` when ``D`` is the *test-free*
            n x n matrix and ``label_indices`` is the training label index;
            passing an augmented (n+1)-row matrix would silently corrupt the
            cache with an extra row.
        """
        if D is None:
            D = self.D
        if label_indices is None:
            if y is None:
                y = self.y
            if y is None or len(y) == 0:
                raise ValueError("Either y or label_indices must be provided")
            label_indices = self._build_label_indices(y)

        n = D.shape[0]
        k = self.k
        agg_func = np.mean if self.aggregation == "mean" else np.median
        same_label_distances = np.full(n, np.inf)
        different_label_distances = np.full(n, np.inf)
        same_kth = np.full(n, np.inf)
        diff_kth = np.full(n, np.inf)
        same_count = np.zeros(n, dtype=int)
        diff_count = np.zeros(n, dtype=int)

        all_idx = np.arange(n)
        for idx in label_indices.values():
            not_mask = np.ones(n, dtype=bool)
            not_mask[idx] = False
            not_idx = all_idx[not_mask]

            # Same-class: for points of this label, k nearest same-label neighbors
            if len(idx) > 1:
                D_sub = D[np.ix_(idx, idx)].copy()
                np.fill_diagonal(D_sub, np.inf)
                m = len(idx) - 1  # available neighbors (excluding self)
                same_count[idx] = m
                if m >= k:
                    k_smallest = np.partition(D_sub, k - 1, axis=1)[:, :k]
                    same_label_distances[idx] = agg_func(k_smallest, axis=1)
                    same_kth[idx] = np.sort(k_smallest, axis=1)[:, k - 1]
                else:
                    # Fewer than k same-class neighbors: use all available
                    sorted_all = np.sort(D_sub, axis=1)
                    same_label_distances[idx] = agg_func(sorted_all[:, :m], axis=1)
                    same_kth[idx] = sorted_all[:, m - 1]

            # Different-class: for points OF this label, k nearest among all other labels
            if len(idx) > 0 and len(not_idx) > 0:
                D_sub = D[np.ix_(idx, not_idx)]
                diff_count[idx] = len(not_idx)
                if len(not_idx) >= k:
                    k_smallest = np.partition(D_sub, k - 1, axis=1)[:, :k]
                    different_label_distances[idx] = agg_func(k_smallest, axis=1)
                    diff_kth[idx] = np.sort(k_smallest, axis=1)[:, k - 1]
                else:
                    sorted_all = np.sort(D_sub, axis=1)
                    different_label_distances[idx] = agg_func(D_sub, axis=1)
                    diff_kth[idx] = sorted_all[:, len(not_idx) - 1]

        if update_cache:
            self._same_d = same_label_distances
            self._diff_d = different_label_distances
            self._same_kth = same_kth
            self._diff_kth = diff_kth
            self._same_count = same_count
            self._diff_count = diff_count
            # A zero different-label distance (a duplicate example / a label with
            # no distinct neighbours) legitimately yields +inf; nan_to_num maps
            # the resulting NaN to inf. Suppress the expected divide warning.
            with np.errstate(divide="ignore", invalid="ignore"):
                self._alpha = np.nan_to_num(np.divide(
                    same_label_distances, different_label_distances,
                    out=np.full(n, np.inf), where=different_label_distances != 0,
                ), nan=np.inf)

        return same_label_distances, different_label_distances

    def _augmented_alpha(self, d: NDArray[np.floating[Any]], l: Any) -> NDArray[np.floating[Any]]:
        """Per-point alpha vector for hypothesised label ``l`` (Section 7.5).

        Combines the test-free per-point cache with the single distance row ``d``
        from the test point, recomputing only the *semi-neighbours* whose
        same/different k-neighbour set the test point enters. The result is
        bit-identical to the dense-matrix path of :meth:`_find_nearest_distances`
        applied to the augmented (n+1)-row matrix, but costs
        ``O(n d + n + S k)`` (S = number of semi-neighbours) instead of
        ``O(n^2)`` per hypothesised label.

        Parameters
        ----------
        d : ndarray of shape (n,)
            Distance from the test point to each stored example (row ``n`` of the
            augmented distance matrix, excluding the test point itself).
        l : hashable
            Hypothesised label of the test point.

        Returns
        -------
        alpha : ndarray of shape (n + 1,)
            Per-point score for every stored example plus the test point (last
            element), under the hypothesis that the test point has label ``l``.
        """
        d = np.asarray(d).reshape(-1)
        n = d.shape[0]
        k = self.k
        agg_func = np.mean if self.aggregation == "mean" else np.median
        D = self.D  # test-free n x n matrix (lazy)
        alpha = self._alpha.copy()

        for L, idx in self._label_indices.items():
            if len(idx) == 0:
                continue
            d_i = d[idx]
            if L == l:
                # Test point joins the SAME-label set of every point in ``idx``.
                # Semi-neighbour when the test point is closer than the cached
                # k-th same distance, or when there were fewer than k neighbours
                # (warm-up / single-point: it always fits). A tie (d_i == kth)
                # must be recomputed so the selected k set matches the reference.
                semi = (self._same_count[idx] < k) | (d_i < self._same_kth[idx])
                semi = semi | (d_i == self._same_kth[idx])
                new_same = self._same_d[idx].copy()
                for j in np.flatnonzero(semi):
                    ii = idx[j]
                    row = D[ii, idx]            # within-label distances
                    row = np.delete(row, j)     # drop self
                    v = np.sort(np.concatenate([row, [d_i[j]]]))
                    new_same[j] = agg_func(v[: min(k, len(v))])
                with np.errstate(divide="ignore", invalid="ignore"):
                    alpha[idx] = np.divide(
                        new_same, self._diff_d[idx],
                        out=np.full(len(idx), np.inf), where=self._diff_d[idx] != 0,
                    )
            else:
                # Test point joins the DIFFERENT-label set of every point in ``idx``.
                not_idx = np.setdiff1d(np.arange(n), idx)
                if len(not_idx) > 0:
                    semi = (self._diff_count[idx] < k) | (d_i < self._diff_kth[idx])
                    semi = semi | (d_i == self._diff_kth[idx])
                    new_diff = self._diff_d[idx].copy()
                    for j in np.flatnonzero(semi):
                        ii = idx[j]
                        row = D[ii, not_idx]
                        v = np.sort(np.concatenate([row, [d_i[j]]]))
                        new_diff[j] = agg_func(v[: min(k, len(v))])
                    with np.errstate(divide="ignore", invalid="ignore"):
                        alpha[idx] = np.divide(
                            self._same_d[idx], new_diff,
                            out=np.full(len(idx), np.inf), where=new_diff != 0,
                        )

        # The test point's own score (hypothesised label l).
        same_idx = self._label_indices.get(l, np.array([], dtype=int))
        not_idx = np.setdiff1d(np.arange(n), same_idx)
        same_dists = d[same_idx] if len(same_idx) > 0 else np.array([], dtype=float)
        diff_dists = d[not_idx] if len(not_idx) > 0 else np.array([], dtype=float)
        if len(same_dists) > 0:
            test_same = agg_func(np.sort(same_dists)[: min(k, len(same_dists))])
        else:
            test_same = np.inf
        if len(diff_dists) > 0:
            test_diff = agg_func(np.sort(diff_dists)[: min(k, len(diff_dists))])
        else:
            test_diff = np.inf
        test_alpha = test_same / test_diff if test_diff != 0 else np.inf

        alpha = np.concatenate([alpha, [test_alpha]])
        return np.nan_to_num(alpha, nan=np.inf)

    def learn_one(
        self, x: NDArray[np.floating[Any]], y: Any, precomputed: NDArray[np.floating[Any]] | None = None
    ) -> None:
        """Update the classifier with a single new example.

        Appends ``(x, y)`` to the stored data, extends the distance matrix and
        label index, and grows the label space if needed.

        Parameters
        ----------
        x : ndarray of shape (d,)
            New object.
        y : hashable
            Observed label.
        precomputed : ndarray or None
            A pre-extended distance matrix (e.g. from a previous
            :meth:`predict` call) to avoid recomputing distances.
        """
        new_index = 0 if self.X is None else self.X.shape[0]

        # Pruning: decide accept/evict *before* touching state.
        # Returns -1 (keep, no eviction), i >= 0 (keep & evict i), or None (discard).
        if self._reservoir is not None:
            self._reservoir_n_seen += 1
            eviction = self._reservoir.decide(self._reservoir_n_seen)
        else:
            eviction = -1

        # Enforce label-space policy
        if self._label_space_fixed:
            if y not in self.label_space:
                raise ValueError(f"Label {y} not in declared label_space {self.label_space.tolist()}")
        elif self.label_space is None:
            self.label_space = np.array([y])
        elif y not in self.label_space:
            self.label_space = np.sort(np.append(self.label_space, y))

        # Discard: reservoir at capacity and this example lost the draw -- state
        # unchanged. (The label-space policy above is harmless: a discarded
        # example's label was already in the space, or the space grows only on
        # *kept* examples; we keep it conservative and leave the space as-is when
        # discarding by not mutating y/_label_indices/X/D.)
        if eviction is None:
            return

        # Learn label y
        self.y = np.append(self.y, y)
        if y in self._label_indices:
            self._label_indices[y] = np.concatenate((self._label_indices[y], np.array([new_index], dtype=int)))
        else:
            self._label_indices[y] = np.array([new_index], dtype=int)

        # Learn object
        if self.X is None:
            self.X = x.reshape(1, -1)
            self._D_cache = self.distance_func(self.X)
        else:
            if precomputed is None:
                d = self.distance_func(self.X, x)
                precomputed = self.update_distance_matrix(self._D_cache, d)
            self._D_cache = precomputed
            self.X = np.append(self.X, x.reshape(1, -1), axis=0)

        # If an existing position was evicted, drop it (row/col i of D, row i of
        # X, element i of y) and rebuild the label index from the pruned y. The
        # appended example (last position) is kept; the bag is back at `budget`.
        if eviction >= 0:
            i = eviction
            self._D_cache = _evict_distance_matrix(self._D_cache, i)
            self.X = np.delete(self.X, i, axis=0)
            self.y = np.delete(self.y, i, axis=0)
            self._label_indices = self._build_label_indices(self.y)
            # A pruning eviction changes *which* examples are in the bag (not just
            # how many), so the per-point score cache is stale regardless of size;
            # invalidate it so _refresh_cache rebuilds from scratch.
            self._alpha = None

        # Section 7.5: refresh the per-point score cache for the new example
        # (semi-neighbour refresh; rebuilds from scratch if the cache is empty
        # or invalidated by pruning).
        self._refresh_cache()

    def _refresh_cache(self):
        """Populate/refresh the per-point score cache after a state change.

        Builds the cache from scratch when it is empty (or its size no longer
        matches, e.g. after a pruning eviction), otherwise refreshes only the
        *semi-neighbours* of the most-recently-added example in O(S k) rather
        than O(n^2).
        """
        if self.X is None or self.X.shape[0] == 0:
            self._alpha = None
            return
        if self._alpha is None or self._alpha.shape[0] != self.X.shape[0]:
            self._find_nearest_distances(
                D=self._D_cache, label_indices=self._label_indices, update_cache=True
            )
            return

        n = self.X.shape[0]
        k = self.k
        agg_func = np.mean if self.aggregation == "mean" else np.median
        D = self._D_cache
        d = D[-1, :-1]
        new_y = self.y[-1]

        alpha = np.empty(n, dtype=float)
        same_d = np.empty(n, dtype=float)
        diff_d = np.empty(n, dtype=float)
        same_kth = np.empty(n, dtype=float)
        diff_kth = np.empty(n, dtype=float)
        same_count = np.empty(n, dtype=int)
        diff_count = np.empty(n, dtype=int)
        alpha[:-1] = self._alpha
        same_d[:-1] = self._same_d
        diff_d[:-1] = self._diff_d
        same_kth[:-1] = self._same_kth
        diff_kth[:-1] = self._diff_kth
        same_count[:-1] = self._same_count
        diff_count[:-1] = self._diff_count

        for L, idx in self._label_indices.items():
            if len(idx) == 0:
                continue
            idx = idx[idx < n - 1]
            if len(idx) == 0:
                continue
            d_i = d[idx]
            # The new example is one extra neighbour for every existing point:
            # same-label for points sharing its label, different-label otherwise.
            if L == new_y:
                same_count[idx] += 1
            else:
                diff_count[idx] += 1
            if L == new_y:
                if len(idx) > 1:
                    semi = (self._same_count[idx] < k) | (d_i < self._same_kth[idx])
                    semi = semi | (d_i == self._same_kth[idx])
                else:
                    semi = np.ones(len(idx), dtype=bool)
                new_same = same_d[idx].copy()
                new_kth = same_kth[idx].copy()
                for j in np.flatnonzero(semi):
                    ii = idx[j]
                    row = np.delete(D[ii, idx], j)
                    v = np.sort(np.concatenate([row, [d_i[j]]]))
                    m = len(v)
                    new_same[j] = agg_func(v[: min(k, m)])
                    new_kth[j] = v[min(k, m) - 1]
                same_d[idx] = new_same
                same_kth[idx] = new_kth
            else:
                not_idx = np.setdiff1d(np.arange(n - 1), idx)
                if len(not_idx) > 0:
                    semi = (self._diff_count[idx] < k) | (d_i < self._diff_kth[idx])
                    semi = semi | (d_i == self._diff_kth[idx])
                    new_diff = diff_d[idx].copy()
                    new_kth = diff_kth[idx].copy()
                    for j in np.flatnonzero(semi):
                        ii = idx[j]
                        row = D[ii, not_idx]
                        v = np.sort(np.concatenate([row, [d_i[j]]]))
                        m = len(v)
                        new_diff[j] = agg_func(v[: min(k, m)])
                        new_kth[j] = v[min(k, m) - 1]
                    diff_d[idx] = new_diff
                    diff_kth[idx] = new_kth

        # The new example's own score.
        same_idx = self._label_indices.get(new_y, np.array([], dtype=int))
        not_idx = np.setdiff1d(np.arange(n - 1), same_idx)
        same_dists = d[same_idx] if len(same_idx) > 0 else np.array([], dtype=float)
        diff_dists = d[not_idx] if len(not_idx) > 0 else np.array([], dtype=float)
        if len(same_dists) > 0:
            v = np.sort(same_dists)
            new_same, new_kth = agg_func(v[: min(k, len(v))]), v[min(k, len(v)) - 1]
        else:
            new_same, new_kth = np.inf, np.inf
        if len(diff_dists) > 0:
            v = np.sort(diff_dists)
            new_diff, new_kth2 = agg_func(v[: min(k, len(v))]), v[min(k, len(v)) - 1]
        else:
            new_diff, new_kth2 = np.inf, np.inf
        same_d[-1], diff_d[-1] = new_same, new_diff
        same_kth[-1], diff_kth[-1] = new_kth, new_kth2
        same_count[-1] = len(same_dists)
        diff_count[-1] = len(diff_dists)

        self._same_d, self._diff_d = same_d, diff_d
        self._same_kth, self._diff_kth = same_kth, diff_kth
        self._same_count, self._diff_count = same_count, diff_count
        with np.errstate(divide="ignore", invalid="ignore"):
            self._alpha = np.nan_to_num(np.divide(
                same_d, diff_d, out=np.full(n, np.inf), where=diff_d != 0,
            ), nan=np.inf)

    def compute_p_value(
        self, x: NDArray[np.floating[Any]], y: Any, return_update: bool = False
    ) -> float | tuple[float, NDArray[np.floating[Any]] | None]:
        """Compute conformal p-value for a single (x, y) pair.

        Only tests the given label y (not the full label space),
        making this faster than predict() when only one p-value is needed.

        Parameters
        ----------
        x : array-like
            Test object.
        y : scalar
            Hypothesized label.
        return_update : bool
            If True, also return the updated distance matrix D.

        Returns
        -------
        p_value : float
            Smoothed conformal p-value for the hypothesis that x has label y.
        D : ndarray, optional
            Updated distance matrix (only if return_update=True).
        """
        tau = self.rnd_gen.uniform(0, 1)

        if self.y.shape[0] >= 1:
            self._ensure_cache()
            d = self.distance_func(self.X, x)
            D = None
            if return_update:
                D = self.update_distance_matrix(self.D, d)
            # Section 7.5 speedup: use the cached per-point scores (semi-neighbour
            # refresh) instead of recomputing the full n x n matrix for one label.
            Alpha = self._augmented_alpha(d, y)
            p_value = self._compute_p_value(Alpha, tau, "nonconformity")
        else:
            D = None
            p_value = self._compute_p_value(np.array([np.inf]), tau, "nonconformity")

        if return_update:
            return p_value, D
        return p_value

    def predict(
        self,
        x: NDArray[np.floating[Any]],
        epsilon: float | NDArray[np.floating[Any]] | None = None,
        return_p_values: bool = False,
        return_update: bool = False,
        verbose: int = 0,
    ) -> ConformalPredictionSet | MultiLevelPredictionSet:
        """Compute the conformal prediction set for object ``x``.

        For every candidate label the nonconformity ratio is evaluated as if
        ``x`` carried that label, and the label is kept when its conformal
        p-value exceeds ``epsilon``.

        Parameters
        ----------
        x : ndarray of shape (d,)
            Test object.
        epsilon : float, array-like, or None
            Significance level(s). If None, uses ``self.epsilon``. An iterable
            yields a :class:`MultiLevelPredictionSet`.
        return_p_values : bool, default False
            If True, also return the ``{label: p_value}`` dict.
        return_update : bool, default False
            If True, also return the extended distance matrix to reuse in a
            subsequent :meth:`learn_one`.
        verbose : int, default 0
            Verbosity level.

        Returns
        -------
        ConformalPredictionSet or MultiLevelPredictionSet, optionally followed
        by the p-value dict and/or the updated distance matrix.
        """
        p_values = {}
        tau = self.rnd_gen.uniform(0, 1)

        if epsilon is None:
            epsilon = self.epsilon

        if self.label_space is None:
            Gamma = DiscretePredictionSet(np.array([]), epsilon if not hasattr(epsilon, "__iter__") else epsilon[0])
            if hasattr(epsilon, "__iter__"):
                Gamma = MultiLevelPredictionSet({eps: DiscretePredictionSet(np.array([]), eps) for eps in epsilon})
            if return_update:
                return (Gamma, {}, None) if return_p_values else (Gamma, None)
            return (Gamma, {}) if return_p_values else Gamma

        if self.y.shape[0] >= 1:
            self._ensure_cache()
            tic = time.time()
            d = self.distance_func(self.X, x)
            # Section 7.5 speedup: the per-point alpha vector for each hypothesised
            # label is built from the test-free cache plus the single distance row
            # ``d`` (O(n d + n + S k) per label), instead of recomputing the full
            # n x n nonconformity matrix from scratch (O(n^2) per label). The
            # augmented matrix is only materialised when the caller needs it.
            D = None
            if return_update:
                D = self.update_distance_matrix(self.D, d)
            time_update_D = time.time() - tic

            tic = time.time()
            if self.n_jobs is not None:

                def process_label(label):
                    Alpha = self._augmented_alpha(d, label)
                    return label, self._compute_p_value(Alpha, tau, "nonconformity")

                results = Parallel(n_jobs=self.n_jobs)(delayed(process_label)(label) for label in self.label_space)
                p_values = dict(results)
            else:
                for label in self.label_space:
                    Alpha = self._augmented_alpha(d, label)
                    p_values[label] = self._compute_p_value(Alpha, tau, "nonconformity")
            time_compute_p_values = time.time() - tic

            tic = time.time()
            Gamma = self._compute_Gamma(p_values, epsilon)
            time_Gamma = time.time() - tic

            self.time_dict = {
                "Update distance matrix": time_update_D,
                "Compute p-values": time_compute_p_values,
                "Compute Gamma": time_Gamma,
            }

        else:
            for label in self.label_space:
                Alpha = np.array([np.inf])
                p_values[label] = self._compute_p_value(Alpha, tau, "nonconformity")
            Gamma = self._compute_Gamma(p_values, epsilon)
            D = None
            self.time_dict = {}

        if return_update:
            if return_p_values:
                return Gamma, p_values, D
            else:
                return Gamma, D
        else:
            if return_p_values:
                return Gamma, p_values
            else:
                return Gamma

    def predict_batch(
        self,
        X: NDArray,
        epsilon: float | NDArray[np.floating[Any]] | None = None,
        return_p_values: bool = False,
    ) -> list:
        r"""Predict a batch of test objects (vectorised distance computation).

        Computes the full ``cdist(X_batch, X_train)`` distance matrix once and
        reuses row ``i`` for the ``i``-th test object, avoiding the per-point
        distance computation and ``update_distance_matrix`` that the sequential
        :meth:`predict` performs. The smoothing variable ``tau`` is still drawn
        **per test point in the same RNG order** as the sequential loop, and the
        conformal post-processing is the same per-label computation, so each
        result ``i`` is **bit-identical** to
        ``predict(X[i], epsilon=epsilon, return_p_values=return_p_values)``.

        Parameters
        ----------
        X : ndarray, shape (m, d)
            ``m`` test objects, one per row.
        epsilon : float, array-like, or None
            Significance level(s). If None, uses ``self.epsilon``.
        return_p_values : bool, default False
            If True, each element is the ``(Gamma, p_values)`` tuple.

        Returns
        -------
        list
            A list of ``m`` prediction sets (or ``(Gamma, p_values)`` tuples).
        """
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if epsilon is None:
            epsilon = self.epsilon
        m = X.shape[0]

        # Precompute the full batch distance matrix against the training bag.
        # d_batch[i, j] == cdist(X[i], X_train[j]) == the distance predict(X[i])
        # would compute via self.distance_func(self.X, X[i]).
        d_batch = self.distance_func(X, self.X) if self.X is not None else None

        # Section 7.5: ensure the per-point score cache is built (e.g. after a
        # load) before the loop below uses it.
        self._ensure_cache()

        results = []
        for i in range(m):
            # Draw tau per test point, in the same RNG order as the sequential
            # loop, so the smoothing variable matches predict(X[i]) exactly.
            p_values = {}
            tau = self.rnd_gen.uniform(0, 1)

            if self.label_space is None:
                Gamma = DiscretePredictionSet(
                    np.array([]), epsilon if not hasattr(epsilon, "__iter__") else epsilon[0]
                )
                if hasattr(epsilon, "__iter__"):
                    Gamma = MultiLevelPredictionSet(
                        {eps: DiscretePredictionSet(np.array([]), eps) for eps in epsilon}
                    )
                results.append((Gamma, p_values) if return_p_values else Gamma)
                continue

            if self.y.shape[0] >= 1:
                # Section 7.5 speedup: use the cached per-point scores (semi-neighbour
                # refresh) for each hypothesised label, exactly as predict() does. The
                # distance row d_batch[i] is bit-identical to the per-point cdist that
                # predict(X[i]) would compute, so each result stays bit-identical to
                # the sequential loop while avoiding the per-point matrix build.
                d = d_batch[i]
                for label in self.label_space:
                    Alpha = self._augmented_alpha(d, label)
                    p_values[label] = self._compute_p_value(Alpha, tau, "nonconformity")
                Gamma = self._compute_Gamma(p_values, epsilon)
            else:
                for label in self.label_space:
                    Alpha = np.array([np.inf])
                    p_values[label] = self._compute_p_value(Alpha, tau, "nonconformity")
                Gamma = self._compute_Gamma(p_values, epsilon)

            results.append((Gamma, p_values) if return_p_values else Gamma)
        return results


class ConformalClassifierWrapper(ConformalClassifier):
    """
    Experimental convenience adapter for wrapping a sklearn-style classifier
    with ``predict_proba`` in a transductive conformal loop.

    Caveats
    -------
    - Slow by design: the wrapped learner is refit once per candidate label.
    - Not a first-class supported classifier in this package.
    - Semantics are narrow: scores are aligned via ``learner.classes_``.
    - Labels absent from the current fit are assigned zero score.

    Validity assumptions
    --------------------
    - Data are exchangeable.
    - The wrapped learner has stable ``predict_proba`` semantics.
    - Reproducibility may require controlling learner randomness externally.
    """

    _RECOMMENDED_ESTIMATORS = frozenset(
        {
            "LogisticRegression",
            "RandomForestClassifier",
            "ExtraTreesClassifier",
            "HistGradientBoostingClassifier",
            "GaussianNB",
        }
    )

    _CAUTION_ESTIMATORS = frozenset(
        {
            "MLPClassifier",
            "GaussianProcessClassifier",
            "KNeighborsClassifier",
        }
    )

    _WARM_START_BENEFICIAL = frozenset(
        {
            "LogisticRegression",
            "MLPClassifier",
            "SGDClassifier",
            "Perceptron",
            "PassiveAggressiveClassifier",
        }
    )

    def __init__(
        self,
        learner,
        label_space=None,
        epsilon=default_epsilon,
        verbose=0,
        rnd_state=None,
        n_jobs=None,
        warm_start="auto",
    ):
        super().__init__(epsilon)

        warnings.warn(
            "ConformalClassifierWrapper is experimental, slow, and only reliable "
            "for narrowly aligned label/score conventions.",
            UserWarning,
            stacklevel=2,
        )

        if not hasattr(learner, "predict_proba"):
            raise TypeError("Wrapped learner must implement predict_proba")

        self.learner = learner

        self._label_space_fixed = label_space is not None
        self.label_space = np.asarray(label_space) if label_space is not None else None

        self.y = np.empty(0)
        self.X = None

        self.verbose = verbose
        if isinstance(rnd_state, np.random.Generator):
            self.rnd_gen = rnd_state
        else:
            self.rnd_gen = np.random.default_rng(rnd_state)

        self.n_jobs = n_jobs

        # Warm-start configuration
        if warm_start == "auto":
            self._warm_start = type(learner).__name__ in self._WARM_START_BENEFICIAL
        else:
            self._warm_start = bool(warm_start)

        # Base fit cache (invalidated on learn_one)
        self._base_learner = None
        self._base_fitted = False

        self._warn_estimator_support_tier()

    def _warn_estimator_support_tier(self):
        estimator_name = type(self.learner).__name__
        if estimator_name in self._RECOMMENDED_ESTIMATORS:
            return
        if estimator_name in self._CAUTION_ESTIMATORS:
            warnings.warn(
                f"Wrapped estimator '{estimator_name}' is supported with caution; results can be unstable or slow.",
                UserWarning,
                stacklevel=2,
            )
            return
        warnings.warn(
            f"Wrapped estimator '{estimator_name}' is not in the recommended set "
            "for ConformalClassifierWrapper and may behave unexpectedly.",
            UserWarning,
            stacklevel=2,
        )

    def learn_one(self, x: NDArray[np.floating[Any]], y: Any) -> None:
        # Invalidate base fit cache
        self._base_fitted = False
        self._base_learner = None

        # Enforce label-space policy
        if self._label_space_fixed:
            if y not in self.label_space:
                raise ValueError(f"Label {y} not in declared label_space {self.label_space.tolist()}")
        elif self.label_space is None:
            self.label_space = np.array([y])
        elif y not in self.label_space:
            self.label_space = np.sort(np.append(self.label_space, y))

        # Learn label y
        self.y = np.append(self.y, y)
        # Learn object
        if self.X is None:
            self.X = x.reshape(1, -1)
        else:
            self.X = np.append(self.X, x.reshape(1, -1), axis=0)

    def learn_initial_training_set(self, X: NDArray[np.floating[Any]], y: NDArray[Any]) -> None:
        # Invalidate base fit cache
        self._base_fitted = False
        self._base_learner = None

        if X.shape[0] > 0:
            self.X = X
            self.y = y
            if self._label_space_fixed:
                unknown = set(np.unique(y)) - set(self.label_space)
                if unknown:
                    raise ValueError(
                        f"Labels {sorted(unknown)} not in declared label_space {self.label_space.tolist()}"
                    )
            elif self.label_space is None:
                self.label_space = np.unique(y)
            else:
                self.label_space = np.sort(np.unique(np.concatenate([self.label_space, np.unique(y)])))

    def _align_scores(self, S, classes):
        """Align predict_proba score columns to self.label_space order."""
        aligned = np.zeros((S.shape[0], self.label_space.size), dtype=S.dtype)
        class_to_col = {cls: i for i, cls in enumerate(classes)}
        for j, label in enumerate(self.label_space):
            col = class_to_col.get(label)
            if col is not None:
                aligned[:, j] = S[:, col]
        return aligned

    def _fallback_prediction(self, epsilon, tau):
        p_values = {label: tau for label in self.label_space}
        return self._compute_Gamma(p_values, epsilon), p_values

    def _validate_scores(self, S, classes, expected_rows):
        if S.ndim != 2:
            warnings.warn("predict_proba must return a 2D array", UserWarning, stacklevel=3)
            return False
        if S.shape[0] != expected_rows:
            warnings.warn("predict_proba row count does not match fitted data", UserWarning, stacklevel=3)
            return False
        if S.shape[1] != len(classes):
            warnings.warn("predict_proba columns do not match learner.classes_", UserWarning, stacklevel=3)
            return False
        if not np.all(np.isfinite(S)):
            warnings.warn("predict_proba contains non-finite values", UserWarning, stacklevel=3)
            return False

        row_sums = S.sum(axis=1)
        if not np.allclose(row_sums, 1.0, atol=1e-6):
            warnings.warn(
                "predict_proba rows are not normalized to 1.0; continuing with provided scores",
                UserWarning,
                stacklevel=3,
            )
        if np.any(S < 0) or np.any(S > 1):
            warnings.warn(
                "predict_proba contains values outside [0, 1]; continuing with provided scores",
                UserWarning,
                stacklevel=3,
            )
        return True

    def _ensure_base_fit(self):
        """Lazily fit the base learner on (X_train, y_train) and cache a copy."""
        if not self._base_fitted:
            try:
                self.learner.fit(self.X, self.y)
                self._base_learner = copy.deepcopy(self.learner)
                self._base_fitted = True
            except Exception:
                # If base fit fails, proceed without caching
                self._base_learner = None
                self._base_fitted = False

    def _fit_label(self, learner, X, Y, label_to_idx, tau, y_candidate):
        """Fit learner for a single candidate label and return (label, p_value) or None on failure."""
        Y_aug = np.append(self.y, y_candidate)
        try:
            learner.fit(X, Y_aug)
            S = learner.predict_proba(X)
        except Exception:
            return None  # Signal failure

        classes = getattr(learner, "classes_", None)
        if classes is None:
            return None

        if not self._validate_scores(S, classes, expected_rows=len(Y_aug)):
            return None

        S = self._align_scores(S, classes)
        label_idx = np.array([label_to_idx.get(label, -1) for label in Y_aug], dtype=int)
        if np.any(label_idx < 0):
            return None

        Alpha = S[np.arange(len(Y_aug)), label_idx]
        p_value = self._compute_p_value(Alpha, tau, "conformity")
        return (y_candidate, p_value)

    def predict(
        self,
        x: NDArray[np.floating[Any]],
        epsilon: float | NDArray[np.floating[Any]] | None = None,
        return_p_values: bool = False,
        return_update: bool = False,
        verbose: int = 0,
    ) -> ConformalPredictionSet | MultiLevelPredictionSet:
        p_values = {}
        tau = self.rnd_gen.uniform(0, 1)

        if epsilon is None:
            epsilon = self.epsilon

        if self.label_space is None or self.X is None or self.y.shape[0] == 0:
            if self.label_space is None:
                Gamma = DiscretePredictionSet(
                    np.array([]), epsilon if not hasattr(epsilon, "__iter__") else epsilon[0]
                )
                if hasattr(epsilon, "__iter__"):
                    Gamma = MultiLevelPredictionSet({eps: DiscretePredictionSet(np.array([]), eps) for eps in epsilon})
                p_values = {}
            else:
                Gamma, p_values = self._fallback_prediction(epsilon, tau)
            if return_p_values:
                return Gamma, p_values
            if return_update:
                return Gamma, {}
            return Gamma

        label_to_idx = {label: i for i, label in enumerate(self.label_space)}

        if np.any(np.array([label_to_idx.get(label, -1) for label in self.y], dtype=int) < 0):
            warnings.warn("Observed training labels are not present in label_space", UserWarning, stacklevel=2)
            Gamma, p_values = self._fallback_prediction(epsilon, tau)
            if return_p_values:
                return Gamma, p_values
            if return_update:
                return Gamma, {}
            return Gamma

        X = np.append(self.X, x.reshape(1, -1), axis=0)

        # Build base fit cache (lazy)
        self._ensure_base_fit()

        # Parallel execution
        if self.n_jobs is not None and self.n_jobs != 1:

            def process_label(y_candidate):
                learner_copy = (
                    copy.deepcopy(self._base_learner) if self._base_learner is not None else copy.deepcopy(self.learner)
                )
                if self._warm_start and hasattr(learner_copy, "warm_start"):
                    learner_copy.warm_start = True
                return self._fit_label(learner_copy, X, self.y, label_to_idx, tau, y_candidate)

            results = Parallel(n_jobs=self.n_jobs)(
                delayed(process_label)(y_candidate) for y_candidate in self.label_space
            )
            for result in results:
                if result is None:
                    Gamma, p_values = self._fallback_prediction(epsilon, tau)
                    if return_p_values:
                        return Gamma, p_values
                    return Gamma
                p_values[result[0]] = result[1]

        # Sequential execution (with warm-start chaining)
        else:
            use_warm = self._warm_start and hasattr(self.learner, "warm_start")
            orig_warm_start = getattr(self.learner, "warm_start", None)

            if use_warm and self._base_learner is not None:
                # Restore from base fit and enable warm_start for chaining
                self.learner = copy.deepcopy(self._base_learner)
                self.learner.warm_start = True

            for y_candidate in self.label_space:
                result = self._fit_label(self.learner, X, self.y, label_to_idx, tau, y_candidate)
                if result is None:
                    # Restore learner state on failure
                    if use_warm and orig_warm_start is not None:
                        self.learner.warm_start = orig_warm_start
                    Gamma, p_values = self._fallback_prediction(epsilon, tau)
                    if return_p_values:
                        return Gamma, p_values
                    return Gamma
                p_values[result[0]] = result[1]

            # Restore original warm_start setting
            if use_warm and orig_warm_start is not None:
                self.learner.warm_start = orig_warm_start

        Gamma = self._compute_Gamma(p_values, epsilon)

        if return_p_values:
            return Gamma, p_values
        if return_update:
            return Gamma, {}
        return Gamma


class ConformalSupportVectorMachine(ConformalClassifier):
    """
    Conformal classifier using the Support Vector Machine.

    For each candidate label, one-vs-rest binarization is applied and the
    SVM dual is solved on the augmented training set.  Two nonconformity
    measures (NCMs) are available via the ``nonconformity`` parameter:

    ``'margin'`` *(default)* — signed-margin NCM:
        ``ncm_i = -(y_i · f(x_i))``  where  ``f(x) = K·(α·y) + b``.
        Negative for well-classified examples (conforming), positive for
        misclassified ones (nonconforming).  Produces a continuous score
        with no ties, giving tighter prediction sets on noisy data.

    ``'alpha'`` — Lagrange-multiplier NCM (ALRW Ch. 3):
        ``ncm_i = α_i``.  ``α_i = 0`` means well inside the margin
        (conforming); ``α_i = C`` means misclassified (maximally
        nonconforming).  Discrete score with many ties at 0 on
        well-separated data.

    Both measures are valid (coverage-guaranteed).  ``'margin'`` is
    generally more efficient (smaller prediction sets) when classes
    overlap; ``'alpha'`` can be preferable on small, cleanly separable
    problems.

    Supports multi-class classification via one-vs-rest decomposition.
    The Gram matrix is label-independent and reused across all candidate
    labels.

    Parameters
    ----------
    kernel : Kernel, callable, or str
        - An online_cp.kernels.Kernel instance (native).
        - A callable f(X, Y) -> (n, m) Gram matrix (sklearn-style).
        - A string: 'linear', 'rbf', 'poly'.
    C : float
        Regularization parameter (upper bound on alpha_i). Default 1.0.
    nonconformity : str
        Nonconformity measure: ``'margin'`` (default) or ``'alpha'``.
    label_space : array-like or None
        The set of possible labels. Supports any number of classes.
        If None, inferred from the first training data.
    sigma : float
        Bandwidth for RBF kernel when kernel='rbf'. Default 1.0.
    degree : int
        Degree for polynomial kernel when kernel='poly'. Default 3.
    coef0 : float
        Constant for polynomial kernel. Default 1.0.
    smo_tol : float
        Tolerance for SMO convergence. Default 1e-3.
    smo_max_iter : int
        Maximum SMO iterations. Default 5000.
    epsilon : float
        Significance level. Default 0.1.
    rnd_state : int, np.random.Generator, or None
        Random seed or Generator.
    pruning : {'reservoir', 'window'} or PruningStrategy or None, default None
        Stream-pruning strategy that bounds the retained training bag.
        Only **strictly-valid** (data-blind) strategies are accepted, so the
        exact finite-sample coverage guarantee is preserved unchanged:
        ``'reservoir'`` keeps a uniform random sample of ``budget`` examples;
        ``'window'`` keeps the most recent ``budget`` examples (FIFO). The
        window is less robust than the reservoir on drifting / non-i.i.d.
        streams but is trivial to maintain. The SVM dual is re-solved on the
        retained Gram matrix in ``predict``. A custom ``PruningStrategy`` (or
        an object exposing ``decide(n_seen)``) is accepted if it is data-blind,
        per :func:`online_cp.validate_strategy`; model-state / value-dependent
        selectors break exchangeability and are rejected. ``None`` (default)
        keeps every example.
    budget : int or None, default None
        Retained-bag size for reservoir pruning. Must be set together with
        ``pruning='reservoir'``. With ``budget >= n`` seen, behaviour is
        identical to no pruning (exact, not just close).

    Examples
    --------
    >>> import numpy as np
    >>> np.random.seed(42)
    >>> X = np.vstack([np.random.normal(loc=-1, size=(20, 2)), np.random.normal(loc=1, size=(20, 2))])
    >>> y = np.array([-1] * 20 + [1] * 20)
    >>> svm = ConformalSupportVectorMachine(kernel="rbf", sigma=1.0, C=10.0)
    >>> svm.learn_initial_training_set(X[:30], y[:30])
    >>> Gamma = svm.predict(X[30])
    >>> y[30] in Gamma
    True
    """

    _SAVE_PARAMS: tuple = (
        "kernel",
        "C",
        "nonconformity",
        "label_space",
        "sigma",
        "degree",
        "coef0",
        "smo_tol",
        "smo_max_iter",
        "epsilon",
        "rnd_state",
        "pruning",
        "budget",
    )
    _SAVE_STATE: tuple = ("X", "y", "K", "label_space", "_label_space_fixed", "_reservoir_n_seen")
    _SAVE_CALLABLES: tuple = ("kernel",)

    def __init__(
        self,
        kernel="rbf",
        C=1.0,
        nonconformity="margin",
        label_space=None,
        sigma=1.0,
        degree=3,
        coef0=1.0,
        smo_tol=1e-3,
        smo_max_iter=5000,
        epsilon=default_epsilon,
        rnd_state=None,
        pruning: str | None = None,
        budget: int | None = None,
    ):
        if nonconformity not in ("margin", "alpha"):
            raise ValueError(f"nonconformity must be 'margin' or 'alpha', got '{nonconformity}'")
        super().__init__(epsilon=epsilon)
        self.kernel = kernel
        self.C = C
        self.nonconformity = nonconformity
        self._label_space_fixed = label_space is not None
        self.label_space = np.asarray(label_space) if label_space is not None else None
        self.sigma = sigma
        self.degree = degree
        self.coef0 = coef0
        self.smo_tol = smo_tol
        self.smo_max_iter = smo_max_iter
        self.rnd_state = rnd_state
        if isinstance(rnd_state, np.random.Generator):
            self.rnd_gen = rnd_state
        else:
            self.rnd_gen = np.random.default_rng(rnd_state)

        self.X = None
        self.y = np.empty(0)
        self.K = None  # Cached Gram matrix

        # Resolve kernel
        self._kernel = self._resolve_kernel(kernel)

        # --- Pruning (budget-bounded stream) ---
        self.pruning = pruning
        self.budget = budget
        if pruning is not None:
            # Enforce the data-blind (strictly-valid) contract at the boundary.
            from ._pruning import validate_strategy
            validate_strategy(pruning)
            if budget is None:
                raise ValueError(f"pruning={pruning!r} requires a positive integer budget")
        self._reservoir = (
            _make_strategy_buffer(pruning, int(budget), self.rnd_gen)
            if pruning is not None
            else None
        )
        self._reservoir_n_seen = 0

    def _resolve_kernel(self, kernel):
        """Resolve kernel specification into a callable with our interface."""
        try:
            from online_cp.kernels import GaussianKernel, Kernel, LinearKernel, PolynomialKernel
        except ModuleNotFoundError:
            from kernels import GaussianKernel, Kernel, LinearKernel, PolynomialKernel

        if isinstance(kernel, Kernel):
            return kernel
        elif isinstance(kernel, str):
            if kernel == "linear":
                return LinearKernel()
            elif kernel == "rbf":
                return GaussianKernel(sigma=self.sigma)
            elif kernel == "poly":
                return PolynomialKernel(d=self.degree, c=self.coef0)
            else:
                raise ValueError(f"Unknown kernel string: '{kernel}'. Use 'linear', 'rbf', or 'poly'.")
        elif callable(kernel):
            # Wrap sklearn-style callable: f(X, Y) -> matrix
            return _SklearnKernelAdapter(kernel)
        else:
            raise TypeError(f"kernel must be a Kernel instance, callable, or string, got {type(kernel)}")

    def _compute_gram(self, X):
        """Compute full Gram matrix."""
        return self._kernel(X)

    def _compute_kernel_row(self, X, x):
        """Compute kernel between all rows of X and a single point x."""
        return self._kernel(X, x).ravel()

    def learn_initial_training_set(self, X: NDArray[np.floating[Any]], y: NDArray[Any]) -> None:
        """Store training data and precompute Gram matrix."""
        if self._label_space_fixed:
            unknown = set(np.unique(y)) - set(self.label_space)
            if unknown:
                raise ValueError(f"Labels {sorted(unknown)} not in declared label_space {self.label_space.tolist()}")
        elif self.label_space is None:
            self.label_space = np.unique(y)
        else:
            self.label_space = np.sort(np.unique(np.concatenate([self.label_space, np.unique(y)])))
        self.X = X.copy()
        self.y = y.copy().astype(float)
        self.K = self._compute_gram(X)
        # Reservoir pruning: seed the reservoir from a uniform random subset of
        # the initial bag. With n > budget, keep a size-`budget` sample and rebuild
        # the Gram matrix on the retained positions.
        if self._reservoir is not None:
            n = self.X.shape[0]
            self._reservoir_n_seen = n
            if n > self.budget:
                if self.pruning == "reservoir":
                    keep = np.sort(self.rnd_gen.choice(n, size=self.budget, replace=False))
                else:  # window: keep the most recent `budget` examples
                    keep = np.arange(n - self.budget, n)
                self.X = self.X[keep]
                self.y = self.y[keep]
                self.K = _evict_masked_distance(self.K, keep)

    def learn_one(self, x: NDArray[np.floating[Any]], y: Any) -> None:
        """Learn a new example, updating stored data and Gram matrix."""
        x = np.atleast_1d(x).ravel()

        # Pruning: decide accept/evict *before* touching state.
        # Returns -1 (keep, no eviction), i >= 0 (keep & evict i), or None (discard).
        if self._reservoir is not None:
            self._reservoir_n_seen += 1
            eviction = self._reservoir.decide(self._reservoir_n_seen)
        else:
            eviction = -1

        # Enforce label-space policy
        if self._label_space_fixed:
            if y not in self.label_space:
                raise ValueError(f"Label {y} not in declared label_space {self.label_space.tolist()}")
        elif self.label_space is None:
            self.label_space = np.array([y])
        elif y not in self.label_space:
            self.label_space = np.sort(np.append(self.label_space, y))

        # Discard: reservoir at capacity and this example lost the draw -- state
        # unchanged (no append, no Gram update).
        if eviction is None:
            return

        if self.X is None:
            self.X = x.reshape(1, -1)
            self.y = np.array([y], dtype=float)
            self.K = self._compute_gram(self.X)
        else:
            # Compute new kernel row
            k_row = self._compute_kernel_row(self.X, x)
            kappa = self._kernel(x.reshape(1, -1))
            if np.ndim(kappa) > 0:
                kappa = kappa.item()
            # Extend Gram matrix
            n = self.K.shape[0]
            K_new = np.empty((n + 1, n + 1))
            K_new[:n, :n] = self.K
            K_new[:n, n] = k_row
            K_new[n, :n] = k_row
            K_new[n, n] = kappa
            self.K = K_new
            self.X = np.vstack([self.X, x.reshape(1, -1)])
            self.y = np.append(self.y, float(y))

        # If an existing position was evicted, drop row/col i of K, row i of X
        # and element i of y. The appended example (last position) is kept; the
        # bag is back at `budget`. The SVM dual is re-solved in predict(), so no
        # other state needs updating.
        if eviction >= 0:
            i = eviction
            self.K = _evict_distance_matrix(self.K, i)
            self.X = np.delete(self.X, i, axis=0)
            self.y = np.delete(self.y, i, axis=0)

    def predict(
        self,
        x: NDArray[np.floating[Any]],
        epsilon: float | NDArray[np.floating[Any]] | None = None,
        return_p_values: bool = False,
    ) -> ConformalPredictionSet | MultiLevelPredictionSet:
        r"""Compute the conformal prediction set for object ``x``.

        For each candidate label the training set is augmented with
        ``(x, label)``, one-vs-rest binarised, and the SVM dual is solved on the
        shared (label-independent) Gram matrix. The configured nonconformity
        measure (signed margin or $\alpha_i$) then yields a conformal p-value
        per label; labels with p-value above ``epsilon`` form the set.

        Parameters
        ----------
        x : ndarray of shape (d,)
            Test object.
        epsilon : float, array-like, or None
            Significance level(s). If None, uses ``self.epsilon``.
        return_p_values : bool, default False
            If True, also return the ``{label: p_value}`` dict.

        Returns
        -------
        ConformalPredictionSet or MultiLevelPredictionSet, optionally with the
        p-value dict.
        """
        if epsilon is None:
            epsilon = self.epsilon

        x = np.atleast_1d(x).ravel()
        tau = self.rnd_gen.uniform()
        p_values = {}

        if self.label_space is None or self.X is None or self.y.shape[0] == 0:
            # No training data — predict all labels (or empty if no label_space)
            if self.label_space is None:
                Gamma = DiscretePredictionSet(
                    np.array([]), epsilon if not hasattr(epsilon, "__iter__") else epsilon[0]
                )
                if hasattr(epsilon, "__iter__"):
                    Gamma = MultiLevelPredictionSet({eps: DiscretePredictionSet(np.array([]), eps) for eps in epsilon})
                if return_p_values:
                    return Gamma, {}
                return Gamma
            for label in self.label_space:
                p_values[label] = tau
            Gamma = self._compute_Gamma(p_values, epsilon)
            if return_p_values:
                return Gamma, p_values
            return Gamma

        # Compute kernel row between training set and test point
        k_row = self._compute_kernel_row(self.X, x)
        kappa = self._kernel(x.reshape(1, -1))
        if np.ndim(kappa) > 0:
            kappa = kappa.item()

        # Build augmented Gram matrix (n+1 x n+1)
        n = self.K.shape[0]
        K_aug = np.empty((n + 1, n + 1))
        K_aug[:n, :n] = self.K
        K_aug[:n, n] = k_row
        K_aug[n, :n] = k_row
        K_aug[n, n] = kappa

        # For each candidate label, solve SVM and compute p-value
        for label in self.label_space:
            y_aug = np.append(self.y, float(label))

            # Binarize: one-vs-rest (label -> +1, everything else -> -1)
            y_binary = np.where(y_aug == label, 1.0, -1.0)

            alpha, b = _smo_solve(K_aug, y_binary, self.C, tol=self.smo_tol, max_iter=self.smo_max_iter)

            # For multiclass (>2 labels) the one-vs-rest binarization makes the
            # Gram matrix Q depend on the hypothesised label, so the NCM is
            # equivariant only to within-class permutations.  Both NCMs restrict
            # to same-class (positive) entries in the multiclass case; for binary
            # problems all entries are exchangeable and the full vector is used.
            multiclass = len(self.label_space) > 2
            if self.nonconformity == "margin":
                f = K_aug @ (alpha * y_binary) + b  # decision function
                ncm = -(y_binary * f)  # large => nonconforming
                scores = ncm[y_binary == 1.0] if multiclass else ncm
            else:  # 'alpha'
                scores = alpha[y_binary == 1.0] if multiclass else alpha
            p_values[label] = self._compute_p_value(scores, tau, "nonconformity")

        Gamma = self._compute_Gamma(p_values, epsilon)

        if return_p_values:
            return Gamma, p_values
        return Gamma

    def compute_p_value(self, x, y):
        """Compute the conformal p-value for (x, y) given current training set."""
        x = np.atleast_1d(x).ravel()
        tau = self.rnd_gen.uniform()

        if self.X is None or self.y.shape[0] == 0:
            return tau

        # Build augmented Gram matrix
        k_row = self._compute_kernel_row(self.X, x)
        kappa = self._kernel(x.reshape(1, -1))
        if np.ndim(kappa) > 0:
            kappa = kappa.item()

        n = self.K.shape[0]
        K_aug = np.empty((n + 1, n + 1))
        K_aug[:n, :n] = self.K
        K_aug[:n, n] = k_row
        K_aug[n, :n] = k_row
        K_aug[n, n] = kappa

        y_aug = np.append(self.y, float(y))

        # Binarize: one-vs-rest (label -> +1, everything else -> -1)
        y_binary = np.where(y_aug == y, 1.0, -1.0)

        alpha, b = _smo_solve(K_aug, y_binary, self.C, tol=self.smo_tol, max_iter=self.smo_max_iter)

        multiclass = len(self.label_space) > 2
        if self.nonconformity == "margin":
            f = K_aug @ (alpha * y_binary) + b
            ncm = -(y_binary * f)
            scores = ncm[y_binary == 1.0] if multiclass else ncm
        else:  # 'alpha'
            scores = alpha[y_binary == 1.0] if multiclass else alpha
        return self._compute_p_value(scores, tau, "nonconformity")


class _SklearnKernelAdapter:
    """Adapter to make sklearn-style kernel callables work with our interface."""

    def __init__(self, kernel_func):
        self.kernel_func = kernel_func

    def __call__(self, X, y=None):
        X = np.atleast_2d(X)
        if y is None:
            return self.kernel_func(X, X)
        else:
            Y = np.atleast_2d(y)
            K = self.kernel_func(X, Y)
            return K.ravel()


@njit(cache=True)
def _smo_loop(K, y, C, tol, max_iter, alpha, G, Q_diag):
    """Numba-jitted SMO inner loop with WSS3 working set selection."""
    n = len(y)
    for _iteration in range(max_iter):
        # Working set selection (WSS3: second-order)
        # Find i from I_up with max -y_i*G_i
        m_val = -np.inf
        i = -1
        for k in range(n):
            if (alpha[k] < C and y[k] > 0) or (alpha[k] > 0 and y[k] < 0):
                val = -y[k] * G[k]
                if val > m_val:
                    m_val = val
                    i = k
        if i == -1:
            break

        # WSS3: select j from I_low to maximize gain
        best_gain = -np.inf
        j = -1
        K_ii = Q_diag[i]
        for k in range(n):
            if (alpha[k] < C and y[k] < 0) or (alpha[k] > 0 and y[k] > 0):
                yG_k = -y[k] * G[k]
                if yG_k < m_val:
                    a_ij = K_ii + Q_diag[k] - 2.0 * K[i, k]
                    if a_ij <= 0:
                        a_ij = 1e-12
                    gain = (m_val - yG_k) ** 2 / a_ij
                    if gain > best_gain:
                        best_gain = gain
                        j = k
        if j == -1:
            break

        M_val = -y[j] * G[j]
        # Check convergence
        if m_val - M_val <= tol:
            break

        # Quadratic coefficient
        a = Q_diag[i] + Q_diag[j] - 2.0 * K[i, j]
        if a <= 0:
            a = 1e-12

        # Compute bounds
        old_ai = alpha[i]
        old_aj = alpha[j]
        s = y[i] * y[j]

        if s > 0:
            L = max(0.0, old_ai + old_aj - C)
            H = min(C, old_ai + old_aj)
        else:
            L = max(0.0, old_aj - old_ai)
            H = min(C, C + old_aj - old_ai)

        if L >= H:
            continue

        # Update alpha_j
        new_aj = old_aj + (s * G[i] - G[j]) / a
        if new_aj < L:
            new_aj = L
        elif new_aj > H:
            new_aj = H
        new_ai = old_ai + s * (old_aj - new_aj)

        d_i = new_ai - old_ai
        d_j = new_aj - old_aj
        if abs(d_i) < 1e-15 and abs(d_j) < 1e-15:
            continue

        alpha[i] = new_ai
        alpha[j] = new_aj

        # Update gradient
        ci = d_i * y[i]
        cj = d_j * y[j]
        for k in range(n):
            G[k] += y[k] * (ci * K[i, k] + cj * K[j, k])

    return alpha, G


def _smo_solve(K, y, C, tol=1e-3, max_iter=5000, warm_start=None):
    """
    Solve the SVM dual QP using Sequential Minimal Optimization (SMO).

    max_alpha  sum(alpha) - 0.5 * alpha^T (y y^T * K) alpha
    s.t.       0 <= alpha_i <= C,  sum(alpha_i * y_i) = 0

    Uses WSS3 (second-order) working set selection with a numba-jitted
    inner loop for performance (Fan, Chen & Lin 2005 / libsvm).

    Parameters
    ----------
    K : ndarray (n, n), precomputed Gram matrix
    y : ndarray (n,), labels in {-1, +1}
    C : float, upper bound on alpha
    tol : float, KKT violation tolerance for convergence
    max_iter : int, maximum number of pair updates
    warm_start : ndarray (n,) or None, initial alpha values

    Returns
    -------
    alpha : ndarray (n,)
    b : float, bias term
    """
    n = len(y)

    # Initialize alpha and gradient
    if warm_start is not None and len(warm_start) == n:
        alpha = np.clip(warm_start.copy(), 0.0, C)
        if abs(y @ alpha) > tol:
            alpha = np.zeros(n)
            G = -np.ones(n)
        else:
            G = (y * (K @ (y * alpha))) - 1.0
    else:
        alpha = np.zeros(n)
        G = -np.ones(n)

    Q_diag = np.diag(K).copy()

    # Ensure contiguous arrays for numba
    K = np.ascontiguousarray(K)
    y = np.ascontiguousarray(y)
    alpha = np.ascontiguousarray(alpha)
    G = np.ascontiguousarray(G)
    Q_diag = np.ascontiguousarray(Q_diag)

    alpha, G = _smo_loop(K, y, C, tol, max_iter, alpha, G, Q_diag)

    # Snap alpha values near boundaries
    snap_tol = max(tol * 1e-2, 1e-10)
    alpha[alpha < snap_tol] = 0.0
    alpha[alpha > C - snap_tol] = C

    # Compute bias from support vectors (0 < alpha < C)
    sv_mask = (alpha > 0) & (alpha < C)
    if np.any(sv_mask):
        decision = (alpha * y) @ K
        b = np.mean(y[sv_mask] - decision[sv_mask])
    else:
        b = 0.0

    return alpha, b


# ---------------------------------------------------------------------------
# Logistic-regression conformal classifier
# ---------------------------------------------------------------------------

try:
    from ._logistic_solver import (
        _newton_binary_dual_impl,
        _newton_binary_dual_numba,
        _newton_binary_primal_impl,
        _newton_binary_primal_numba,
        _newton_softmax_dual_impl,
        _newton_softmax_dual_numba,
        _newton_softmax_primal_impl,
        _newton_softmax_primal_numba,
        _rank_pvalues_impl,
        _rank_pvalues_numba,
    )
except ImportError:
    from _logistic_solver import (
        _newton_binary_dual_impl,
        _newton_binary_dual_numba,
        _newton_binary_primal_impl,
        _newton_binary_primal_numba,
        _newton_softmax_dual_impl,
        _newton_softmax_dual_numba,
        _newton_softmax_primal_impl,
        _newton_softmax_primal_numba,
        _rank_pvalues_impl,
        _rank_pvalues_numba,
    )


class ConformalLogisticRegression(ConformalClassifier):
    r"""Conformal classifier using L2-regularized logistic / softmax regression.

    For each candidate label the *exactly converged* maximum-likelihood estimate
    of an L2-regularized logistic (binary) or softmax (multiclass) model is
    solved on the augmented bag $\{\text{train} \cup (x_{\text{test}}, y_{\text{cand}})\}$
    by damped Newton--IRLS to a tight gradient tolerance
    ($\|\nabla L\|_\infty \le \texttt{newton\_tol}$), so the converged weights are
    independent of the initialization. The nonconformity of every point in the
    augmented bag under that MLE yields a conformal p-value per candidate label;
    labels with p-value above ``epsilon`` form the prediction set.

    Two nonconformity measures are available via ``nonconformity``:

    ``'margin'`` *(default, binary only)* — signed logit margin
    $-\,z_i\,(w^\top x_i + b)$, where $z_i \in \{-1, +1\}$. Continuous, no ties.

    ``'probability'`` — $-\log \hat p(y_i \mid x_i)$ (binary:
    $\log(1 + e^{-z_i s_i})$; multiclass: the softmax log-loss). Multiclass
    always uses this measure.

    Both are valid (coverage-guaranteed) under exchangeability.

    The solver automatically switches between a *primal* (in $w$) and a *dual*
    (representer, in $\beta$ with $w = X^\top \beta$) Newton system: the dual is
    used when $t < d$ (fewer unknowns) and the Gram matrix $G = X X^\top$ is
    available; otherwise the primal is used. A warm-start cache makes the
    predict $\to$ learn streaming loop cost zero extra solves.

    Parameters
    ----------
    a : float, default 1.0
        L2 regularization strength. Matches the ``a`` naming of
        :class:`ConformalRidgeRegressor`. For sklearn parity, $a = 1 / (2C)$.
    fit_intercept : bool, default True
        If True, an unpenalized intercept is fitted. If False, the model is
        forced through the origin (the objective is then coercive even on
        single-class data, so no degeneracy short-circuit is applied).
    nonconformity : str, default 'margin'
        ``'margin'`` (binary) or ``'probability'``. Multiclass always uses
        ``'probability'``.
    label_space : array-like or None, default None
        The set of possible labels. If None, inferred (and grows) from the data.
    newton_tol : float, default 1e-11
        Gradient-infinity-norm tolerance for the Newton solver.
    newton_max_iter : int, default 100
        Maximum Newton iterations per solve.
    dual : {'auto', 'primal', 'dual'}, default 'auto'
        ``'auto'`` uses the dual iff $t < d$ and the Gram matrix is available;
        ``'primal'`` always uses the primal; ``'dual'`` always uses the dual
        (maintaining the Gram matrix even for $t > d$).
    use_numba : bool or None, default None
        ``None`` uses the Numba-accelerated kernels when Numba is importable,
        else the pure-NumPy kernels. ``False`` forces the pure-NumPy backend
        (useful for testing); ``True`` requires Numba.
    verbose : int, default 0
        Verbosity level (accepted for API parity; unused).
    epsilon : float, default 0.1
        Default significance level.
    rnd_state : int, np.random.Generator, or None, default None
        Seed or Generator for the smoothing-variable generator.
    n_jobs : int or None, default None
        Accepted for API parity; the per-label Newton solve is not parallelized.
    pruning : {'reservoir', 'window'} or PruningStrategy or None, default None
        Stream-pruning strategy that bounds the retained training bag. Only
        **strictly-valid** (data-blind) strategies are accepted, so the exact
        finite-sample coverage guarantee is preserved unchanged.
    budget : int or None, default None
        Retained-bag size for reservoir pruning. Must be set together with
        ``pruning='reservoir'``. With ``budget >= n`` seen, behaviour is
        identical to no pruning (exact, not just close).

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> X = np.vstack([rng.normal(-1, 1, (20, 2)), rng.normal(1, 1, (20, 2))])
    >>> y = np.array([0] * 20 + [1] * 20)
    >>> clf = ConformalLogisticRegression(a=1.0, rnd_state=0)
    >>> clf.learn_initial_training_set(X[:30], y[:30])
    >>> Gamma = clf.predict(np.array([1.5, 0.5]))
    >>> 1 in Gamma
    True
    """

    _SAVE_PARAMS: tuple = (
        "a",
        "fit_intercept",
        "nonconformity",
        "label_space",
        "newton_tol",
        "newton_max_iter",
        "dual",
        "use_numba",
        "verbose",
        "epsilon",
        "rnd_state",
        "n_jobs",
        "pruning",
        "budget",
    )
    _SAVE_STATE: tuple = ("X", "y", "label_space", "_label_space_fixed", "_reservoir_n_seen", "w_base", "G")
    _SAVE_CALLABLES: tuple = ()

    def __init__(
        self,
        a=1.0,
        fit_intercept=True,
        nonconformity="margin",
        label_space=None,
        newton_tol=1e-11,
        newton_max_iter=100,
        dual="auto",
        use_numba=None,
        verbose=0,
        epsilon=default_epsilon,
        rnd_state=None,
        n_jobs=None,
        pruning: str | None = None,
        budget: int | None = None,
    ):
        if a < 0:
            raise ValueError(f"a must be non-negative, got {a}")
        if nonconformity not in ("margin", "probability"):
            raise ValueError(f"nonconformity must be 'margin' or 'probability', got '{nonconformity}'")
        if dual not in ("auto", "primal", "dual"):
            raise ValueError(f"dual must be 'auto', 'primal', or 'dual', got '{dual}'")
        super().__init__(epsilon=epsilon)
        self.a = float(a)
        self.fit_intercept = bool(fit_intercept)
        self.nonconformity = nonconformity
        self._label_space_fixed = label_space is not None
        self.label_space = np.asarray(label_space) if label_space is not None else None
        self.newton_tol = float(newton_tol)
        self.newton_max_iter = int(newton_max_iter)
        self.dual = dual
        self.verbose = verbose
        self.rnd_state = rnd_state
        if isinstance(rnd_state, np.random.Generator):
            self.rnd_gen = rnd_state
        else:
            self.rnd_gen = np.random.default_rng(rnd_state)
        self.n_jobs = n_jobs

        # Resolve the Numba backend.
        if use_numba is None:
            self._use_numba = HAS_NUMBA
        else:
            self._use_numba = bool(use_numba)
            if self._use_numba and not HAS_NUMBA:
                raise ValueError("use_numba=True but numba is not installed")
        self.use_numba = use_numba

        # Learned state.
        self.X = None
        self.y = np.empty(0)
        self.w_base = None  # converged MLE on the current bag (warm start)
        self.G = None  # Gram matrix X X^T (maintained while t <= d, or always if dual='dual')
        self._candidate_cache = None  # derived; not persisted

        # --- Pruning (budget-bounded stream) ---
        self.pruning = pruning
        self.budget = budget
        if pruning is not None:
            from ._pruning import validate_strategy

            validate_strategy(pruning)
            if budget is None:
                raise ValueError(f"pruning={pruning!r} requires a positive integer budget")
        self._reservoir = (
            _make_strategy_buffer(pruning, int(budget), self.rnd_gen) if pruning is not None else None
        )
        self._reservoir_n_seen = 0

    # ------------------------------------------------------------------
    # Label-space helpers
    # ------------------------------------------------------------------

    def _n_labels(self):
        return 0 if self.label_space is None else len(self.label_space)

    def _labels_to_z(self, y):
        r"""Map binary labels to $z \in \{-1, +1\}$ (smaller label -> -1)."""
        hi = self.label_space[1]
        return np.where(np.asarray(y) == hi, 1.0, -1.0)

    def _labels_to_idx(self, y):
        """Map labels to integer indices in ``[0, K)`` (sorted order)."""
        labels = self.label_space
        y = np.asarray(y)
        idx = np.empty(y.shape, dtype=np.int64)
        for i, lab in enumerate(labels):
            idx[y == lab] = i
        return idx

    def _is_degenerate(self, cand_label):
        """True iff the augmented bag (train + cand_label) is single-class and
        the intercept would let the MLE diverge (adjustment 2)."""
        if not self.fit_intercept:
            return False
        if self.y.shape[0] == 0:
            return True
        return bool(np.all(self.y == cand_label))

    # ------------------------------------------------------------------
    # Gram-maintenance policy (adjustment 4)
    # ------------------------------------------------------------------

    def _maintain_gram(self, t):
        """Whether to keep the Gram matrix at bag size ``t``."""
        if self.dual == "dual":
            return True
        return t <= (self.X.shape[1] if self.X is not None else 0)

    def _should_use_dual(self, t, d, has_G):
        if self.dual == "primal":
            return False
        if self.dual == "dual":
            return has_G
        return has_G and t < d

    # ------------------------------------------------------------------
    # Solvers (dispatch to the pure / Numba kernels)
    # ------------------------------------------------------------------

    def _solve_binary(self, X, z, warm, G_aug):
        """Solve the binary MLE on the augmented bag. Returns ``(w, b, conv)``."""
        t, d = X.shape
        w0 = warm[0] if warm is not None else np.zeros(d)
        b0 = warm[1] if warm is not None else 0.0
        if self._should_use_dual(t, d, G_aug is not None):
            beta, b, conv = self._binary_dual(G_aug, z, (w0, b0))
            w = X.T @ beta
            return w, b, conv
        if self._use_numba:
            return _newton_binary_primal_numba(X, z, self.a, w0, b0, self.newton_tol, self.newton_max_iter)
        return _newton_binary_primal_impl(X, z, self.a, w0, b0, self.newton_tol, self.newton_max_iter)

    def _binary_dual(self, G, z, warm):
        t = G.shape[0]
        # Warm-start in the dual: project the primal warm start onto the
        # representer form (least-squares beta for w0 = X^T beta).
        beta0 = np.zeros(t)
        b0 = warm[1] if warm is not None else 0.0
        if self._use_numba:
            return _newton_binary_dual_numba(G, z, self.a, beta0, b0, self.newton_tol, self.newton_max_iter)
        return _newton_binary_dual_impl(G, z, self.a, beta0, b0, self.newton_tol, self.newton_max_iter)

    def _solve_multiclass(self, X, yidx, K, warm, G_aug):
        """Solve the full-K softmax MLE. Returns ``(W, b, conv)``."""
        t, d = X.shape
        W0 = warm[0] if warm is not None else np.zeros((K, d))
        b0 = warm[1] if warm is not None else np.zeros(K)
        if self._should_use_dual(t, d, G_aug is not None):
            Gamma, b, conv = self._softmax_dual(G_aug, yidx, K, (W0, b0))
            W = Gamma.T @ X
            return W, b, conv
        if self._use_numba:
            return _newton_softmax_primal_numba(X, yidx, K, self.a, W0, b0, self.newton_tol, self.newton_max_iter)
        return _newton_softmax_primal_impl(X, yidx, K, self.a, W0, b0, self.newton_tol, self.newton_max_iter)

    def _softmax_dual(self, G, yidx, K, warm):
        t = G.shape[0]
        Gamma0 = np.zeros((t, K))
        b0 = warm[1] if warm is not None else np.zeros(K)
        if self._use_numba:
            return _newton_softmax_dual_numba(G, yidx, K, self.a, Gamma0, b0, self.newton_tol, self.newton_max_iter)
        return _newton_softmax_dual_impl(G, yidx, K, self.a, Gamma0, b0, self.newton_tol, self.newton_max_iter)

    # ------------------------------------------------------------------
    # Scores
    # ------------------------------------------------------------------

    def _binary_scores(self, X, z, w, b):
        s = X @ w + b
        if self.nonconformity == "margin":
            return -z * s
        return np.logaddexp(0.0, -z * s)

    def _multiclass_scores(self, X, yidx, K, W, b):
        Z = X @ W.T + b
        Zmax = np.max(Z, axis=1)
        logsumexp = Zmax + np.log(np.sum(np.exp(Z - Zmax[:, None]), axis=1))
        return logsumexp - Z[np.arange(X.shape[0]), yidx]

    # ------------------------------------------------------------------
    # Gram construction
    # ------------------------------------------------------------------

    def _build_augmented_gram(self, x):
        """Return the (n+1, n+1) Gram of the augmented bag, or None."""
        if self.G is None:
            return None
        n = self.G.shape[0]
        g = self.X @ x
        kappa = float(x @ x)
        G_aug = np.empty((n + 1, n + 1))
        G_aug[:n, :n] = self.G
        G_aug[:n, n] = g
        G_aug[n, :n] = g
        G_aug[n, n] = kappa
        return G_aug

    def _extend_gram(self, x):
        """Extend the stored Gram matrix with a new row/col (in place)."""
        if self.G is None:
            return
        n = self.G.shape[0]
        g = self.X @ x
        kappa = float(x @ x)
        G_new = np.empty((n + 1, n + 1))
        G_new[:n, :n] = self.G
        G_new[:n, n] = g
        G_new[n, :n] = g
        G_new[n, n] = kappa
        self.G = G_new

    # ------------------------------------------------------------------
    # Learning
    # ------------------------------------------------------------------

    def learn_initial_training_set(self, X: NDArray[np.floating[Any]], y: NDArray[Any]) -> None:
        """Store the initial training bag and (re)build the Gram matrix."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        y = np.asarray(y)
        if self._label_space_fixed:
            unknown = set(np.unique(y)) - set(self.label_space)
            if unknown:
                raise ValueError(f"Labels {sorted(unknown)} not in declared label_space {self.label_space.tolist()}")
        elif self.label_space is None:
            self.label_space = np.unique(y)
        else:
            self.label_space = np.sort(np.unique(np.concatenate([self.label_space, np.unique(y)])))

        self.X = X.copy()
        self.y = y.copy()

        # Reservoir pruning: seed from a uniform random subset of the initial bag.
        if self._reservoir is not None:
            n = self.X.shape[0]
            self._reservoir_n_seen = n
            if n > self.budget:
                if self.pruning == "reservoir":
                    keep = np.sort(self.rnd_gen.choice(n, size=self.budget, replace=False))
                else:  # window
                    keep = np.arange(n - self.budget, n)
                self.X = self.X[keep]
                self.y = self.y[keep]

        # (Re)build the Gram matrix on the retained bag.
        self.G = self.X @ self.X.T if self._maintain_gram(self.X.shape[0]) else None
        # Invalidate the candidate cache (the bag changed). The warm start is
        # reset to zeros (a valid cold-start) so that it is always a well-formed
        # tuple (never None/NaN) and serialises cleanly.
        self._candidate_cache = None
        d = self.X.shape[1]
        K = self._n_labels()
        if K == 2:
            self.w_base = (np.zeros(d), 0.0)
        elif K > 2:
            self.w_base = (np.zeros((K, d)), np.zeros(K))
        else:
            self.w_base = None

    def learn_one(self, x: NDArray[np.floating[Any]], y: Any, precomputed: dict | None = None) -> None:
        """Learn a single new example.

        If ``precomputed`` (from a prior :meth:`predict` with
        ``return_update=True``) or the implicit candidate cache matches ``x``,
        the converged MLE for the augmented bag is already known, so the warm
        start is updated with **zero** extra solves.
        """
        x = np.atleast_1d(x).ravel()

        # Pruning: decide accept/evict *before* touching state.
        if self._reservoir is not None:
            self._reservoir_n_seen += 1
            eviction = self._reservoir.decide(self._reservoir_n_seen)
        else:
            eviction = -1

        # Enforce label-space policy.
        if self._label_space_fixed:
            if y not in self.label_space:
                raise ValueError(f"Label {y} not in declared label_space {self.label_space.tolist()}")
        elif self.label_space is None:
            self.label_space = np.array([y])
        elif y not in self.label_space:
            self.label_space = np.sort(np.append(self.label_space, y))

        # Discard: reservoir at capacity and this example lost the draw.
        if eviction is None:
            self._candidate_cache = None
            return

        # --- Cache hit (adjustment 3): reuse the converged MLE, zero solves. ---
        cache = precomputed if precomputed is not None else self._candidate_cache
        hit = cache is not None and np.array_equal(cache["x"], x) and y in cache.get("weights", {})
        if hit:
            self.w_base = cache["weights"][y]  # may be None (degenerate) -> zeros below

        # Extend the Gram matrix from the *old* bag (before appending x), so the
        # new row/col is [X_old x; x^T X_old, x^T x].
        t_new = 0 if self.X is None else self.X.shape[0] + 1
        maintain = self._maintain_gram(t_new)
        if maintain and self.G is not None:
            self._extend_gram(x)  # incremental (uses the old self.X)
        elif not maintain:
            self.G = None

        # Append the example.
        if self.X is None:
            self.X = x.reshape(1, -1)
            self.y = np.array([y])
        else:
            self.X = np.vstack([self.X, x.reshape(1, -1)])
            self.y = np.append(self.y, y)

        # If the Gram was not maintained incrementally (first example, or the
        # transition into the t <= d regime), (re)build it on the full bag.
        if maintain and self.G is None:
            self.G = self.X @ self.X.T

        # Pruning eviction: drop row/col i of G, row i of X, element i of y.
        if eviction >= 0:
            i = eviction
            if self.G is not None:
                self.G = _evict_distance_matrix(self.G, i)
            self.X = np.delete(self.X, i, axis=0)
            self.y = np.delete(self.y, i)
            # An eviction changes *which* examples are in the bag, so the warm
            # start is stale; invalidate it.
            self.w_base = None

        # If the label space grew (K changed), the parameterisation changed
        # dimension; invalidate the warm start (adjustment 5).
        if not hit:
            self.w_base = None

        # A degenerate warm start is stored as zeros (never None/NaN) so the
        # solver never reads garbage (adjustment 2).
        if self.w_base is None and self.X is not None and self.X.shape[0] > 0:
            d = self.X.shape[1]
            K = self._n_labels()
            if K == 2:
                self.w_base = (np.zeros(d), 0.0)
            elif K > 2:
                self.w_base = (np.zeros((K, d)), np.zeros(K))

        # Invalidate the candidate cache (the bag changed).
        self._candidate_cache = None

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def _candidate_p_values(self, x, tau, G_aug):
        """Compute the per-label p-values and the per-label MLE cache for ``x``."""
        p_values = {}
        weights = {}
        X_aug = self.X_aug(x)  # computed once, shared by all K candidates
        binary = self._n_labels() == 2
        for label in self.label_space:
            if self._is_degenerate(label):
                p_values[label] = tau
                weights[label] = None
                continue
            if binary:
                y_aug = np.append(self.y, label)
                z_aug = self._labels_to_z(y_aug)
                w, b, _conv = self._solve_binary(X_aug, z_aug, self.w_base, G_aug)
                scores = self._binary_scores(X_aug, z_aug, w, b)
                weights[label] = (w, b)
            else:
                y_aug = np.append(self.y, label)
                yidx_aug = self._labels_to_idx(y_aug)
                K = self._n_labels()
                W, b, _conv = self._solve_multiclass(X_aug, yidx_aug, K, self.w_base, G_aug)
                scores = self._multiclass_scores(X_aug, yidx_aug, K, W, b)
                weights[label] = (W, b)
            p_values[label] = self._rank_pvalues(scores, tau)
        return p_values, weights

    def X_aug(self, x):
        """The augmented feature matrix (train + x)."""
        if self.X is None:
            return x.reshape(1, -1)
        return np.vstack([self.X, x.reshape(1, -1)])

    def _rank_pvalues(self, scores, tau):
        if self._use_numba:
            return float(_rank_pvalues_numba(np.ascontiguousarray(scores), tau))
        return float(_rank_pvalues_impl(scores, tau))

    def predict(
        self,
        x: NDArray[np.floating[Any]],
        epsilon: float | NDArray[np.floating[Any]] | None = None,
        return_p_values: bool = False,
        return_update: bool = False,
        verbose: int = 0,
    ) -> ConformalPredictionSet | MultiLevelPredictionSet:
        r"""Compute the conformal prediction set for object ``x``.

        For each candidate label the exactly-converged MLE is solved on the
        augmented bag and the nonconformity scores yield a conformal p-value;
        labels with p-value above ``epsilon`` form the set.

        Parameters
        ----------
        x : ndarray of shape (d,)
            Test object.
        epsilon : float, array-like, or None
            Significance level(s). If None, uses ``self.epsilon``.
        return_p_values : bool, default False
            If True, also return the ``{label: p_value}`` dict.
        return_update : bool, default False
            If True, also return the candidate cache (a dict) to reuse in a
            subsequent :meth:`learn_one`.
        verbose : int, default 0
            Verbosity level (unused).

        Returns
        -------
        DiscretePredictionSet or MultiLevelPredictionSet, optionally followed by
        the p-value dict and/or the candidate cache.
        """
        if epsilon is None:
            epsilon = self.epsilon
        x = np.atleast_1d(x).ravel()
        tau = self.rnd_gen.uniform()

        if self.label_space is None or self.X is None or self.y.shape[0] == 0:
            # No training data: every known label has p-value tau (so the set is
            # the whole label space); if no label space is known, the set is empty.
            if self.label_space is None:
                p_values = {}
                if hasattr(epsilon, "__iter__"):
                    Gamma = MultiLevelPredictionSet({eps: DiscretePredictionSet(np.array([]), eps) for eps in epsilon})
                else:
                    Gamma = DiscretePredictionSet(np.array([]), epsilon)
            else:
                p_values = {label: tau for label in self.label_space}
                Gamma = self._compute_Gamma(p_values, epsilon)
            if return_update:
                return (Gamma, p_values, None) if return_p_values else (Gamma, None)
            return (Gamma, p_values) if return_p_values else Gamma

        # K=1: only one possible label; the p-value is always tau.
        if self._n_labels() == 1:
            p_values = {self.label_space[0]: tau}
            Gamma = self._compute_Gamma(p_values, epsilon)
            if return_update:
                return (Gamma, p_values, None) if return_p_values else (Gamma, None)
            return (Gamma, p_values) if return_p_values else Gamma

        G_aug = self._build_augmented_gram(x)
        p_values, weights = self._candidate_p_values(x, tau, G_aug)
        Gamma = self._compute_Gamma(p_values, epsilon)
        self._candidate_cache = {"x": x, "weights": weights, "p_values": p_values}

        if return_update:
            cache = self._candidate_cache
            if return_p_values:
                return Gamma, p_values, cache
            return Gamma, cache
        if return_p_values:
            return Gamma, p_values
        return Gamma

    def compute_p_value(self, x, y, return_update: bool = False):
        """Compute the conformal p-value for a single (x, y) pair."""
        x = np.atleast_1d(x).ravel()
        tau = self.rnd_gen.uniform()

        if self.X is None or self.y.shape[0] == 0:
            return (tau, None) if return_update else tau

        G_aug = self._build_augmented_gram(x)
        if self._is_degenerate(y):
            p_value = tau
            weight = None
        else:
            binary = self._n_labels() == 2
            if binary:
                y_aug = np.append(self.y, y)
                z_aug = self._labels_to_z(y_aug)
                w, b, _conv = self._solve_binary(self.X_aug(x), z_aug, self.w_base, G_aug)
                scores = self._binary_scores(self.X_aug(x), z_aug, w, b)
                weight = (w, b)
            else:
                y_aug = np.append(self.y, y)
                yidx_aug = self._labels_to_idx(y_aug)
                K = self._n_labels()
                W, b, _conv = self._solve_multiclass(self.X_aug(x), yidx_aug, K, self.w_base, G_aug)
                scores = self._multiclass_scores(self.X_aug(x), yidx_aug, K, W, b)
                weight = (W, b)
            p_value = self._rank_pvalues(scores, tau)

        if return_update:
            return p_value, {"x": x, "weights": {y: weight}, "p_values": {y: p_value}}
        return p_value


# ---------------------------------------------------------------------------
# Mondrian tree / forest conformal classifiers
# ---------------------------------------------------------------------------


class ConformalMondrianTreeClassifier(_MondrianClassifierInspection, ConformalClassifier):
    """Conformal predictor using Mondrian trees.

    A full (transductive) conformal predictor. At each prediction step the tree
    is rebuilt from the augmented bag {train ∪ (x_test, y_cand)}, guaranteeing
    exact validity under exchangeability (ALRW2 §2.2.9).

    The nonconformity measure is (Leaf-Local Laplace Smoothing):

        α_i = 1 - (C_{leaf(x_i), y_i} + λ) / (N_leaf(x_i) + K * λ)

    where C_{leaf, k} is the count of class k in the leaf, N_leaf is the
    number of training points in the leaf, K is the number of classes, and
    λ (`lambda_`) is the Laplace smoothing parameter (default 1.0). This
    eliminates the discrete ties of raw fractions while confining the
    transductive delta strictly to leaf_star (O(1) blast radius).

    Parameters
    ----------
    lifetime : float or {'sqrt_n', 'density', 'adaptive'}
        Depth budget L for the Mondrian tree. Splits occur at times sampled
        from Exp(sum of feature ranges). A split is created only if its
        cumulative time is below L; otherwise the node becomes a leaf.

        Can also be a string for unsupervised automatic tuning (only X is
        used; labels are never accessed):

        - ``'sqrt_n'``: descend the master tree toward the test point and
          halt when the leaf count drops to ≤ √n. Coarsens the partition in
          sparse regions.
        - ``'density'``: sweep all split events of a master tree and choose
          the τ that maximises the histogram log-likelihood
          Σ_leaf n_leaf · log(n_leaf / V_leaf). Adapts to feature density.
        - ``'adaptive'``: the minimax-optimal rate of Mourtada et al. (2020),
          λ* = n^{1/(d+2)}, where n is the bag size and d the feature
          dimension. Closed-form; no master tree is grown.

        **Effect on prediction quality:**
        - Too small (e.g. 0.01): almost no splits → one big leaf → NCM is
          just the global class frequency → very weak discrimination.
        - Too large (e.g. np.inf): splits until every leaf is a singleton →
          NCM is 0 for every point → p-values are all equal (τ) → prediction
          sets are either full or empty, with no discrimination.
        - Well-chosen (default 1.0): leaves contain a handful of points,
          NCMs vary meaningfully, prediction sets are informative.

        **Scaling guidance:** `lifetime` is in the same units as the sum of
        feature ranges. For standardised data (zero mean, unit variance)
        a value of 1–5 is a reasonable starting range. For raw (unstandardised)
        features with large ranges (e.g. pixel values 0–255) you may need
        lifetime in the hundreds. When in doubt, standardise your features
        first and use the default.
    lambda_ : float
        Laplace smoothing parameter λ. Controls the strength of the uniform
        prior added to each leaf's class counts. Default 1.0 (standard Laplace).
        Larger values push NCMs towards 1 - 1/K (uniform), reducing the
        influence of small leaves. Set to 0.0 to recover raw fraction NCMs.
    label_space : array-like, optional
        Set of possible labels. If None, inferred from training data.
    epsilon : float
        Default significance level for predictions.
    rnd_state : int, optional
        Seed for reproducible tree construction.
    verbose : int
        Verbosity level (0 = silent).
    max_depth : int or None
        Hard depth cap. Nodes at depth >= max_depth become leaves regardless
        of remaining lifetime. None = no cap.
    min_samples_leaf : int
        Minimum number of points allowed in each leaf (label-independent spatial
        truncation that prevents test-point isolation into empty/pure leaves).
        Default 1.
    feature_weights : {'variance'} or array-like of shape (d,) or None
        Unsupervised feature importance for split dimension sampling. Labels
        are never accessed.

        - ``None`` (default): uniform — standard isotropic Mondrian.
        - ``'variance'``: split probabilities ∝ population variance per
          feature. High-variance dimensions are sampled more often.
        - array of shape (d,): explicit non-negative weights (normalised
          internally; need not sum to 1).

    Attributes
    ----------
    X : ndarray of shape (n, d)
        Training feature array.
    y : ndarray of shape (n,)
        Training labels.
    label_space : ndarray
        Sorted unique labels.
    label_to_idx : dict
        Mapping from label to integer index 0..K-1.
    rnd_gen : numpy.random.Generator
        Random generator instance.
    """

    _SAVE_PARAMS: tuple = (
        "lifetime", "lambda_", "label_space", "epsilon", "rnd_state",
        "verbose", "max_depth", "min_samples_leaf", "feature_weights", "online",
    )
    _SAVE_STATE: tuple = ("X", "y", "label_to_idx", "label_space", "_online_tree")

    def __init__(
        self,
        lifetime: float | str = 1.0,
        lambda_: float = 1.0,
        label_space: NDArray | None = None,
        epsilon: float = 0.1,
        rnd_state: int | None = None,
        verbose: int = 0,
        max_depth: int | None = None,
        min_samples_leaf: int = 1,
        feature_weights: str | NDArray | None = None,
        online: bool = False,
    ):
        if max_depth is not None and (not isinstance(max_depth, int) or max_depth < 0):
            raise ValueError("max_depth must be a non-negative integer or None")
        if not isinstance(min_samples_leaf, int) or min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be a positive integer")
        if isinstance(lifetime, str) and lifetime not in ("sqrt_n", "density", "adaptive"):
            raise ValueError(
                f"Unknown lifetime string {lifetime!r}. "
                "Recognised values: 'sqrt_n', 'density', 'adaptive'."
            )
        if isinstance(feature_weights, str) and feature_weights not in ("variance",):
            raise ValueError(
                f"Unknown feature_weights string {feature_weights!r}. "
                "Recognised value: 'variance'."
            )
        if online:
            if not isinstance(lifetime, (int, float)):
                raise ValueError(
                    "online=True requires a fixed float lifetime; string/auto-tuned "
                    "lifetimes recompute a master tree per step and are batch-only."
                )
            if max_depth is not None:
                raise ValueError(
                    "online=True requires max_depth=None (the projective Mondrian regime)."
                )
            if min_samples_leaf > 1:
                raise ValueError(
                    "online=True with min_samples_leaf>1 is not yet supported: the "
                    "projective Mondrian extension (ExtendMondrianBlock) is only "
                    "valid for the uncapped process. Use min_samples_leaf=1 for "
                    "online mode, or online=False (batch) for min_samples_leaf>1."
                )
        super().__init__(epsilon=epsilon)
        self.lifetime = lifetime
        self.feature_weights = feature_weights
        self.lambda_ = lambda_
        self.label_space = label_space
        self.rnd_state = rnd_state
        self.verbose = verbose
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.online = online

        self.X = None
        self.y = None
        self.label_to_idx = None
        self.rnd_gen = np.random.default_rng(rnd_state)
        self._last_tree = None
        self._online_tree = None
        self._pending_tree = None  # extension scored by the last predict (online)

    def learn_initial_training_set(self, X: NDArray, y: NDArray) -> None:
        """Batch training phase.

        Args:
            X: Training features (n, d)
            y: Training labels (n,) — any hashable values
        """
        X = np.asarray(X)
        y = np.asarray(y)

        if X.shape[0] == 0:
            raise ValueError("Training set cannot be empty")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have same length")

        self.X = X.copy()
        self.y = y.copy()

        # Infer or validate label space
        if self.label_space is None:
            self.label_space = np.unique(y)
        else:
            self.label_space = np.asarray(self.label_space)

        # Build label-to-index mapping
        self.label_to_idx = {label: idx for idx, label in enumerate(self.label_space)}

        if self.online:
            self._online_tree = MondrianTree.grow(
                self.X, self.rnd_gen,
                lifetime=self.lifetime, feature_weights=self.feature_weights,
            )

        if self.verbose >= 1:
            print(
                f"[MondrianTree] Initialized with {X.shape[0]} training points, "
                f"{X.shape[1]} dimensions, {len(self.label_space)} classes"
            )

    def learn_one(self, x: NDArray, y: Any, precomputed: dict | None = None) -> None:
        """Online learning step.

        Args:
            x: New feature vector (d,) or (1, d)
            y: New label (any hashable value in label_space)
            precomputed: Update dict from ``predict(..., return_update=True)`` (or
                ``compute_p_value(..., return_update=True)``) for this same ``x``.
                In online mode, if it carries the extension that scored ``x`` the
                persisted tree becomes that exact extension, so the realised
                stream is a single consistent Mondrian process (exact online
                validity). Without it — or if it is stale — a fresh ``extend`` is
                drawn. The last ``predict`` is also cached, so the plain
                ``predict(x)`` → ``learn_one(x, y)`` loop reuses it automatically.
        """
        x = np.asarray(x).ravel()

        if self.X is None:
            raise ValueError("Must call learn_initial_training_set first")

        if x.shape[0] != self.X.shape[1]:
            raise ValueError(f"Feature dimension mismatch: got {x.shape[0]}, expected {self.X.shape[1]}")

        if y not in self.label_to_idx:
            # New label encountered
            new_idx = len(self.label_space)
            self.label_space = np.append(self.label_space, y)
            self.label_to_idx[y] = new_idx

        self.X = np.vstack([self.X, x])
        self.y = np.append(self.y, y)
        if self.online:
            cand = precomputed.get("online_tree") if precomputed else None
            if not self._is_consistent_extension(cand, x):
                cand = getattr(self, "_pending_tree", None)
            self._pending_tree = None
            self._online_tree = (
                cand
                if self._is_consistent_extension(cand, x)
                else self._online_tree.extend(x, self.rnd_gen)
            )

    def _is_consistent_extension(self, cand, x) -> bool:
        """True iff ``cand`` is the persisted online tree extended by exactly ``x``.

        Guards reuse of a scored extension: a stale one (the base has advanced
        since it was scored) fails the row-count/last-row check, so a fresh
        ``extend`` is drawn instead.
        """
        return (
            cand is not None
            and self._online_tree is not None
            and cand.X.shape[0] == self._online_tree.X.shape[0] + 1
            and np.array_equal(cand.X[-1], np.asarray(x, dtype=float).ravel())
        )

    def predict(
        self,
        x: NDArray,
        epsilon: float | NDArray | None = None,
        return_p_values: bool = False,
        return_update: bool = False,
    ) -> ConformalPredictionSet | MultiLevelPredictionSet | tuple:
        """Make conformal prediction.

        Rebuilds the tree from the augmented bag [X, y, x, ?] where ? ranges
        over label_space. For each candidate label, computes nonconformity
        scores and p-values.

        Args:
            x: Test feature vector (d,) or (1, d)
            epsilon: Significance level(s). If None, uses self.epsilon.
                     Can be scalar or array-like.
            return_p_values: If True, also return dict of p-values keyed by label.
            return_update: If True, also return dict with tree info for efficiency.

        Returns:
            ConformalPredictionSet: If epsilon is scalar and neither flag is True
            MultiLevelPredictionSet: If epsilon is array-like
            Tuple: If return_p_values or return_update flag is set
        """
        x = np.asarray(x).ravel()

        if self.X is None:
            raise ValueError("Must call learn_initial_training_set first")

        if x.shape[0] != self.X.shape[1]:
            raise ValueError(f"Feature dimension mismatch: got {x.shape[0]}, expected {self.X.shape[1]}")

        if epsilon is None:
            epsilon = self.epsilon

        # Form augmented feature matrix (same for all candidates)
        X_aug = np.vstack([self.X, x])
        n = self.X.shape[0]
        n_total = n + 1
        K = len(self.label_space)

        # Build the Mondrian partition from the augmented bag (unsupervised in X).
        if self.online:
            ext_tree = self._online_tree.extend(x, self.rnd_gen)
            self._pending_tree = ext_tree
            tree = ext_tree.root
        else:
            self._pending_tree = None
            tree = MondrianTree.grow(
                X_aug,
                self.rnd_gen,
                lifetime=self.lifetime,
                x_test=x,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                feature_weights=self.feature_weights,
                verbose=self.verbose,
            ).root

        # Find leaf containing test point (index n in X_aug)
        leaf_star = _find_leaf(tree, X_aug[n])

        # Base state: assign training-only counts (test point excluded from counts)
        _assign_counts(tree, self.y, self.label_to_idx, K, n_train=n)

        n_star = leaf_star.n_points()  # leaf size including test point's structural slot
        n_star_train = n_star - 1  # training-only count in leaf_star
        c = leaf_star.counts.copy()  # training-only class counts per class, shape (K,)

        # Leaf-Local Laplace Smoothing
        LAMBDA = self.lambda_
        base_ncm = np.empty(n)
        for leaf in _collect_leaves(tree):
            n_leaf = leaf.n_points()
            has_test = int(n) in leaf.indices
            n_train_leaf = n_leaf - 1 if has_test else n_leaf
            denom = n_train_leaf + K * LAMBDA
            for idx in leaf.indices:
                if idx >= n:
                    continue  # skip the test point's structural slot
                yi = self.label_to_idx[self.y[idx]]
                base_ncm[idx] = 1.0 - (leaf.counts[yi] + LAMBDA) / denom

        # ncm_test[k]: test point's NCM under candidate label k (Laplace)
        denom_test = n_star_train + 1.0 + K * LAMBDA
        ncm_test = 1.0 - (c + 1.0 + LAMBDA) / denom_test  # shape (K,)

        # Vectorised (K, n) broadcast: compare all training NCMs against all ncm_test[k]
        _TOL = 1e-9
        diff = base_ncm[np.newaxis, :] - ncm_test[:, np.newaxis]  # (K, n)
        gt = np.sum(diff > _TOL, axis=1).astype(np.int64)  # (K,)
        eq = np.sum(np.abs(diff) <= _TOL, axis=1).astype(np.int64)  # (K,)

        # Delta correction: O(K²) — only leaf_star training points are affected.
        # Under candidate k, both numerator (if j==k) and denominator change.
        # All c[j] points of class j have identical base and actual NCMs.
        denom_base_star = n_star_train + K * LAMBDA
        for j in range(K):
            if c[j] == 0:
                continue
            base_j = 1.0 - (c[j] + LAMBDA) / denom_base_star
            count_j = int(c[j])
            for k in range(K):
                actual_j = 1.0 - (c[j] + LAMBDA + (1.0 if j == k else 0.0)) / denom_test
                ncm_test_k = ncm_test[k]
                # Classify base_j vs ncm_test_k
                if base_j > ncm_test_k + _TOL:
                    before = 0  # GT
                elif abs(base_j - ncm_test_k) <= _TOL:
                    before = 1  # EQ
                else:
                    before = 2  # LT
                # Classify actual_j vs ncm_test_k
                if actual_j > ncm_test_k + _TOL:
                    after = 0
                elif abs(actual_j - ncm_test_k) <= _TOL:
                    after = 1
                else:
                    after = 2
                if before == after:
                    continue
                if before == 0 and after == 1:
                    gt[k] -= count_j
                    eq[k] += count_j
                elif before == 0 and after == 2:
                    gt[k] -= count_j
                elif before == 1 and after == 2:
                    eq[k] -= count_j
                elif before == 1 and after == 0:
                    eq[k] -= count_j
                    gt[k] += count_j
                elif before == 2 and after == 1:
                    eq[k] += count_j
                elif before == 2 and after == 0:
                    gt[k] += count_j

        eq += 1  # test point always EQ to itself
        tau = self.rnd_gen.uniform(0, 1)
        p_values_arr = (gt + tau * eq) / n_total
        p_values = {label: float(p_values_arr[ki]) for ki, label in enumerate(self.label_space)}

        # Construct prediction set(s)
        result = self._compute_Gamma(p_values, epsilon)

        # Cache the tree for inspection utilities
        self._last_tree = tree

        # Handle return flags
        if return_update and return_p_values:
            return result, p_values, {"tree": tree, "leaf_star": leaf_star, "online_tree": self._pending_tree}
        elif return_p_values:
            return result, p_values
        elif return_update:
            return result, {"tree": tree, "leaf_star": leaf_star, "online_tree": self._pending_tree}
        else:
            return result

    def compute_p_value(self, x: NDArray, y: Any, return_update: bool = False) -> float | tuple[float, dict]:
        """Compute p-value for a single candidate label.

        Args:
            x: Test feature vector (d,)
            y: Candidate label
            return_update: If True, also return dict with tree info

        Returns:
            P-value (float) or (p-value, dict) if return_update=True
        """
        x = np.asarray(x).ravel()

        if y not in self.label_to_idx:
            raise ValueError(f"Label {y} not in label_space")

        # Build augmented dataset
        X_aug = np.vstack([self.X, x])
        n = self.X.shape[0]
        n_total = n + 1
        K = len(self.label_space)
        label_idx = self.label_to_idx[y]

        # Build the Mondrian partition from the augmented bag (unsupervised in X).
        if self.online:
            ext_tree = self._online_tree.extend(x, self.rnd_gen)
            self._pending_tree = ext_tree
            tree = ext_tree.root
        else:
            self._pending_tree = None
            tree = MondrianTree.grow(
                X_aug,
                self.rnd_gen,
                lifetime=self.lifetime,
                x_test=X_aug[n],
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                feature_weights=self.feature_weights,
                verbose=self.verbose,
            ).root

        # Find leaf and assign training-only counts
        leaf_star = _find_leaf(tree, X_aug[n])
        _assign_counts(tree, self.y, self.label_to_idx, K, n_train=n)

        n_star = leaf_star.n_points()
        n_star_train = n_star - 1
        c = leaf_star.counts.copy()

        # Leaf-Local Laplace Smoothing
        LAMBDA = self.lambda_
        denom_test = n_star_train + 1.0 + K * LAMBDA
        ncm_test_k = 1.0 - (float(c[label_idx]) + 1.0 + LAMBDA) / denom_test

        # Build base_ncm for all training points (Laplace)
        base_ncm = np.empty(n)
        for leaf in _collect_leaves(tree):
            n_leaf = leaf.n_points()
            has_test = int(n) in leaf.indices
            n_train_leaf = n_leaf - 1 if has_test else n_leaf
            denom = n_train_leaf + K * LAMBDA
            for idx in leaf.indices:
                if idx >= n:
                    continue
                yi = self.label_to_idx[self.y[idx]]
                base_ncm[idx] = 1.0 - (leaf.counts[yi] + LAMBDA) / denom

        _TOL = 1e-9
        diff = base_ncm - ncm_test_k
        gt = int(np.sum(diff > _TOL))
        eq = int(np.sum(np.abs(diff) <= _TOL))

        # Delta correction: O(K) — for each class j in leaf_star
        denom_base_star = n_star_train + K * LAMBDA
        for j in range(K):
            if c[j] == 0:
                continue
            base_j = 1.0 - (c[j] + LAMBDA) / denom_base_star
            actual_j = 1.0 - (c[j] + LAMBDA + (1.0 if j == label_idx else 0.0)) / denom_test
            if base_j > ncm_test_k + _TOL:
                before = 0
            elif abs(base_j - ncm_test_k) <= _TOL:
                before = 1
            else:
                before = 2
            if actual_j > ncm_test_k + _TOL:
                after = 0
            elif abs(actual_j - ncm_test_k) <= _TOL:
                after = 1
            else:
                after = 2
            if before == after:
                continue
            count_j = int(c[j])
            if before == 0 and after == 1:
                gt -= count_j
                eq += count_j
            elif before == 0 and after == 2:
                gt -= count_j
            elif before == 1 and after == 2:
                eq -= count_j
            elif before == 1 and after == 0:
                eq -= count_j
                gt += count_j
            elif before == 2 and after == 1:
                eq += count_j
            elif before == 2 and after == 0:
                gt += count_j

        eq += 1  # test point always EQ to itself
        tau = self.rnd_gen.uniform(0, 1)
        p_val = float((gt + tau * eq) / n_total)

        # Cache the tree for inspection utilities
        self._last_tree = tree

        if return_update:
            return p_val, {"tree": tree, "leaf_star": leaf_star, "online_tree": self._pending_tree}
        else:
            return p_val


class ConformalMondrianForestClassifier(_MondrianClassifierInspection, ConformalClassifier):
    """Conformal predictor using Mondrian forests (ensembles of Mondrian trees).

    A full (transductive) conformal predictor that builds T Mondrian trees per
    prediction step from the same augmented bag but with different random seeds.
    The ensemble averages per-tree leaf posteriors, reducing variance while
    maintaining exact validity (average of invariant predictors is invariant).

    The nonconformity measure is (Leaf-Local Laplace, averaged):

        α_i = 1 - (1/T) Σ_t (C_{leaf_t(x_i), y_i} + λ) / (N_leaf_t(x_i) + K * λ)

    where the sum averages the Laplace-smoothed class posterior for label y_i
    across all T trees. This smooths predictions, reduces discrete ties, and
    produces smaller (more efficient) prediction sets than a single tree.

    Parameters
    ----------
    n_trees : int
        Number of Mondrian trees in the forest. Default: 10. Larger values
        reduce variance but increase computation per predict.
    lifetime : float or {'sqrt_n', 'density', 'adaptive'}
        Depth budget L for each tree (see `ConformalMondrianTreeClassifier`).
        Default: 1.0. String values auto-tune unsupervised; ``'adaptive'``
        uses the minimax rate n^{1/(d+2)}.
    lambda_ : float
        Laplace smoothing parameter λ (see `ConformalMondrianTreeClassifier`).
        Default: 1.0.
    label_space : array-like, optional
        Set of possible labels. If None, inferred from training data.
    epsilon : float
        Default significance level for predictions.
    rnd_state : int, optional
        Seed for reproducible forest construction.
    verbose : int
        Verbosity level (0 = silent).

    Attributes
    ----------
    X : ndarray of shape (n, d)
        Training feature array.
    y : ndarray of shape (n,)
        Training labels.
    label_space : ndarray
        Sorted unique labels.
    label_to_idx : dict
        Mapping from label to integer index 0..K-1.
    rnd_gen : numpy.random.Generator
        Root random generator instance.
    """

    _SAVE_PARAMS: tuple = (
        "n_trees", "lifetime", "lambda_", "label_space", "epsilon",
        "rnd_state", "verbose", "n_jobs", "max_depth", "min_samples_leaf", "online",
    )
    _SAVE_STATE: tuple = ("X", "y", "label_to_idx", "label_space", "_forest")

    def __init__(
        self,
        n_trees: int = 10,
        lifetime: float | str = 1.0,
        lambda_: float = 1.0,
        label_space: NDArray | None = None,
        epsilon: float = 0.1,
        rnd_state: int | None = None,
        verbose: int = 0,
        n_jobs: int = 1,
        max_depth: int | None = None,
        min_samples_leaf: int = 1,
        online: bool = False,
    ):
        if max_depth is not None and (not isinstance(max_depth, int) or max_depth < 0):
            raise ValueError("max_depth must be a non-negative integer or None")
        if not isinstance(min_samples_leaf, int) or min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be a positive integer")
        if isinstance(lifetime, str) and lifetime not in ("sqrt_n", "density", "adaptive"):
            raise ValueError(
                f"Unknown lifetime string {lifetime!r}. "
                "Recognised values: 'sqrt_n', 'density', 'adaptive'."
            )
        if online:
            if not isinstance(lifetime, (int, float)):
                raise ValueError(
                    "online=True requires a fixed float lifetime; string/auto-tuned "
                    "lifetimes recompute a master tree per step and are batch-only."
                )
            if max_depth is not None:
                raise ValueError(
                    "online=True requires max_depth=None (the projective Mondrian regime)."
                )
            if min_samples_leaf > 1:
                raise ValueError(
                    "online=True with min_samples_leaf>1 is not yet supported: the "
                    "projective Mondrian extension (ExtendMondrianBlock) is only "
                    "valid for the uncapped process. Use min_samples_leaf=1 for "
                    "online mode, or online=False (batch) for min_samples_leaf>1."
                )
        super().__init__(epsilon=epsilon)
        self.n_trees = n_trees
        self.lifetime = lifetime
        self.lambda_ = lambda_
        self.label_space = label_space
        self.rnd_state = rnd_state
        self.verbose = verbose
        self.n_jobs = n_jobs
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.online = online

        self.X = None
        self.y = None
        self.label_to_idx = None
        self.rnd_gen = np.random.default_rng(rnd_state)
        self._last_tree = None
        self._last_seeds = None
        self._last_x = None
        self._forest = None
        self._pending_forest = None

    def learn_initial_training_set(self, X: NDArray, y: NDArray) -> None:
        """Batch training phase.

        Args:
            X: Training features (n, d)
            y: Training labels (n,) — any hashable values
        """
        X = np.asarray(X)
        y = np.asarray(y)

        if X.shape[0] == 0:
            raise ValueError("Training set cannot be empty")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have same length")

        self.X = X.copy()
        self.y = y.copy()

        # Infer or validate label space
        if self.label_space is None:
            self.label_space = np.unique(y)
        else:
            self.label_space = np.asarray(self.label_space)

        # Build label-to-index mapping
        self.label_to_idx = {label: idx for idx, label in enumerate(self.label_space)}

        if self.online:
            seeds = self.rnd_gen.integers(0, 2**31, self.n_trees)
            self._forest = [
                MondrianTree.grow(
                    self.X, np.random.default_rng(int(s)),
                    lifetime=self.lifetime, min_samples_leaf=self.min_samples_leaf,
                )
                for s in seeds
            ]

        if self.verbose >= 1:
            print(
                f"[MondrianForest] Initialized with {X.shape[0]} training points, "
                f"{X.shape[1]} dimensions, {len(self.label_space)} classes, {self.n_trees} trees"
            )

    def learn_one(self, x: NDArray, y: Any, precomputed: dict | None = None) -> None:
        """Online learning step.

        Args:
            x: New feature vector (d,) or (1, d)
            y: New label (any hashable value in label_space)
            precomputed: Update dict from ``predict(..., return_update=True)`` for
                this same ``x``. In online mode, if it carries the forest
                extensions that scored ``x`` they become the persisted forest, so
                each tree's stream is a single consistent Mondrian process (exact
                online validity). The last ``predict`` is also cached, so the plain
                ``predict(x)`` → ``learn_one(x, y)`` loop reuses it automatically.
        """
        x = np.asarray(x).ravel()

        if self.X is None:
            raise ValueError("Must call learn_initial_training_set first")

        if x.shape[0] != self.X.shape[1]:
            raise ValueError(f"Feature dimension mismatch: got {x.shape[0]}, expected {self.X.shape[1]}")

        if y not in self.label_to_idx:
            # New label encountered
            new_idx = len(self.label_space)
            self.label_space = np.append(self.label_space, y)
            self.label_to_idx[y] = new_idx

        self.X = np.vstack([self.X, x])
        self.y = np.append(self.y, y)
        if self.online:
            cand = precomputed.get("online_forest") if precomputed else None
            if not self._is_consistent_forest(cand, x):
                cand = getattr(self, "_pending_forest", None)
            self._pending_forest = None
            if self._is_consistent_forest(cand, x):
                self._forest = cand
            else:
                self._forest = [t.extend(x, self.rnd_gen) for t in self._forest]

    def _is_consistent_forest(self, cand, x) -> bool:
        """True iff ``cand`` is the persisted forest with every tree extended by exactly ``x``."""
        if cand is None or self._forest is None or len(cand) != len(self._forest):
            return False
        xr = np.asarray(x, dtype=float).ravel()
        base_n = self._forest[0].X.shape[0]
        return all(
            t.X.shape[0] == base_n + 1 and np.array_equal(t.X[-1], xr) for t in cand
        )

    def _forest_summaries(self, X_aug, x, n, K):
        """Per-tree ``(n_leaves, counts, ls_train_idx)`` summaries + viz/reuse caches.

        Batch: T fresh trees from seeds (joblib). Online: extend each persistent
        tree and summarise, caching the extensions for ``learn_one`` reuse.
        """
        if self.online:
            pending = [t.extend(x, self.rnd_gen) for t in self._forest]
            self._pending_forest = pending
            self._last_seeds = None
            self._last_x = x.copy()
            summaries = [
                _summarize_tree(t.root, self.y, self.label_to_idx, K, n) for t in pending
            ]
            self._last_tree = pending[0].root
            return summaries
        seeds = self.rnd_gen.integers(0, 2**31, self.n_trees)
        self._last_seeds = seeds.copy()
        self._last_x = x.copy()
        self._pending_forest = None
        _rng0 = np.random.default_rng(int(seeds[0]))
        # Resolve the (possibly string) lifetime to a concrete float ONCE, on the
        # first tree's RNG (matching the historical behaviour where
        # MondrianTree.grow resolved internally), before the parallel worker
        # fan-out, so every worker tree shares the same spatial law.
        lt_val = _resolve_lifetime(X_aug, np.asarray(x).ravel(), self.lifetime, _rng0, None)
        _tree0 = MondrianTree.grow(
            X_aug, _rng0, lifetime=lt_val,
            max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
        ).root
        _assign_counts(_tree0, self.y, self.label_to_idx, K, n_train=n)
        self._last_tree = _tree0
        return Parallel(n_jobs=self.n_jobs)(
            delayed(_build_tree_summary)(
                int(seed), X_aug, self.y, self.label_to_idx, K, n,
                lt_val, self.max_depth, self.min_samples_leaf,
            )
            for seed in seeds
        )

    # ------------------------------------------------------------------
    # Forest indexing
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        """Number of trees in the forest."""
        return self.n_trees

    def __iter__(self):
        """Iterate over individual tree views (calls predict first if needed)."""
        for i in range(self.n_trees):
            yield self[i]

    def __getitem__(self, i: int) -> ConformalMondrianTreeClassifier:
        """Return a single-tree view for tree ``i`` from the last predict/compute_p_value call.

        The returned object is a :class:`ConformalMondrianTreeClassifier` whose
        ``_last_tree`` is the exact i-th tree from the last call, enabling all
        T1/T2 inspection and visualisation methods (".summary", ".to_dataframe()",
        ".draw()", etc.). Its own ``predict()`` would rebuild a fresh tree (not
        tree i) — this object is intended for *inspection only*.

        Parameters
        ----------
        i : int
            Tree index, ``0 <= i < n_trees``.

        Returns
        -------
        ConformalMondrianTreeClassifier
            Single-tree view with ``_last_tree`` set to tree i.

        Raises
        ------
        RuntimeError
            If ``predict()`` or ``compute_p_value()`` has not been called yet.
        IndexError
            If ``i`` is out of range.
        """
        if self.online:
            pending = getattr(self, "_pending_forest", None)
            if pending is None:
                raise RuntimeError(
                    "No trees cached. Call predict() or compute_p_value() first."
                )
            if not (0 <= i < self.n_trees):
                raise IndexError(f"Tree index {i} out of range [0, {self.n_trees}).")
            n = self.X.shape[0]
            K = len(self.label_space)
            tree_i = pending[i].root
            _assign_counts(tree_i, self.y, self.label_to_idx, K, n_train=n)
            view = ConformalMondrianTreeClassifier(
                lifetime=self.lifetime,
                lambda_=self.lambda_,
                label_space=self.label_space.copy(),
                epsilon=self.epsilon,
                max_depth=self.max_depth,
            )
            view.X = self.X
            view.y = self.y
            view.label_to_idx = self.label_to_idx
            view._last_tree = tree_i
            return view

        if self._last_seeds is None:
            raise RuntimeError(
                "No trees cached. Call predict() or compute_p_value() first."
            )
        if not (0 <= i < self.n_trees):
            raise IndexError(f"Tree index {i} out of range [0, {self.n_trees}).")

        n = self.X.shape[0]
        X_aug = np.vstack([self.X, self._last_x])
        K = len(self.label_space)
        rng_i = np.random.default_rng(int(self._last_seeds[i]))
        tree_i = MondrianTree.grow(
            X_aug, rng_i, lifetime=self.lifetime,
            max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
        ).root
        _assign_counts(tree_i, self.y, self.label_to_idx, K, n_train=n)

        view = ConformalMondrianTreeClassifier(
            lifetime=self.lifetime,
            lambda_=self.lambda_,
            label_space=self.label_space.copy(),
            epsilon=self.epsilon,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
        )
        view.X = self.X
        view.y = self.y
        view.label_to_idx = self.label_to_idx
        view._last_tree = tree_i
        return view

    def predict(
        self,
        x: NDArray,
        epsilon: float | NDArray | None = None,
        return_p_values: bool = False,
        return_update: bool = False,
    ) -> ConformalPredictionSet | MultiLevelPredictionSet | tuple:
        """Make conformal prediction using ensemble of Mondrian trees.

        For each candidate label, builds T trees from the augmented bag and
        computes the average leaf posterior across all trees. The NCM is then
        1 - avg_posterior, which is used to rank all n+1 points and compute
        the p-value.

        Args:
            x: Test feature vector (d,) or (1, d)
            epsilon: Significance level(s). If None, uses self.epsilon.
                     Can be scalar or array-like.
            return_p_values: If True, also return dict of p-values keyed by label.
            return_update: If True, also return dict with forest info.

        Returns:
            ConformalPredictionSet: If epsilon is scalar and neither flag is True
            MultiLevelPredictionSet: If epsilon is array-like
            Tuple: If return_p_values or return_update flag is set
        """
        x = np.asarray(x).ravel()

        if self.X is None:
            raise ValueError("Must call learn_initial_training_set first")

        if x.shape[0] != self.X.shape[1]:
            raise ValueError(f"Feature dimension mismatch: got {x.shape[0]}, expected {self.X.shape[1]}")

        if epsilon is None:
            epsilon = self.epsilon

        # Form augmented feature matrix (same for all candidates and all trees)
        X_aug = np.vstack([self.X, x])
        n = self.X.shape[0]
        n_total = n + 1
        K = len(self.label_space)

        # Build T tree summaries (batch: fresh trees from seeds; online: extend
        # the persistent forest). Caches viz/reuse state as a side effect.
        tree_summaries = self._forest_summaries(X_aug, x, n, K)
        n_leaves_all = [ts[0] for ts in tree_summaries]  # T x (n_total,)
        counts_all = [ts[1] for ts in tree_summaries]  # T x (n_total, K)
        ls_train_idx = [ts[2] for ts in tree_summaries]  # T x variable

        # Integer label indices for all training points
        LAMBDA = self.lambda_
        y_idx = np.array([self.label_to_idx[self.y[i]] for i in range(n)], dtype=np.int64)
        arange_n = np.arange(n)

        # base_ncm[i] = 1 - (1/T) * sum_t (counts_t[i, y_idx[i]] + λ) / (n_train_leaf_t[i] + K*λ)
        base_ncm_sum = np.zeros(n)
        for t in range(self.n_trees):
            nl = n_leaves_all[t][:n].astype(np.float64)  # (n,) structural sizes
            ct = counts_all[t][:n]  # (n, K)
            # leaf_star points have structural size including test slot
            n_train_leaf = nl.copy()
            for idx in ls_train_idx[t]:
                n_train_leaf[int(idx)] -= 1.0
            denom = n_train_leaf + K * LAMBDA
            base_ncm_sum += (ct[arange_n, y_idx].astype(np.float64) + LAMBDA) / denom
        base_ncm = 1.0 - base_ncm_sum / self.n_trees

        # ncm_test[k] = 1 - (1/T) * sum_t (counts_t[n, k] + 1 + λ) / (n_star_train_t + 1 + K*λ)
        ncm_test = np.zeros(K)
        for t in range(self.n_trees):
            n_star_train_t = float(n_leaves_all[t][n]) - 1.0
            denom_test_t = n_star_train_t + 1.0 + K * LAMBDA
            ncm_test += (counts_all[t][n].astype(np.float64) + 1.0 + LAMBDA) / denom_test_t
        ncm_test = 1.0 - ncm_test / self.n_trees  # shape (K,)

        # Vectorised (K, n) broadcast
        _TOL = 1e-9
        diff = base_ncm[np.newaxis, :] - ncm_test[:, np.newaxis]  # (K, n)
        gt = np.sum(diff > _TOL, axis=1).astype(np.int64)
        eq = np.sum(np.abs(diff) <= _TOL, axis=1).astype(np.int64)

        # Delta correction (Laplace): for each tree t, compute per-class delta
        # in leaf_star_t, then accumulate per-point adjustments.
        # Build per-tree delta matrices: delta_jk[j, k] = actual_prob - base_prob
        tree_deltas = []
        for t in range(self.n_trees):
            n_star_t = float(n_leaves_all[t][n])
            c_t = counts_all[t][n].astype(np.float64)
            denom_base_t = (n_star_t - 1.0) + K * LAMBDA
            denom_actual_t = n_star_t + K * LAMBDA
            delta_jk = np.empty((K, K))
            for j in range(K):
                base_p = (c_t[j] + LAMBDA) / denom_base_t
                for k in range(K):
                    actual_p = (c_t[j] + LAMBDA + (1.0 if j == k else 0.0)) / denom_actual_t
                    delta_jk[j, k] = actual_p - base_p
            tree_deltas.append(delta_jk)

        # Build point -> trees membership
        point_trees: dict[int, list] = {}
        for t in range(self.n_trees):
            for idx in ls_train_idx[t]:
                i_int = int(idx)
                if i_int not in point_trees:
                    point_trees[i_int] = []
                point_trees[i_int].append(t)

        # Reclassify affected points
        for i_int, trees_list in point_trees.items():
            j = int(y_idx[i_int])
            delta_sum_k = np.zeros(K)
            for t in trees_list:
                delta_sum_k += tree_deltas[t][j, :]
            delta_avg_k = delta_sum_k / self.n_trees

            base_val = base_ncm[i_int]
            for k in range(K):
                actual_val = base_val - delta_avg_k[k]
                ncm_test_k = ncm_test[k]
                # Before bucket
                if base_val > ncm_test_k + _TOL:
                    before = 0
                elif abs(base_val - ncm_test_k) <= _TOL:
                    before = 1
                else:
                    before = 2
                # After bucket
                if actual_val > ncm_test_k + _TOL:
                    after = 0
                elif abs(actual_val - ncm_test_k) <= _TOL:
                    after = 1
                else:
                    after = 2
                if before == after:
                    continue
                if before == 0 and after == 1:
                    gt[k] -= 1
                    eq[k] += 1
                elif before == 0 and after == 2:
                    gt[k] -= 1
                elif before == 1 and after == 2:
                    eq[k] -= 1
                elif before == 1 and after == 0:
                    eq[k] -= 1
                    gt[k] += 1
                elif before == 2 and after == 1:
                    eq[k] += 1
                elif before == 2 and after == 0:
                    gt[k] += 1

        eq += 1  # test point always EQ to itself
        tau = self.rnd_gen.uniform(0, 1)
        p_values_arr = (gt + tau * eq) / n_total
        p_values = {label: float(p_values_arr[ki]) for ki, label in enumerate(self.label_space)}

        result = self._compute_Gamma(p_values, epsilon)

        # Handle return flags
        _update = {"n_leaves_all": n_leaves_all, "counts_all": counts_all, "leaf_star_train_indices_all": ls_train_idx, "online_forest": self._pending_forest}
        if return_update and return_p_values:
            return result, p_values, _update
        elif return_p_values:
            return result, p_values
        elif return_update:
            return result, _update
        else:
            return result

    def compute_p_value(self, x: NDArray, y: Any, return_update: bool = False) -> float | tuple[float, dict]:
        """Compute p-value for a single candidate label.

        Args:
            x: Test feature vector (d,)
            y: Candidate label
            return_update: If True, also return dict with forest info

        Returns:
            P-value (float) or (p-value, dict) if return_update=True
        """
        x = np.asarray(x).ravel()

        if y not in self.label_to_idx:
            raise ValueError(f"Label {y} not in label_space")

        # Build augmented dataset
        X_aug = np.vstack([self.X, x])
        n = self.X.shape[0]
        n_total = n + 1
        K = len(self.label_space)
        label_idx = self.label_to_idx[y]

        # Build T tree summaries (possibly in parallel)
        tree_summaries = self._forest_summaries(X_aug, x, n, K)
        n_leaves_all = [ts[0] for ts in tree_summaries]
        counts_all = [ts[1] for ts in tree_summaries]
        ls_train_idx = [ts[2] for ts in tree_summaries]

        LAMBDA = self.lambda_
        y_idx = np.array([self.label_to_idx[self.y[i]] for i in range(n)], dtype=np.int64)
        arange_n = np.arange(n)

        # base_ncm for training points (Laplace)
        base_ncm_sum = np.zeros(n)
        for t in range(self.n_trees):
            nl = n_leaves_all[t][:n].astype(np.float64)
            ct = counts_all[t][:n]
            n_train_leaf = nl.copy()
            for idx in ls_train_idx[t]:
                n_train_leaf[int(idx)] -= 1.0
            denom = n_train_leaf + K * LAMBDA
            base_ncm_sum += (ct[arange_n, y_idx].astype(np.float64) + LAMBDA) / denom
        base_ncm = 1.0 - base_ncm_sum / self.n_trees

        # ncm_test for this single candidate (Laplace)
        ncm_test_k = 0.0
        for t in range(self.n_trees):
            n_star_train_t = float(n_leaves_all[t][n]) - 1.0
            denom_test_t = n_star_train_t + 1.0 + K * LAMBDA
            ncm_test_k += (float(counts_all[t][n, label_idx]) + 1.0 + LAMBDA) / denom_test_t
        ncm_test_k = 1.0 - ncm_test_k / self.n_trees

        _TOL = 1e-9
        diff = base_ncm - ncm_test_k
        gt = int(np.sum(diff > _TOL))
        eq = int(np.sum(np.abs(diff) <= _TOL))

        # Delta correction (Laplace): per-tree delta for leaf_star points
        tree_deltas = []
        for t in range(self.n_trees):
            n_star_t = float(n_leaves_all[t][n])
            c_t = counts_all[t][n].astype(np.float64)
            denom_base_t = (n_star_t - 1.0) + K * LAMBDA
            denom_actual_t = n_star_t + K * LAMBDA
            # delta[j] = actual_prob_j - base_prob_j for candidate label_idx
            delta_j = np.empty(K)
            for j in range(K):
                base_p = (c_t[j] + LAMBDA) / denom_base_t
                actual_p = (c_t[j] + LAMBDA + (1.0 if j == label_idx else 0.0)) / denom_actual_t
                delta_j[j] = actual_p - base_p
            tree_deltas.append(delta_j)

        # Build point -> trees membership
        point_trees: dict[int, list] = {}
        for t in range(self.n_trees):
            for idx in ls_train_idx[t]:
                i_int = int(idx)
                if i_int not in point_trees:
                    point_trees[i_int] = []
                point_trees[i_int].append(t)

        # Reclassify affected points
        for i_int, trees_list in point_trees.items():
            j = int(y_idx[i_int])
            delta_sum = 0.0
            for t in trees_list:
                delta_sum += tree_deltas[t][j]
            delta_avg = delta_sum / self.n_trees

            base_val = base_ncm[i_int]
            actual_val = base_val - delta_avg
            # Before bucket
            if base_val > ncm_test_k + _TOL:
                before = 0
            elif abs(base_val - ncm_test_k) <= _TOL:
                before = 1
            else:
                before = 2
            # After bucket
            if actual_val > ncm_test_k + _TOL:
                after = 0
            elif abs(actual_val - ncm_test_k) <= _TOL:
                after = 1
            else:
                after = 2
            if before == after:
                continue
            if before == 0 and after == 1:
                gt -= 1
                eq += 1
            elif before == 0 and after == 2:
                gt -= 1
            elif before == 1 and after == 2:
                eq -= 1
            elif before == 1 and after == 0:
                eq -= 1
                gt += 1
            elif before == 2 and after == 1:
                eq += 1
            elif before == 2 and after == 0:
                gt += 1

        eq += 1  # test point always EQ to itself
        tau = self.rnd_gen.uniform(0, 1)
        p_val = float((gt + tau * eq) / n_total)

        if return_update:
            return p_val, {
                "n_leaves_all": n_leaves_all,
                "counts_all": counts_all,
                "leaf_star_train_indices_all": ls_train_idx,
                "online_forest": self._pending_forest,
            }
        else:
            return p_val


