# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Added
- **`ConformalLogisticRegression`** — a conformal classifier whose nonconformity
  measure comes from the *exactly converged* MLE of L2-regularized logistic
  regression (binary) or full-$K$ softmax regression (multiclass), solved by
  damped Newton–IRLS to $\|\nabla L\|_\infty \le 10^{-11}$ so the answer is
  independent of the initialization. Supports an L2 strength `a` (sklearn parity
  $a = 1/(2C)$), an unpenalized `fit_intercept`, `margin` / `probability`
  nonconformity, automatic primal/dual (representer) switching, a warm-start
  candidate cache that makes the predict→learn streaming loop cost zero extra
  solves, and an optional Numba backend (`use_numba`) with a pure-NumPy fallback.
  See `docs/api/classifiers.md`.

### Removed
- **BREAKING: dropped Python 3.9 support; `requires-python` is now `>=3.10`.**
  Two independent reasons made 3.9 untenable:
  1. GitHub's `ubuntu-latest` moved to Ubuntu 26.04, and the
     `actions/python-versions` manifest ships **no CPython 3.9 build for
     26.04** (the 3.9 series tops out at 22.04/24.04). `actions/setup-python`
     therefore fails during "Set up Python" — before any test runs — which is
     what broke the `test (3.9)` CI leg.
  2. `leancheck >= 0.1.0`, which `tests/test_properties*.py` depend on, uses
     PEP 634 `match`/`case` and is unimportable on 3.9 (`SyntaxError` at
     collection). It declares no `Requires-Python`, so pip happily installs it
     there. 3.9 was already not a genuinely testable target.
  The CI matrix now covers 3.10/3.11/3.12.
- **BREAKING: `ProductLegendreJumper` (Algorithm 3, global Markov transition)
  removed.** The class that maintained a single Markov chain over the full
  Cartesian product state space with a *global* transition is removed.
- **BREAKING: `IndependentTransitionProductLegendreJumper` renamed to
  `ProductLegendreJumper`.** The independent-transition product Legendre
  jumper (per-degree Markov transitions, exact joint betting function) is now
  the public `ProductLegendreJumper`. Code that imported
  `IndependentTransitionProductLegendreJumper` must update to
  `ProductLegendreJumper`. Code that imported the old `ProductLegendreJumper`
  (global transition) has no direct replacement — the closest analogue is the
  new `ProductLegendreJumper` (independent transitions), which differs for
  `J < 1` and `|K| >= 2`.

### Performance
- **`VariationalLegendreJumper` per-step constant factor reduced ~5–6×.** The
  mean-field consensus hot path was the dominant VLJ cost. Two changes, each
  producing bit-identical martingale values (verified to <1e-13 against the
  original implementation across grids and degrees):
  1. `_marginal_coupling` evaluated the Gaunt sum once **per grid value** via a
     longdouble, sorted, compensated `_Z_for_own_eps` call. But
     `Z(eps_k -> v, eps_bar_\neq k)` is **affine in `v`** with slope
     `dZ/d eps_k(eps_bar)`, so the whole coupling is now one vector op
     `1 + eps_array * grad_k`; all `K` slopes come from a single
     `_evaluate_Z_and_grad_from_gaunt` pass (`_marginal_coupling_all`). This
     removes `O(g)` heavy scalar calls per `(degree, sweep)`.
  2. The Gauss-Seidel solver's log-normalizers now use `np.logaddexp.reduce`
     (`_logaddexp_rows`) instead of `scipy.special.logsumexp`, whose array-API
     dispatch dominates for the small `(K, g)` arrays involved. `max_sweeps`
     dropped 64 -> 20 (the residual fixed point is reached in ~4 sweeps; the cap
     is a safety margin, and the early-exit `tol` is unchanged).

  Consequence: the VLJ's per-step time is now ~flat in the grid size `g` (the old
  per-grid-value loop made it grow with `g`). The degree/grid at which VLJ overtakes
  the exponential ITPLJ moves from `g ≈ 21` down to the standard `g = 5` grid for
  `|K| >= 3`. Validity is untouched: the bet is unchanged, so `tests/test_martingale_legendre.py`
  adds `TestVariationalLegendreJumperFastPath` pinning the fast path to the frozen
  `_Z_for_own_eps` reference and the original 64-sweep scipy solver.

- **`IndependentTransitionProductLegendreJumper` per-step constant factor reduced
  ~2–6×** (larger gains at smaller `|K|`). The dominant ITPLJ cost was not the
  state-space size but the *number of `logsumexp` calls*: `_marginal_beliefs`
  ran one boolean-masked reduction per `(degree, grid value)` pair, i.e. `K * g`
  separate scipy calls per step (30 at `|K| = 6` on the standard grid), and
  `_independent_transition` re-derived the same grid coordinates with
  `np.searchsorted` on every step (`K` more calls). Now:
  1. The `K * g` marginal index sets are pre-computed once at init into a
     contiguous `(K * g, g ** (K - 1))` gather matrix, and the marginalization
     is a single batched `logsumexp(..., axis=1)`.
  2. The per-state grid coordinates `_coords` are cached at init.

  Both changes are **bit-identical** to the previous implementation, verified by
  `TestITPLJFastPath` in `tests/test_martingale_legendre.py`, which asserts
  `np.testing.assert_array_equal` (exact equality, not a tolerance) of both the
  marginal beliefs and the full `log_martingale_values` trajectory against a
  frozen copy of the masked-loop reference across `|K|` in 2..6 and `J` in
  {0.01, 0.1, 0.5, 1.0}. The exactness is deliberate and load-bearing: the
  gather matrix stores each marginal set in *increasing joint-index order*, which
  is the order the boolean mask selected, so the pairwise summation tree is
  unchanged. Variants that reshape the joint tensor instead (e.g.
  `logsumexp(np.moveaxis(T, k, 0).reshape(g, -1), axis=1)`, or a 2-D
  `sum(axis=0)` over degrees in the transition) are ~1.5× faster still at
  `|K| = 6` but perturb the trajectories by up to ~9e-13 (~31 ULP), which would
  break digit-for-digit reproducibility of previously published ITPLJ runs — so
  the order-preserving gather is used even though it leaves some speed on the
  table at high `|K|`. At `|K| = 7` the two approaches break even.

### Removed
- **BREAKING: CRPS metrics consolidated onto `CrispCRPS`.** `TruncatedCRPS`,
  `ConformalCRPS`, `MatchedCRPS`, and the `CRPS` alias are **removed** from
  `online_cp.metrics` (and from the top-level `online_cp` re-exports). The single
  replacement is **`CrispCRPS`**, which scores the *crisp* predictive CDF
  $Q_{\mathrm{crisp}}(t) = \tfrac{1}{n}\sum_{i=1}^n \mathbf{1}\{C_i \le t\}$ — a
  proper CDF supported on $[C_1, C_n]$ — via the exact piecewise-constant CRPS
  integral (no numerical quadrature). It is algebraically identical to the
  former `MatchedCRPS` up to the sample-size prefactor $(\tfrac{n}{n+1})^2$
  that `CrispCRPS` drops, so it avoids the small-$n$ scaling distortion in online
  streams. `progressive_val`/`iter_progressive_val` now route CPD scoring through
  `CrispCRPS` (the `_needs_cpd` helper was updated), and the `cps` benchmark task
  uses `CrispCRPS()` with the results-key label `"CrispCRPS"`. The prior
  propriety proof is preserved as a historical note in
  `.roadmap/design/matched-crps-properness.md`.

### Added
- **`MixtureMartingale`** — convex combination of conformal test martingales, which is itself a valid CTM by construction (linearity of conditional expectation). Takes a list of CTMs and an optional list of convex weights (default: uniform). Component martingales remain fully accessible via `mix.martingales[i]` for trajectory analysis. The mixture's `b_n` and `B_n` are the *capital-weighted* sums of the components' exposed functions — each component is weighted by its current capital `w_k M_k / sum_j w_j M_j`, which is the weight the realised multiplier actually uses (see the Fixed entry below).
- **`trace` option on the `progressive_val` family** — `progressive_val`, `progressive_val_venn`, `iter_progressive_val` and `iter_progressive_val_venn` now accept `trace: bool = False`. When enabled, the returned metric additionally carries `metric.trace_y` (true labels) and `metric.trace_gamma` (the per-step prediction sets — `ConformalPredictionSet` for conformal predictors, `VennPrediction` for Venn), recorded in label-arrival order so `len(metric.trace_y) == len(metric.values)`. This is the missing piece for plotting intervals: after `progressive_val(model, X, y, epsilon=0.1, metric=ErrorRate(), trace=True)` you can visualise directly with `plot_intervals(metric)` (or pass `metric.trace_y, metric.trace_gamma` explicitly). Lazy-teacher steps (`y=None`) are excluded from the trace, and `trace=False` (the default) leaves no attributes behind, so existing callers are unaffected. For the `iter_*` variants each yielded snapshot carries `trace_y` / `trace_gamma` for the steps that resolved since the previous snapshot.
- **Plotting helpers now accept a `Metrics` composite** — `plot_coverage`, `plot_set_sizes` and `plot_intervals` no longer require you to index out the specific member (e.g. `metrics["ErrorRate"]`). A whole `Metrics` object returned by `progressive_val` can be passed directly: `plot_coverage` selects the first `ErrorRate` member, `plot_set_sizes` the first `IntervalWidth` (preferred) or `SetSize`, and `plot_intervals(metric)` reads `metric.trace_y` / `metric.trace_gamma`. A bare `Metric` is still accepted exactly as before, and a helpful `KeyError` is raised when no matching member exists.
- **`plot_intervals` gains `label` and `show_points`** for comparing several models on one axis. `label` (default `"Prediction interval"`) sets the legend entry for the interval band; `show_points=False` suppresses the true-value scatter so that, when overlaying multiple models with a shared `ax` and distinct `interval_kwargs={"color": ...}`, `y_true` is drawn only once. Example:
  ```python
  ax = plot_intervals(metric_a, label="Model A", interval_kwargs={"color": "steelblue"})
  plot_intervals(metric_b, label="Model B", ax=ax, show_points=False,
                 interval_kwargs={"color": "orange"})
  ```

- **`VariationalLegendreJumper` rewritten to the rigorous two-phase mean-field law** (Section 5.1). Each degree undergoes an independent Markov transition, the consensus `$\bar\epsilon$` is solved to a fixed point via Gauss-Seidel from the mean-field variational factors (Jensen-coupled normalizer), and the bet is the `Z`-normalised product evaluated at that consensus — a pointwise-valid plug-in density. For `|K| <= 2` the Gaunt coupling vanishes and the algorithm reduces exactly to the product of independent SLJs; for `|K| >= 3` the coupling engages and the VLJ diverges from the old heuristic, as the derivation requires. Per-step cost: `O(|K| * g * 2^{|K|})`.
- **`IndependentTransitionProductLegendreJumper` (ITPLJ)** — the exact generative baseline for the VLJ. It keeps the full joint grid `g^{|K|}` and applies an independent per-degree transition (a product of marginals) instead of the PLJ's global Markov transition, then bets with the exact joint betting function `prod_k (1 + eps_k P_k(p)) / Z(eps)`. Every state's bet integrates to 1 under the null, so the ITPLJ is a strictly pointwise-valid martingale; its only limitation is the `O(g^{|K|})` state space (the jumping tax), which is why the VLJ approximates it with a mean-field factorization. The ITPLJ and the PLJ are distinct algorithms for any `J < 1` and `|K| >= 2` (they coincide only at `J = 1`).
- **Full martingale audit** — `tests/test_martingale_audit.py` pins the exact trajectory of every conformal test martingale against independent, verbatim reference implementations of the published algorithms (ALRW2 Algorithms 8.1, 9.4, 9.5; the Legendre Jumper preprint's Algorithms 2 and 3) on a fixed deterministic 7-bit-reversal sequence, plus analytic checks of the ``Z`` normalizer, the ``J = 1`` constants, and the ``epsilon_grid`` admissibility bounds.  All Legendre-family classes (SLJ, PLJ, ITPLJ, VLJ, OFTRL) are confirmed faithful to their published references at `1e-12` precision, and the preprint's "0.2 floor" claim is shown to be false for the normalized PLJ composite (the 12,800-step counterexample yields a composite mean capital of ~0.1973).
- **`_validate_epsilon_grid`** — a new input-validation guard shared by `SimpleLegendreJumper`, `ProductLegendreJumper`, `IndependentTransitionProductLegendreJumper` and `VariationalLegendreJumper` now rejects any `epsilon_grid` value with `|eps| >= 1` at construction time, with an actionable error message.  This closes the previously-silent failure mode where a non-default grid could make `1 + eps * P_k(p)` reach zero or go negative, producing NaN log-bets and silently breaking the martingale property.
- **`MatchedCRPS`** — a new finite CRPS-style score for conformal predictive distributions (CPDs). The plain CRPS of a CPD diverges because the lower CPD `Pi_0` (starts at 0, reaches only `1 - 1/m`) and the upper CPD `Pi_1` (starts at `1/m`, reaches 1) are each *mass deficient*. `MatchedCRPS` compares each mass-deficient CPD against a Heaviside indicator that is mass deficient on the *same* side — `H_0 = (1 - 1/m) * 1{y <= t}` for the lower, `H_1 = 1/m + (1 - 1/m) * 1{y < t}` for the upper — so the integrand vanishes at both tails and the integral is finite by construction (no truncation, no Heaviside replacement). Two structural identities hold for any CPD: the lower and upper endpoint scores are equal (`S_0 == S_1`, since `Pi_1 - H_1 == Pi_0 - H_0` pointwise), so the score is independent of the CPD randomisation parameter `tau`; and `score == (1 - 1/m)^2 * CRPS(Pi_0 / (1 - 1/m), y)`, i.e. a positive scalar multiple of the plain CRPS of the normalised lower CPD (a genuine proper CDF). The latter implies the score is a *proper* scoring rule; this is now **proven**: the score is **strictly proper relative to the class of CPDs** (fixed level count and critical points), by reduction to the strict propriety of the plain CRPS (Gneiting–Raftery 2007 / Székely 2003 energy score) via the injective identification $\Pi \mapsto \Pi_0/(1-1/m)$ of each CPD with a genuine CDF. The full proof is in `.roadmap/design/matched-crps-properness.md`. The extension to the full class of CPDs with arbitrary level count / jump locations is an open refinement. Exported at `online_cp.MatchedCRPS`, wired into `progressive_val` (recognised by the `_needs_cpd` helper), and documented in `docs/api/metrics.md`.

### Improved
  - **`_validate_epsilon_grid` now uses the sharp, order-dependent admissible range**
    instead of the coarse ``|eps| < 1`` bound. The betting function
    ``1 + eps * P_k(p)`` must stay strictly positive on ``[0, 1]`` for every
    ``k in orders``; the admissible interval is the intersection over the
    orders of ``(-1 / max_p P_k, -1 / min_p P_k)``. Since shifted Legendre
    polynomials always satisfy ``max_p P_k = +1`` (lower bound ``-1`` for any
    order set) but reach ``-1`` *only* at odd orders (even orders only reach an
    interior minimum of magnitude ``< 1``), the upper bound is ``+1`` whenever an
    odd order is present and relaxes to ``> 1`` (e.g. ``+2.0`` for order 2,
    ``~2.33`` for ``[4, 6, 8]``) when only even orders are used. The extrema are
    computed exactly (endpoints plus the roots of ``P_k'``), not by sampling,
    so the bound is precise for high orders too. This un-rejects valid even-only
    grids with ``eps > 1`` that the old check wrongly rejected, while preserving
    the original rejection of any value that makes ``f_eps`` non-positive.
  - **Conformal Lasso: `predict` cost is now O(n + m) instead of O(n * m)**
    (speed target T2). The previous `_find_intervals_in_piece` materialised an
    `(n, m)` residual matrix per homotopy piece (m = number of crossings in the
    piece, up to n), so `predict` cost blew up super-linearly in n and was
    non-monotone (the 170 ms @ n=1e5 vs 4 ms @ n=1e6 sawtooth recorded in
    `archive/speed-baseline.md`). The ascending conformal rank is now computed by
    an O(n + m) incremental sweep: one O(n) rank at d = 0, then +/-1 at each
    crossing whose flip direction is set by the derivative of
    `(|r_i| - |r_{n+1}|)` at the crossing. Measured speedup on the worst-case
    (many-crossing) stream: n=8000 went from ~888 ms to ~6 ms, n=12000 from
    ~1608 ms to ~9 ms, and the non-monotonicity in n is gone. Verified
    correct: `TestFindIntervalsInPiece::test_matches_loop_reference` (300
    random pieces) and `TestHomotopyCorrectness::test_predict_covers_brute_force_set`
    both pass; new regression guards `test_with_index_agrees_with_plain_crossings`
    and `test_predict_cost_bounded_in_n` pin the identity arrays and the bounded
    cost. A new numba helper `_compute_crossings_with_index` (alongside the
    existing `_compute_crossings`) returns the crossing identity (point index +
    sign-case) needed for the sweep; the existing signature is unchanged so the
    Mondrian forest solver and existing tests are unaffected.

### Changed
  - The Lasso `predict`/`compute_p_value` p-value rank loops identified as
    "T4a" in the v0.4.0 speed baseline are already numpy-vectorised in the
    current codebase; the only non-vectorised rank computation was the O(n * m)
    matrix above, now swept. No separate T4a JIT work is required.
  - **Unified the Mondrian tree regressor's prediction path onto the shared
    forest sweepline solver.** `ConformalMondrianTreeRegressor.predict` now
    treats the single tree as a 1-tree forest and routes through
    `forest_sweepline_solver` (the same exact O(n log n) kernel the forest
    regressor uses), instead of a dedicated flat knot solver. The dedicated
    module `online_cp.mondrian._tree_knot_solver` (and its Numba
    `tree_knot_solver` / `tree_knot_solver_flat` kernels) is removed. The two
    code paths are mathematically identical but differ in the last floating
    point bits (`sum()` vs `mean() * A`, and `fastmath`), so interval bounds
    may shift by ~1e-13 relative to the previous implementation — a change
    far below any tolerance used in the test suite. `predict` still returns
    the convex hull of the solver's exact (possibly multi-interval) set, which
    for a single tree is contiguous. The documented pure-Python reference
    (`_build_knot_events` / `_pvalue_from_sweep`) is retained on the class
    (it is used by `compute_p_value` and by the test suite). Tests in
    `tests/test_mondrian_tree.py` that exercised the removed knot-solver
    kernels directly were removed or rewritten to verify the shared solver via
    the 1-tree summary (well-formedness + interior-validity at a fixed tau).

### Added
  - **Stream pruning** (`pruning=`, `budget=B`) on
    `ConformalNearestNeighboursRegressor`,
    `ConformalNearestNeighboursClassifier`, `KernelConformalRidgeRegressor`, and
    `ConformalSupportVectorMachine`. Only **strictly-valid** (data-blind)
    strategies are accepted, so the exact finite-sample coverage guarantee is
    preserved unchanged. A strategy is strictly valid iff the retained bag is a
    *bag-function* of the stream — a symmetric, value-blind sub-selection,
    randomised only by data-independent randomness. Two built-ins:
    - `pruning="reservoir"` — the retained training bag is a uniform random
      sample of `budget` examples from the stream (Vitter's Algorithm R).
    - `pruning="window"` — the retained training bag is the most recent
      `budget` examples (FIFO; expands to `budget` then slides). Deterministic
      (seed-independent); less robust than the reservoir on drifting /
      non-i.i.d. streams but trivial to maintain and useful for adaptation.
    Both are data-blind bag-functions, so the new example remains exchangeable
    with the bag. With `budget >= n` seen, behaviour is *bit-identical* to no
    pruning.
  - **Custom pruning strategies + validator** — a user may supply their own
    strictly-valid strategy via `online_cp.PruningStrategy` (or an object
    exposing `decide(n_seen)`), passed to a model with `pruning=<strategy>` and
    `budget=B`. The library enforces the data-blind contract at the API boundary
    with `online_cp.validate_strategy`: a strategy is accepted only if its
    `decide` signature does **not** receive the data (`x`, `y`, `model`, `d`,
    `alpha`, `leverage`, `point`, `example`, `bag`, `labels`, `features`,
    `data`, `train`); model-state / value-dependent selectors (SV, leverage,
    core-set, self-pruning, stratification) are **rejected** at construction —
    there is no "best-effort" mode. The model injects its own `budget` and
    `rnd_gen` into the strategy, so the RNG state serialises with the model and
    save/load round-trips reproducibly. The shared controller lives in
    `online_cp._pruning` (`PruningStrategy`, `_ReservoirBuffer`,
    `_WindowBuffer`, `_make_strategy_buffer`, `validate_strategy`). The pruned
    state (bag, example count, `budget`, RNG position) round-trips through
    `save`/`load`. Kernel-ridge recomputes the kernel inverse from scratch at
    size `budget` on each eviction (O(budget³), bounded by the user's budget);
    the k-NN classifier rebuilds its label index from the pruned labels.
    Verified by `tests/test_pruning.py` (bit-identity, bag cap, index
    consistency, coverage preservation, determinism, save/load round-trip,
    validator acceptance/rejection, custom-strategy save/load).
  - **Batch prediction API** — `predict_batch(X)` on the `ConformalRegressor`
    and `ConformalClassifier` bases. The default is a loop over `predict`, which
    is **bit-identical** to `predict(X[i])` per row by construction (Lasso and
    SVM use this). A vectorised override on the k-NN classifier replaces the
    per-point distance computation with one `cdist(X_batch, X_train)` call.
    Contract: `predict_batch(X)[i] == predict(X[i])` exactly (enforced by
    `tests/test_batch_predict.py`). Note: the smoothing variable `tau` is
    positional, so a batch is not permutation-invariant for tau-smoothed models;
    non-smoothed models (e.g. ridge) are.
  - **Mondrian wrapper with a pruned base model** — `MondrianConformalRegressor`
    and `MondrianConformalClassifier` now keep their category list
    (`categories_`) aligned with the base model's *retained* (possibly pruned)
    training rows, so a pruned base model can be used directly, e.g.
    `MondrianConformalRegressor(KernelConformalRidgeRegressor(kernel, pruning="reservoir",
    budget=1000), category_fn=...)`. The wrapper rebuilds `categories_` from
    `base_model.X`/`base_model.y` after every `learn_one` and
    `learn_initial_training_set` (a no-op behaviourally for unpruned bases, where
    the retained rows are exactly the appended stream in order). Restricting the
    pruned bag to a fixed Mondrian category is still a data-blind sub-selection,
    so the group-conditional coverage guarantee is preserved. No new constructor
    arguments: the user passes an already-configured base model. Verified by
    `tests/test_mondrian.py::TestMondrianPrunedBase` (alignment invariant for
    reservoir/window, bit-identity vs. unpruned, marginal coverage, label-aware
    classifier alignment, save/load round-trip).

### Fixed
  - **`SleeperDrifter` exposed a bet that ignored its own sleeping reserve.**
    Same defect as `SleeperStayer` above: the realised multiplier is `[S_sleep +
    sum_k S_k bet_k(p)] / [S_sleep + sum_k S_k]`, the capital-weighted average of
    the (drifted) expert bets *together with* the sleeping reserve, which bets the
    constant `1` (density `1`, CDF `u`).  The exposed `b_n`/`B_n` normalised over
    the active experts only and dropped the sleeping term.  They now weight all
    capital by `S / M_{n-1}` (sleeping weight `w_sleep` contributes `w_sleep` to
    `b_n` and `w_sleep * u` to `B_n`), using the drifted thresholds at step
    `n + 1`; if every expert has been pruned all capital is asleep and the bet is
    `1`.  The capital trajectory `M_n` was always correct.  Also fixes a latent
    stale-function bug: the old code only refreshed `b_n`/`B_n` when
    `self._experts` was non-empty, so a fully-pruned martingale kept exposing a
    stale bet.  `tests/test_martingale.py` adds
    `TestSleeperDrifter::test_exposed_bet_faithful_includes_sleeping_reserve`.
  - **`SleeperStayer` exposed a bet that ignored its own sleeping reserve.** The
    realised multiplier is `[S_sleep + sum_k S_k bet_k(p)] / [S_sleep + sum_k
    S_k]`, i.e. the capital-weighted average of the expert bets *together with
    the sleeping reserve*, which preserves capital and therefore bets the
    constant `1` (density `1`, CDF `u`).  The exposed `b_n`/`B_n` normalised over
    the active experts only and dropped the sleeping term, so they disagreed
    with the realised multiplier whenever the reserve still held capital — which
    is most of the time for small `R`, where the reserve dominates.  The exposed
    bet/CDF now weight all capital by `S / M_{n-1}` (sleeping weight `w_sleep`
    contributes `w_sleep * 1` to `b_n` and `w_sleep * u` to `B_n`).  The capital
    trajectory `M_n` was always correct.  `tests/test_martingale.py` adds
    `TestSleeperStayer::test_exposed_bet_faithful_includes_sleeping_reserve`.
  - **`MixtureMartingale` exposed the fixed-weight mixture `sum_k w_k b_k`
    instead of the capital-weighted mixture.** For `M_n = sum_k w_k M_k` the
    next-step multiplier is `sum_k (w_k M_k / sum_j w_j M_j) * b_k(p)`, i.e. the
    component bets weighted by the *current capitals* `c_k = w_k M_k / sum_j
    w_j M_j`, not the fixed convex weights `w_k`.  The fixed-weight version is
    still a valid density (the `w_k` sum to 1) and agrees at `n = 0` (all
    `M_k = 1`) and for identical components, so only strongly divergent
    components exposed the mismatch with the realised multiplier.  The exposed
    bet/CDF now use the capital weights (computed in log-space, matching
    `_step`).  The capital trajectory `M_n` was always correct.
    `tests/test_martingale.py` adds
    `TestMixtureMartingale::test_exposed_bet_faithful_with_divergent_capitals`.
  - **`CompositeLegendreJumper` exposed no betting/protection functions at all.**
    The class defined `_step` but no `_update_exposed_functions` override, so it
    inherited the base-class no-op: reading `b_n`/`B_n` returned the uniform
    default `b_n == 1` / identity `B_n` at every step, even though the realised
    multiplier `M_n / M_{n-1}` was the capital-weighted mixture of the
    component bets.  Added the override mirroring
    `CompositeJumper._update_exposed_functions`: with `M_n = (1/K) sum_k M_k`,
    the next-step multiplier is `sum_k w_k b_k(p)` where `w_k = M_k / sum_j M_j`
    are the current capital weights.  (At `n = 0` every component bet is `1`, so
    the default already agrees and no `__init__` exposure is needed.)  The
    capital trajectory `M_n` was always correct.  `tests/test_martingale_legendre.py`
    adds
    `TestCompositeLegendreJumper::test_exposed_bet_faithful_to_multiplier`.
  - **`SimpleMixtureMartingale.b_n` discarded ~3.6% of its own mass, so
    `int_0^1 b_n dp` was `0.964`, not `1`.** The exposed betting density clipped
    its argument at `p = 1e-12` while the exposed CDF `B_n` clipped at
    `p = 1e-300`.  The density has a heavy `1/(p log^2 p)` tail, so
    `int_0^eps b_n = B_n(eps)` is *not* negligible: `B_n(1e-12) = 1/(12 ln 10)
    ~= 0.036` of the mass fell below the coarser clip.  Aligning `b_n`'s clip to
    `B_n`'s `1e-300` recovers it (`int b_n` -> `0.9986`, the residual being the
    irreducible `B_n(1e-300)`).  The capital trajectory `M_n` was always
    correct; only the exposed density was mis-normalised.  The universal harness
    `tests/test_martingale_invariants.py` now enforces `int b_n = 1` (U5) for
    this class, and `tests/test_martingale.py` adds
    `TestSimpleMixtureMartingale::test_b_n_integrates_to_one`.
  - **`SimpleJumper` exposed a betting function that disagreed with its own
    realised multiplier on an asymmetric expert grid.** Two defects, both masked
    by the default grid `[-1, -0.5, 0, 0.5, 1]` (symmetric about 0) and neither
    touching the capital trajectory (`M_n` was always correct, since `_step`
    recomputes from the per-expert log-wealth):
    1. `_update_exposed_functions` set the effective slope to
       `eps_bar = (1 - J) * sum_eps eps * w_eps`, dropping the re-randomised
       fraction's contribution. The `_step` re-randomisation injects a slope of
       `J * mean(E)` (the grid mean of the freshly re-randomised `J` fraction),
       so the exposed `b_n(u) = 1 + eps_bar * (u - 0.5)` under-counted the slope
       whenever `mean(E) != 0`. The correct slope is
       `eps_bar = (1 - J) * sum_eps eps * w_eps + J * mean(E)`, which reproduces
       the realised multiplier `M_n / M_{n-1}` to machine precision on any grid.
    2. `__init__` never called `_update_exposed_functions()` (unlike
       `PluginMartingale`), so reading `b_n`/`B_n` on a freshly constructed
       instance returned the base-class defaults (uniform `1.0` / identity)
       rather than the true first-step bet.
    `tests/test_martingale.py` adds
    `TestSimpleJumperConfigurable::test_exposed_bet_faithful_on_asymmetric_grid`,
    and the universal harness `tests/test_martingale_invariants.py` now runs the
    asymmetric grid `E = [0, 0.25, 0.5, 0.75, 1]` through the multiplier-
    faithfulness invariant (U4).
  - **`SimpleMixtureMartingale` exposed the wrong betting/protection functions
    before the first `update()`.** Three related defects, none of which touched
    the capital trajectory (`M_n` was always correct, since `_step` recomputes
    from the sufficient statistics `(n, sum_log_p)`):
    1. `__init__` never called `_update_exposed_functions()` (unlike
       `PluginMartingale`), so reading `b_n`/`B_n` on a freshly constructed
       instance returned the base-class defaults (uniform `1.0` / identity)
       rather than the true first-step bet.
    2. `_compute_logM` short-circuited on `n == 0` and returned `0.0`.  That is
       correct for the genuine `M_0 = 1` case (`sum_log_p == 0`), but `B_n`
       evaluates `M_0` at the *shifted* argument `sum_log_p + log p`, where
       `M_0(b) = (exp(b) - 1) / b != 1`.  The stale guard silently replaced the
       CDF with the identity `B_n(p) = p`.
    3. The class and `_compute_logM` docstrings called the closed-form factor
       the "(upper) incomplete gamma".  `gammaln(n + 1) + log(gammainc(n + 1,
       b))` is `scipy`'s regularized **lower** incomplete gamma, which is the
       correct one for `int_0^1 eps**n exp(-b eps) d eps`.  The code was right;
       only the label was wrong.
    After the fix the exposed bet at `n = 0` is the unconditional mixture of the
    power betting functions, i.e. the Vovk--Wang closed form `f(p) = int_0^1
    kappa * p**(kappa - 1) d kappa = (1 - p + p log p) / (p (-log p)**2)`, and
    the exposed CDF at `n = 0` is its integral `(1 - p) / (-log p)`.  For
    `n >= 1` the bet is the capital ratio `M_{n+1} / M_n`, which is *not* `f(p)`:
    the simple mixture draws a single shared `kappa` for the whole sequence, so
    `int prod_i f_kappa(p_i) d kappa` does not factorise into
    `prod_i int f_kappa(p_i) d kappa` (the factored product is a *different*,
    also-valid martingale with a memoryless bet).  Guards:
    `tests/test_martingale_audit.py::TestSimpleMixtureMartingale`
    (`test_first_step_bet_is_vovk_wang_closed_form`,
    `test_first_step_cdf_is_closed_form`, `test_M0_shifted_argument_formula`,
    `test_mixture_does_not_factorise`).
  - **`SimpleMixtureMartingale` CDF now in closed form; audit verdict corrected.**
    The 2026-11-07 audit originally reported `SimpleMixtureMartingale` as "not a
    valid martingale" (empirical `E[M_1] ~ 0.857`).  That verdict was a false
    positive: the audit's numerical quadrature mishandled the
    `p**(eps - 1)` singularity at `p = 0`, underestimating
    `int_0^1 b_n dp`.  The simple mixture (Vovk 2013, eq. 7.5; Fedorova et al.
    2012) mixes the power betting functions `f_eps(p) = eps * p**(eps - 1)` over
    `eps in [0, 1]`; each component is a valid martingale (its betting function
    integrates to 1) and the mixture is fixed-weight, so the simple mixture is a
    **true martingale** — `int_0^1 b_n dp = 1` exactly (by Fubini) and
    `E[M_n | F_{n-1}] == M_{n-1}`.  The existing capital closed form
    (`M_n = exp(b) * Gamma(n + 1, b) / b**(n + 1)`, `b = -sum log p`) was
    verified against the definition to machine precision and was never in error.
    The one real defect was the exposed CDF `B_n`, which was computed by naive
    quadrature of `b_n` (same singularity issue) and was slightly inaccurate.
    `B_n` is now given in closed form, `B_n(p) = p * M_n(sum_log_p + log p) /
    M_n(sum_log_p)` (singularity-free, exact to ~1e-14).  Updated the class
    docstring, `tests/test_martingale_audit.py` (now
    `TestSimpleMixtureMartingale`), and the audit harness accordingly.
  - **`ConformalNearestNeighboursRegressor.predict` mis-detected reverse
    neighbours during the warm-up phase (bag size n < k).** The reverse-
    neighbour test `d(x_i, x_n) <= kth_nearest_dist(x_i)` is only valid when the
    bag holds at least k *other* points. When n < k there are fewer than k other
    points, so the test point is among the k nearest neighbours of *every*
    training point and the slope is b_i = -1/k for all i; the old code
    under-detected this and produced an incorrect one-sided lower bound
    (e.g. -2.49 vs the correct -2.06). The check is now written explicitly for
    the n < k regime and is fully vectorised (O(n), no Python loop), so it is
    also faster in the normal regime. Two-sided intervals were unaffected
    (degenerate), but the one-sided bounds and the general affine-score identity
    are now correct for all n. Regression guard:
    `TestWarmUpReverseNeighbourDetection` (n in 1..4, both/upper/lower bounds,
    multiple eps).
  - **`VariationalLegendreJumper` exposed betting density was stale (one step
    behind the belief), breaking protection-function / e-value consistency.**
    The VLJ is a two-phase plug-in martingale: `update()` places the bet using
    the consensus $\bar\epsilon$ derived from the *prior* (correct —
    $\mathcal{F}_{n-1}$-measurable, so the bet integrates to 1 and $S_n$ is a
    valid test martingale), but it cached `self._eps_bar` as that *prior*
    consensus while overwriting the belief with the *posterior*. At the next
    step the actual bet is recomputed from a fresh prior (built from that
    posterior), so the cached `self._eps_bar` — and therefore the exposed
    density `b_n` and protection function `B_n` — lagged the belief by one
    step and promised a bet (up to ~7% off) different from the one actually
    placed. Any downstream use of the exposed density (protection function,
    conformal e-values, evaluating the bet at a hypothetical p-value) was
    therefore inconsistent with the martingale trajectory. Fix: a new
    "Phase E" at the end of `update()` re-derives the *next* step's consensus
    (posterior → independent transition → Gauss-Seidel, reusing the exact
    Phase-A/Phase-B machinery) and stores it in `self._eps_bar`, so the
    exposed `b_n`/`B_n` always match the bet the next `update()` will place.
    The wealth trajectory $S_n$ was unaffected (it was always a valid
    martingale); only the exposed density is corrected. Regression guard
    `TestExposedBettingDensityConsistency` pins the invariant
    $S_{n+1}/S_n = b_n(p_{n+1})$ at $10^{-9}$ for the VLJ ($|K| \le 3$) and all
    other Legendre jumpers.
  - **Mondrian tree knot solver: p-value double-count and zero-width-cell
    overestimate (both broke the exact `{y : p(y) > ε}` set).** Two genuine
    bugs, surfaced by the new `1-tree forest == tree` equivalence pin, are now
    fixed in `_tree_knot_solver.py`:
    1. **`A == 1` permanent-tie double-count.** When the test leaf holds a
       single point, that point's V-shape score is *identical* to the test
       score for every `y` (it is permanently tied). The knot p-value
       (`_evaluate_pvalue_at_point_compiled`) counted this tie **twice** — once
       in `eq` (the inside-point loop always detects it) and again via the
       `+ permanent_ties` term — pushing the p-value **above 1** for `τ ≥ 1`,
       which is impossible. The `permanent_ties` term is now removed from the
       *knot* formula only; the sweep's *cell* formula keeps it, because its
       running `greater_count` never includes tied points, so
       `τ·(1 + permanent_ties)` there is the correct count of the self
       comparison plus the permanent inside tie.
    2. **Zero-width cell overestimate.** When several knot events land on the
       same `y` (duplicate `y_j`, or an inside knot coinciding with an
       outside-score knot), the cells between them are empty. The cell p-value
       formula `(greater_count + τ·(1+perm))/(n+1)` is only valid for
       non-degenerate open intervals; at a zero-width cell it overestimates `p`
       (the count reflects the state *after* the previous knot, not a point in
       the empty interval), so the sweep could mark a degenerate cell valid and
       return a singleton/interval that `{y : p(y) > ε}` does not contain. The
       sweep now **skips** degenerate cells; the shared knot's validity is still
       evaluated by `_evaluate_pvalue_at_point_compiled`, which counts all ties
       correctly.
    Both fixes are pinned by `test_tree_knot_solver_A1_permanent_tie_and_zero_width_knots`
    and by the `1-tree forest == tree` bit-identity pin
    (`test_tree_equals_single_tree_forest_intervals_bit_identical`), which now
    holds on **2268/2268** random tree/lifetime/ε/τ cases (previously 9
    mismatched).
  - **Recurring Numba segfault under repeated test runs.** `@njit(cache=True)`
    invalidates cache entries by comparing the source `(mtime, size)` stamp,
    which has *second* granularity. Rapid successive edits within the same
    wall-clock second can leave a *stale* `.nbc` that Numba believes is fresh;
    loading it (rather than recompiling) segfaults mid-test on this platform.
    A session-scoped, autouse fixture in `tests/conftest.py`
    (`_fresh_numba_cache`) now clears the package's `.nbc`/`.nbi` files before
    the first test, so every run recompiles from current source with no manual
    `__pycache__` purge required. Verified across back-to-back runs, including
    a run with a stale cache left by the previous run.

### Improved
  - **`ConformalNearestNeighboursRegressor.learn_one` is now incremental
    (semi-neighbour update) instead of a full O(n^2 log n) rebuild.** Adding a
    new point changes the leave-one-out prediction of an existing point only if
    the new point enters that point's k-nearest set (the "semi-neighbour"
    condition, ALRW2 Sec. 2.4 / Sec. 7.5). The set of semi-neighbours is
    detected exactly in a single vectorised O(n^2) comparison over the distance
    matrix (no reliance on potentially stale cached values), and only those
    points plus the new point have their conformal caches
    (leave-one-out residuals `_a_const`, per-point k-th distances
    `_kth_distances`) recomputed. The result is bit-identical to rebuilding
    from scratch (hence invariant to insertion order). Measured per-step speedup
    over the previous full-rebuild: ~25x at n=500 (0.5 ms vs 12.3 ms), ~15x at
    n=1000-2000, and ~17x at n=4000 (76 ms vs 1344 ms). The conformal
    caches are now also maintained incrementally under `learn_one`.
  - **`ConformalNearestNeighboursClassifier.predict` is now incremental
    (semi-neighbour refresh) instead of a per-label full-matrix recompute.**
    The per-point score `alpha = same_d / diff_d` is *test-free* (it depends only
    on the training bag), and the test point only changes a training point's
    score when it enters that point's same-label or different-label k-nearest
    set. The classifier now caches the per-point same/diff aggregates, k-th
    distances, neighbour counts, and `alpha`; `predict` recomputes `alpha` only
    for the (few) *semi-neighbours* per hypothesised label plus the test point —
    `O(n·d + n + S·k)` instead of `O(n²)` per label (S = semi-neighbour count,
    typically 5–16% of n). The semi-neighbour set is *per-hypothesis* (the test
    point joins a same- or different-label set depending on the hypothesised
    label); the single-point-per-label and warm-up (`count < k`) cases are
    handled explicitly, and stream-pruning invalidates the cache. Measured
    speedup on `predict`: ~14.8x at n=1000, ~16.1x at n=2000. Bit-identical to
    the dense-matrix reference (verified by
    `tests/test_classifiers.py::TestSection75ClassifierSpeedup`).
  - **`NearestNeighboursPredictionMachine` (k-NN CPS) `predict_cpd` is now
    incremental (semi-neighbour refresh) instead of a full-matrix
    `argpartition`.** The per-point k-NN *index set* is test-free, and the test
    point only changes a training point's (k+1)-NN set when it enters it
    (`d[i] <= kth_dist[i]`, ALRW2 Sec. 7.5). The CPS now caches each point's
    test-free k-NN index set + y-values and the (k+1)-th neighbour distance
    threshold, and refreshes only the semi-neighbours in `learn_one` and
    `predict_cpd` — `O(n·d + n + S·n)` instead of `O(n²)` per step. The
    CPS-specific wrinkle is that the **conformity histogram**
    `Alpha[i] = #{j: y_i <= y_j, j ∈ kNN(i)}` depends on *every* point's k-NN
    y-values, so the cache stores the full k-NN index set (not an aggregated
    score) and `Alpha` is recomputed from the refreshed sets. The k-NN *selection*
    (the part this replaces) is measured 4.9x (n=200) / 6.3x (n=500) / 16.5x
    (n=1000) faster. The canonical `(distance, global-index)` `np.lexsort`
    matches the dense reference's `argpartition` + `argsort` exactly on
    non-degenerate data and is order-invariant (a bag-function of X). This also
    fixes a latent **self-reference bug** in the original `argpartition` + stable
    `argsort` path: a point could include itself in its own k-NN set when it
    duplicated another (multiple 0.0 distances); the cached path masks the
    diagonal, so a point is never its own neighbour. Bit-identical to a
    from-scratch §7.5 reference (verified by
    `tests/test_cps.py::TestSection75CPSpeedup`, 11 tests, including
    order-invariance and the duplicate-point case).
  - **`NearestNeighboursVennPredictor.predict` is now incremental
    (semi-neighbour refresh) instead of a per-hypothesis full-matrix recompute.**
    It used to build the full `(n+1)×(n+1)` distance matrix and re-run a
    `lexsort` over *every* point for *each* hypothesised label
    (`O(|Y| · n² log n)` per prediction). The Venn now caches each point's
    test-free k-NN index set + label set + k-th neighbour distance, and
    `predict` refreshes only the (few) semi-neighbours per hypothesised label
    (the test point, label `v`, is inserted into their k-NN set) plus the test
    point — `O(n·d + n + |Y| · S · k)`. The Venn-specific wrinkle is that the
    per-point **taxonomy** (count of 1s among the k-NN for binary, same-class
    count for multiclass) is a *function* of the neighbour *sets*, so the cache
    stores the full k-NN index set and the taxonomy is recomputed from the
    refreshed sets per hypothesis. The canonical `(distance, label)`
    `np.lexsort` tie-break (the Venn's pre-existing one) is preserved, so the
    taxonomy stays a bag-function of `(X, y)` and the prediction is
    order-invariant — including on fully-tied (zero-distance) data. Measured
    `predict` speedup: ~89x at n=400, ~880x at n=800. Bit-identical to a
    from-scratch reference (verified by
    `tests/test_venn_abers.py::TestSection75VennSpeedup`, 13 tests).

    > **Note on the overall streaming cost (classifier / CPS / Venn):** the §7.5
    > neighbour-list win removes the per-hypothesis / per-step `O(n²)` k-NN
    > *selection* term, but these three models still maintain the dense `n×n`
    > distance matrix (`learn_one` matrix keep), so the full streaming per-step
    > cost is not yet fully sub-quadratic (unlike the regressor, which holds the
    > matrix lazily). Eliminating the matrix — keeping only the distance *rows*
    > of the semi-neighbours — is the remaining Phase-2 target (see
    > `design/speed.md` / `design/knn-phase2-note.md`).
  - **Mondrian tree `predict` now uses a flat per-point kernel
    (`tree_knot_solver_flat`).** `ConformalMondrianTreeRegressor.predict` builds
    the knot-solver inputs (per-point `leaf_idx`, `y`, `base_ncm`) in a single
    tree traversal via `_summarize_tree_flat` and calls the Numba
    `_flat_knot_solver_compiled` kernel, which sorts the outside-leaf scores
    in-kernel instead of Python. The algebra is bit-identical to the
    `ext_sorted`-based `tree_knot_solver` (the knot build + sweep are shared),
    so coverage is unchanged; the kernel avoids the Python-side sort and the
    `ext` materialisation, making the single-tree path no slower than the
    1-tree forest. Pinned by
    `test_tree_knot_solver_pure_python_fallback_matches_numba` and the
    flat-vs-`ext_sorted` identity check.
  - **Numba-absent fallback now warns once.** When `numba` is unavailable the
    `njit` identity fallback emits a one-time `UserWarning` so the silent
    pure-Python O(k log k) degradation is never mistaken for a correctness
    issue.
  - **Mondrian docstrings now state the tree-vs-conformal distinction and the
    kind of validity.** The tree is only an unsupervised partitioner (a bag
    function of the feature values); it supplies the nonconformity measure and
    carries no statistical guarantee. The conformal p-value is what provides
    validity, and it ranks the test point against the **whole** augmented bag
    (denominator n+1) — the leaf is used only to build the NCM, not as a
    comparison category. So both the single tree and the forest are
    **marginally valid** (unconditional), *not* "Mondrian conformal predictors"
    in the ALRW2 §4.6.2 sense (which restrict the p-value to a taxonomy
    category and are leaf-conditional). This is now spelled out in the
    `ConformalMondrianTreeRegressor` / `ConformalMondrianForestRegressor`
    docstrings and at the top of `_tree_knot_solver.py` and
    `_forest_solver.py`.

---

## [0.4.0] — 2026-10-22

### Added
  - Module-level helper `_rank1_inverse_update(inv, x)` in `online_cp.regressors`
    that applies the matrix-inversion lemma for `(A + xx')^{-1}` and symmetrizes
    the result. Used by the ridge and kernel-ridge `learn_one` paths.

### Fixed
  - **Conformal Lasso: `_solve_lasso` now converges to the true optimum** — the
    coordinate-descent solver stopped on `max|delta beta| < tol` with
    `tol = 1e-6`.  That test is insufficient: a single coefficient can
    oscillate below the threshold each sweep while the subgradient is still far
    from `+/- lam`, so the loop halted early and returned a Lasso/elastic-net
    fit that is *not* the optimum.  A non-optimum starting fit is exactly what
    made the `ConformalLassoRegressor` homotopy (`predict`) diverge from the
    true piecewise-linear solution path and produce under-covering prediction
    intervals.  The solver now stops on the true KKT residual (active
    subgradient == `sign(beta)*lam`, inactive in `[-lam, lam]`), which
    converges to the (unique) optimum.  The rank criterion in
    `_find_intervals_in_piece` / `_t_in_prediction_set` / the Mondrian Lasso
    path remains `rank <= threshold` (ascending rank, 1 = smallest), which is
    the paper's criterion (Lei 2019, prelim.tex line 141 / method.tex line
    459): a candidate is kept iff the test residual is among the *smallest* in
    magnitude.  Verified: the homotopy interval now matches a brute-force grid
    reference implementing the paper's rank criterion on 11/12 random small
    problems (the 12th differs only by grid resolution), and
    `ConformalLassoRegressor.predict` is sub-millisecond to ~2 ms on
    well-conditioned (n >> p) problems.
  - **Numerical drift in online inverse updates** — the ridge `XTXinv` and kernel
    `Kinv` rank-1 (block) inverse updates are now symmetrized after each step
    (`0.5 * (M + M.T)`), eliminating the asymmetric round-off that accumulated
    over long online streams. Empirically this drops `Kinv` asymmetry from
    ~1e-7 to exactly 0 with no change to the predicted values. Users with
    near-collinear kernel data should still call `recompute_inverse()`
    periodically (or set `recompute_every`) to control diagonal drift.

### Changed
  - **ConformalRegressor order-statistic selectors** — `_get_lower` /
    `_get_upper` were refactored to use explicit `dict.get` rank lookups with
    documented ray-fallbacks (replacing `try/except KeyError`). Behavior is
    **provably identical** to the previous implementation (verified over 9000
    random trials, 0 differences); the change is for clarity and to pin the
    edge-case (out-of-range rank → unbounded ray) in tests.
  - **Ridge GCV: closed-form eigenbasis minimization** —
    `ConformalRidgeRegressor._tune_ridge_parameter` and
    `RidgePredictionMachine._tune_ridge_parameter` now factor `X^T X` **once**
    into an eigendecomposition and evaluate the GCV as O(n p) vector ops per
    candidate (instead of a fresh p×p inverse per evaluation, O(p³)), and
    minimise the 1-D GCV with `minimize_scalar` (bounded) rather than
    general-purpose Nelder-Mead. Result: **~12-20x faster** tuning, and the
    true GCV minimum is now attained (Nelder-Mead was under-converging toward
    the lower bound). The ridge fit is unchanged to <0.03% (the GCV is flat),
    so prediction intervals are unaffected. Pinned by
    `tests/test_regressors.py::test_ridge_gcv_eigenbasis_matches_inverse_gcv`.
  - **Lasso CV: warm-started homotopy** — `ConformalLassoRegressor._tune_lambda`
    now walks the lambda grid in descending order and warm-starts each fold's
    coordinate-descent fit from the previous lambda's solution (Lasso solutions
    are monotone in lambda, so nearby starts converge in far fewer sweeps).
    Same folds, same grid, same CV procedure -- now ~3x faster. Warm-starting
    can flip a *tie* between two adjacent grid points with identical CV MSE
    (pinned by `tests/test_lasso.py::test_autotune_selected_lambda_is_cv_optimal`,
    which asserts the selected lambda is CV-near-optimal rather than bit-identical
    to the cold version).
  - **Lasso homotopy loop: solve + vectorised breakpoints** —
    `ConformalLassoRegressor._run_homotopy` now (a) computes the active-set
    solve with `np.linalg.solve(Sigma_J, x_J)` instead of forming the full
    `np.linalg.inv(Sigma_J)` (numerically preferred, identical result), and
    (b) vectorises the per-piece `dt_primal` / `dt_dual` breakpoint searches
    (previously per-variable Python loops). Output is **identical** to the
    reference loop-based homotopy (pinned by
    `tests/test_lasso.py::TestRunHomotopyRefactor`, 40 random problems,
    0 interval differences), delivering a **~1.8x** speedup on `predict`.
  - **Lasso homotopy: vectorized per-piece rank check** —
    `ConformalLassoRegressor._find_intervals_in_piece` (called once per
    homotopy piece, ~twice per prediction) was vectorized: the per-sub-interval
    Python loop (an O(n) `np.abs(...) <= ...` rank scan per crossing) is
    replaced by a single broadcast over all sub-interval midpoints, and the
    Python-level `sorted(set(...))` over the crossing points is replaced by a
    C-level `np.unique`. The change is **provably equivalent** (verified against
    the original loop over 3000 random pieces, 0 differences) and is pinned by
    `tests/test_lasso.py::TestFindIntervalsInPiece`. It delivers a modest
    ~10% reduction in `predict` latency; the dominant remaining cost is the
    per-piece overhead in `_run_homotopy` (a `np.linalg.inv` and
    `np.setdiff1d` per active-set change), which is a separate, larger refactor.

### Added
  - Abstract base `ConformalPredictionSet` with a shared interface
    (`.is_empty`, `.is_discrete`, `.is_continuous`, `.width()`, `.__contains__`, `.coverage`).
  - `EmptyPredictionSet` — explicit sentinel for the empty set ∅.
  - `DiscretePredictionSet` — classifier label sets (`.elements`).
  - `ContinuousPredictionSet` — one or more **disjoint closed** intervals `[a, b]`,
    including rays, degenerate single points `[a, a]`, and `(-∞, ∞)`. Exposes
    `.intervals`, `.is_single_interval`, `.to_single_interval()`, and backward-compat
    `.lower`/`.upper`.
  - Unified `MultiLevelPredictionSet` (replaces both the regressor and classifier
    multi-level classes).
  - All now exported from the top-level `online_cp` namespace.

### Changed

- **Prediction-set return types** — regressor `predict`/`predict_set` now return
  `ContinuousPredictionSet` (and `MultiLevelPredictionSet` for array ε); classifier
  `predict` returns `DiscretePredictionSet`. Intervals are **topologically closed**
  `[a, b]` (boundaries included), matching the standard conformal-regression
  super-level set `{y : p(y) > ε}` = `{y : α(y) ≤ c}`.
- **Mondrian Lasso disjoint sets** — `MondrianConformalRegressor` now returns a
  proper disjoint `ContinuousPredictionSet` instead of collapsing multiple valid
  intervals to a single `[first, last]` interval.
- **Uniform CPS interface** — `DempsterHillConformalPredictiveSystem.predict_cpd` now
  accepts the standard `(x, return_update=False)` signature (the `x` argument is ignored,
  since the model is labels-only) and the redundant `predict` override was removed so it
  inherits the uniform base-class `predict`. `return_update=True` now returns
  `(cpd, {"labels_only": y})`.
- **ConformalMondrianTreeRegressor** — replaced O(n²) batch p-value evaluation with event-driven O(n log n) knot sweep algorithm.
  - Added `_build_knot_events()` method to generate knot-value + flag tuples with crossing-direction tags.
  - Added `_pvalue_from_sweep()` method to perform left-to-right O(n) sweep updating rank tallies in O(1) amortised time.
  - Knot events are tagged with +1 (entry) or -1 (exit) based on whether the outside-leaf nonconformity score crosses above or below the test score as the candidate y increases.
  - The p-value p(y) is piecewise-constant with O(n) algebraic breakpoints where NCM ranks change; the event-driven sweep finds the valid region {y : p(y) > ε} in O(n log n) time.
- **Mondrian tree CPS — leaf-local CPD** — `MondrianTreePredictionMachine.predict_cpd`
  now builds the CPD from the *category* of the test point (the leaf containing
  it, or, when that leaf holds no training data, the deepest ancestor whose
  subtree does — the empty-leaf walk-up): the interval-valued step CDF of the
  category's A training labels, with knots at the sorted category labels
  (ALRW2 §7.2 band). The previous implementation used the global empirical CDF
  of *all* training labels and left the computed leaf unused, so the partition
  did not drive the prediction. See `.roadmap/mondrian-cps-verification.md`
  for the construction and its finite-sample validity boundary.

### Removed / Deprecated

- `online_cp.regressors.ConformalPredictionInterval` — **deprecated** (use `ContinuousPredictionSet`).
  Kept as a `DeprecationWarning`-raising subclass with the legacy `(lower, upper, ε)` signature
  and `.lower`/`.upper` access.
- `online_cp.regressors.MultiLevelPredictionInterval` — **deprecated** (use `MultiLevelPredictionSet`).
- `online_cp.classifiers.ConformalPredictionSet` — **deprecated** (use `DiscretePredictionSet`).
  Kept as a `DeprecationWarning`-raising subclass for downstream compatibility.

### Fixed

- **Ruff Linting** — fixed import sorting (I001) and loop variable binding (B023) issues in tests.
- **Mondrian graphviz fallback** — `draw()` now degrades gracefully to the matplotlib backend when the `graphviz` Python package is installed but the system `dot` binary is missing, instead of crashing inside `dot`.
- **GitHub Pages Deployment** — fixed docs workflow to properly create virtual environment, install dependencies, and deploy documentation.
- **Mondrian CPD between-knot band** — `MondrianPredictiveDistributionFunction._cdf_bounds`
  returned the *next* knot's upper value for `y` strictly between knots,
  inflating the CPD band between knots (e.g. labels {1, 2}, y = 1.5 gave
  [0.5, 1.0] instead of [0.5, 0.5]). Fixed: the band collapses to the single
  CDF value `L[i] = U[i − 1]`; added a degenerate empty-category guard (band
  [0, 1] everywhere).
- **Mondrian CPD quantiles / prediction sets** — `_compute_quantile` used the
  τ-interpolated at-knot band instead of the single between-knot CDF value
  `U[j] = L[j + 1]`, making quantiles and prediction sets too narrow
  (e.g. `quantile(0.5, 0.5)` for labels {1, 2} returned 2.0 instead of just
  above 1.0). Fixed, plus the n = 0 (empty category) quantile rule
  (−∞ iff τ ≥ p).
- **`ConformalMondrianTreeRegressor.predict` empty-leaf path** — the A == 0
  branch (empty leaf → vacuous "total epistemic uncertainty" set) returned
  before caching `self._last_tree`, so `draw_partition()` after such a predict
  raised `RuntimeError`. The tree is now cached immediately after it is
  built, on all branches.
- **Mondrian notebook** — `notebooks/mondrian.ipynb` CPS section updated to the
  leaf-local construction (shallow tree, 800-point regression demo); the
  depth-vs-coverage trade-off at finite samples is documented inline.
- **k-NN tie-breaking: bag-function (permutation) invariance** — the October
  2026 12-module audit found three bare `np.argpartition` k-nearest selections
  that were unstable on distance ties, so the prediction changed with the
  training-row order on tie-rich data (a violation of the Mondrian/conformal
  bag-function requirement). Fixed by replacing them with a canonical
  `np.lexsort` tie-break:
  - `ConformalNearestNeighboursRegressor.compute_p_value` (test-point k-nearest
    → `lexsort((y, d))`, matching the training path in `_knn_predictions`);
    previously p was 1.0 for one insertion order and ≈ 0.71 for the other three.
  - `NearestNeighboursVennPredictor._compute_taxonomies` and
    `_compute_taxonomies_multiclass` (→ `lexsort((labels, d))`); previously the
    Abers p0/p1 ranged p0 0.43→0.0, p1 0.5→0.75 across orders.
  Regression guards: `tests/test_knn_regressor.py::test_pvalue_tie_invariant_across_insertion_orders`
  and `tests/test_venn_abers.py::TestNearestNeighboursVennPredictor::test_knn_taxonomy_tie_invariant_across_insertion_orders`.
  See `.roadmap/audit-2026-10.md`.

### Known issues

- **Lasso homotopy under-covers on some problems.**  The
  `ConformalLassoRegressor.predict` prediction set can be **narrower** than the
  true conformal set — i.e. it may exclude candidate labels whose p-value
  exceeds `epsilon` (anti-conservative, potentially overconfident intervals).
  This is a **pre-existing** correctness bug in the homotopy trace, **not**
  introduced by the performance changes in this release: the refactored
  `_run_homotopy` is provably behaviour-identical to the original (pinned by
  `tests/test_lasso.py::TestRunHomotopyRefactor`).  `compute_p_value` agrees
  with the theoretical definition; `predict` under-covers relative to it.
  Fixing the breakpoint bookkeeping in `_run_homotopy` is tracked separately
  and is **out of scope** for this performance-focused release.  Users who need
  guaranteed validity should rely on `compute_p_value` or on non-Lasso
  estimators until this is resolved.

---

## [0.3.1] — 2026-09-24
 
### Added
 
- **Mondrian trees & forests** (`online_cp`) — promoted the Mondrian process
  predictors from development to production and reorganised them under a new
  `online_cp.mondrian` subpackage.
  - **`MondrianTree`** (`online_cp.mondrian`) — a standalone Mondrian partition
    core: `grow(X, rng, lifetime, ...)`, `find_leaf`, `collect_leaves`,
    `struct_stats`, `to_dataframe`, `draw` / `draw_partition`. Takes an external
    RNG and is free of predictor-module dependencies. The partition is a bag
    function (permutation-invariant); string lifetimes (`'sqrt_n'`, `'density'`)
    grow a deterministic truncation of the master tree (Balog §2.3).
  - **`ConformalMondrianTreeClassifier`, `ConformalMondrianForestClassifier`**
    (`online_cp.classifiers`) — transductive conformal classifiers using
    Leaf-Local Laplace Smoothing as the nonconformity measure.
  - **`ConformalMondrianTreeRegressor`, `ConformalMondrianForestRegressor`**
    (`online_cp.regressors`) — conformal regressors using the leaf-residual NCM;
    the single tree solves the prediction interval exactly via an O(n log n)
    knot-point solver (vectorised p-values via binary search over the
    candidate-independent leaf scores).
  - **`MondrianVennPredictor`** (`online_cp.venn`) — a Venn predictor using the
    Mondrian leaf as the taxonomy category (bag function → Venn validity,
    ALRW2 Thm 6.4); refactored onto `MondrianTree`.
  - All six classes are exported from the top-level `online_cp` namespace and
    documented under *API Reference → Mondrian Prediction*.
  - The group-conditional wrappers `MondrianConformalClassifier` /
    `MondrianConformalRegressor` moved from `online_cp/mondrian.py` to
    `online_cp/mondrian/framework.py`; their public import path
    (`from online_cp import ...`) is unchanged.
  - Added property (permutation invariance) and adversarial (tie-break
    order-invariance) tests for the Mondrian partition, plus `save` / `load`
    round-trip tests for all five predictors.

- **Online (incremental) Mondrian predictors** — all four Mondrian conformal
  predictors gained an opt-in `online=True` mode for streaming data.
  - `ConformalMondrianTree{Classifier,Regressor}` keep a single persistent tree
    and `ConformalMondrianForest{Classifier,Regressor}` keep `n_trees`
    persistent trees. `predict` projects the test point into the partition with
    the `ExtendMondrianBlock` update (Roy & Teh 2009; Lakshminarayanan et al.
    2014) in `O(depth)` per tree instead of regrowing it from scratch. Batch
    mode remains the default and reference implementation.
  - `learn_one` persists the exact extension that `predict` scored (surfaced via
    `return_update=True` and an internal cache), so the realised stream is a
    single consistent draw of the Mondrian process — giving the clean online
    i.i.d.-error-sequence guarantee (ALRW2 §2.2.9), not merely per-step marginal
    validity. A staleness guard falls back to a fresh extension under
    delayed / out-of-order feedback.
  - Requires a fixed float `lifetime` and `max_depth=None` (the projective
    Mondrian regime); the persistent tree(s) are serialised by `save` / `load`.
  - Typical speedups over rebuilding each step (200 predict + learn, n 200→400):
    tree regressor ~6×, forest classifier ~6×, forest regressor ~3×.

- **Random Number Generation** — expanded `seed` and `rnd_state` arguments in regressors, classifiers, and betting strategies to accept `np.random.Generator` objects in addition to integer seeds.

- **Optimistic-FTRL Barrier Legendre Martingale** (`online_cp.martingale`) —
  added `OptimisticFTRLBarrierLegendreMartingale(orders, eta)` as a jumpless
  multivariate Legendre betting martingale using the Optimistic-FTRL + Barrier
  update rule (Wang et al., Algorithm 3) with the same product betting function
  family as `ProductLegendreJumper`.
  - Uses an exact analytical gradient for all `|K|`:
    $\nabla_{\epsilon_k}\ell_t = -\frac{P_k(p_t)}{1+\epsilon_k P_k(p_t)} + \frac{1}{Z(\epsilon)}\frac{\partial Z(\epsilon)}{\partial \epsilon_k}$.
  - Adds `_compute_Z_and_gradient(eps)` in `legendre.py`, computing both
    `Z(\epsilon)` and `\nabla Z(\epsilon)` exactly from precomputed
    Gaunt-coefficient terms.
  - Exported from both `online_cp.martingale` and top-level `online_cp`.
  - Test coverage added:
    - `tests/test_martingale_legendre.py`: behavioural tests plus regression
      test that `orders=[1]` matches a raw 1D Wang FTRL+Barrier loop exactly.
    - `tests/test_properties_adversarial.py`: adversarial properties A9/A10
      for density validity, positivity/finite wealth, and interior
      parameter stability (`|\epsilon_k| < 1`).
 
### Fixed

- **Ruff Linting** — fixed import sorting (I001) and loop variable binding (B023) issues in tests.
- **Mondrian graphviz fallback** — `draw()` now degrades gracefully to the
  matplotlib backend when the `graphviz` Python package is installed but the
  system `dot` binary is missing, instead of crashing inside `dot`.
- **GitHub Pages Deployment** — fixed docs workflow to properly create virtual environment, install dependencies, and deploy documentation.

---

## [0.3.0] — 2026-06-18

### Added

- **Legendre Jumper Martingales** (`online_cp.martingale`) — four new conformal
  test martingales based on Legendre polynomial betting, following:

  > "([LegendreJumper, preprint]).

  - `SimpleLegendreJumper(order, J, epsilon_grid)` — Algorithm 2; single-order
    Legendre polynomial basis with Markov expert chain.
  - `ProductLegendreJumper(orders, J, epsilon_grid)` — Algorithm 3; full
    Cartesian product state space E_1 × ⋯ × E_K with Z-normalised product
    betting function.
  - `VariationalLegendreJumper(orders, J, epsilon_grid)` — Algorithm 4;
    O(|K|·g) per-step linear alternative using independent sub-jumpers,
    consensus parameters, and precomputed Gaunt coefficients.
  - `CompositeLegendreJumper(base_class, J)` — arithmetic mean over multiple
    jump rates; analogue of `CompositeJumper` for Legendre families.
  - Utility functions: `shifted_legendre_poly`, `compute_normalization_Z`,
    `product_betting_value`, `STANDARD_GRID`.
  - All four classes exported from `online_cp` top-level.
  - 45 tests in `tests/test_martingale_legendre.py`; 2 adversarial leancheck
    properties in `tests/test_properties_adversarial.py` (A7, A8).

- **`VennPredictor` base class** (`online_cp.venn`) — shared abstract base for
  all Venn predictors, analogous to `ConformalClassifier`/`ConformalRegressor`:
  - Manages `label_space` initialisation and incremental updates
    (`_update_label_space_batch`, `_update_label_space_one`).
  - Provides `_empty_prediction()` and the taxonomy dispatch hook
    `_categories_for_hypothesis` / `_venn_predict_from_taxonomy` for
    subclasses that use partition-based taxonomies.
  - `VennAbersPredictor` and `NearestNeighboursVennPredictor` now inherit
    `VennPredictor`; all existing behaviour is unchanged.

  - **`PCA` transformer** (`online_cp.preprocessing`) — principal-component rotation
    for use as a preprocessing step in `Pipeline`.
    - Computes the unbiased sample covariance matrix and decomposes it via
      `numpy.linalg.eigh`; eigenvectors are sorted by descending explained variance
      and given a deterministic sign convention (largest-magnitude element positive).
    - Parameters: `n_components` (int or None), `mode` ("frozen"/"bag").
    - Attributes: `mean_`, `components_` (shape k×d), `singular_values_`, `n_`.
    - Full `save`/`load` serialization via `SerializableMixin`.
    - Primary use-case: axis-aligning features before Mondrian conformal methods to
      yield tighter, more balanced partitions.

- **`SVD` transformer** (`online_cp.preprocessing`) — truncated right-singular-vector
    projection for dimensionality reduction and multicollinearity removal.
    - Identical algorithm to `PCA`; adds a `center` parameter (default `True`).
      When `center=True` the result is numerically identical to `PCA`; `center=False`
      uses the raw (uncentred) Gram matrix with an `n` denominator.
    - Parameters: `n_components`, `mode`, `center`.
    - Full `save`/`load` serialization via `SerializableMixin`.
    - Primary use-case: stabilising `ConformalRidgeRegressor` and `RidgePredictionMachine`
      on near-collinear or high-dimensional feature matrices.

  - Both `PCA` and `SVD` exported from `online_cp` top-level.
  - 27 unit tests in `tests/test_preprocessing.py`.
  - 8 round-trip serialization tests in `tests/test_save_load.py`.
  - 2 leancheck orthonormality properties (P22, P23) in `tests/test_properties.py`.
  - `docs/api/pipeline.md` updated with mkdocstrings entries for both classes.

### Changed

- **`ConformalSupportVectorMachine` nonconformity measure** — default NCM
  changed from Lagrange multiplier (`alpha_i`) to signed margin
  (`-(y_i · f(x_i))`, where `f` is the SVM decision function). The margin
  NCM is continuous (no ties), improving efficiency (smaller prediction sets)
  on noisy and overlapping data while preserving the coverage guarantee.
  The original `alpha` NCM is retained via `nonconformity='alpha'`; the new
  default is `nonconformity='margin'`. The multiclass same-class restriction
  required for validity in OVR decomposition applies to both NCMs.

- **`online_cp.martingale` is now a package** (`martingale/`) split into
  submodules `base`, `jumpers`, `sleepers`, `wrappers`, `legendre`. All
  existing public names remain importable at the same paths — no breakage.

### Added

- **Save / load serialization** — all model classes now support `save(filepath)` /
  `cls.load(filepath)` round-trips:
  - `SerializableMixin` in `online_cp._serialization` — declarative mixin; subclasses
    list `_SAVE_PARAMS`, `_SAVE_STATE`, `_SAVE_CALLABLES`, `_PARAM_MAP` tuples; the
    mixin provides generic `save`/`load` without boilerplate.
  - **Exact RNG reproducibility**: the full `bit_generator.state` dict is saved, not
    just the seed, so predictions are identical after any number of online updates.
  - **Named-callable registry**: `@register_callable("name")` decorator + exported
    helpers `to_token` / `from_token`.  Module-level functions and `Kernel` objects
    round-trip automatically; lambdas raise `SerializationError` with a clear message.
  - **Versioned envelope**: each file records `format_version`, `library_version`, and
    `class`; a `UserWarning` is emitted on library-version mismatch; an error is raised
    on class mismatch or unsupported format version.
  - Coverage: `ConformalRidgeRegressor`, `KernelConformalRidgeRegressor`,
    `ConformalNearestNeighboursRegressor`, `ConformalLassoRegressor`,
    `ConformalNearestNeighboursClassifier`, `ConformalSupportVectorMachine`,
    `RidgePredictionMachine`, `KernelRidgePredictionMachine`,
    `NearestNeighboursPredictionMachine`, `DempsterHillConformalPredictiveSystem`,
    `VennAbersPredictor`, `NearestNeighboursVennPredictor`,
    `ConformalMondrianTreeClassifier`, `ConformalMondrianForestClassifier`,
    `ConformalMondrianTreeRegressor`, `ConformalMondrianForestRegressor`,
    `MondrianConformalRegressor`, `MondrianConformalClassifier`,
    `ConformalPredictiveDecisionMaker` (custom), `Pipeline` (custom, preserves
    bag-mode raw training data).
  - New public exports: `SerializationError`, `register_callable`.
  - 59 round-trip tests in `tests/test_save_load.py`.

- **Decision-making module** (`online_cp.decision`):
  - `ConformalPredictiveDecisionMaker`: Vovk & Bendtsen (2018) Algorithm 1 —
    maintains one CPS per decision, trained on utility-transformed labels.
  - `UtilityFunction`: bundles a utility callable with its decision space.
  - `cps_decision`, `cps_expected_utilities`: single-CPD decision making.
  - `venn_decision`, `venn_expected_utilities`: Venn multiprobability decisions.
  - `alpha_utility`, `alpha_regret`: Hurwicz and minimax-regret criteria.
- **Calibration diagnostics**:
  - `CalibrationError` metric (binned ECE, uniform/quantile strategies,
    `use_hypothesis` mode for Venn validity checking).
  - `plot_reliability_diagram`, `plot_reliability_diagram_venn`,
    `plot_sharpness`, `plot_pit_histogram`, `plot_calibration_conditional`.
- **Venn/probabilistic metrics**: `BrierScore`, `LogLoss`, `Width` for
  scoring Venn multiprobability predictions.
- **CPD scoring metrics**: `TruncatedCRPS`, `ConformalCRPS` (exact
  piecewise-constant summation, no numerical quadrature).
- **sklearn wrapper improvements**:
  - `warm_start` parameter ("auto"/True/False) on `ConformalClassifierWrapper`.
  - `n_jobs` parameter for parallel label loop via joblib.
  - Base fit caching between predict calls (invalidated on `learn_one`).
- `VennAbersPredictor`: multiclass support (|Y| > 2) via OVR isotonic
  calibration. All 4 scorers (ridge, kernel_ridge, knn, svm) supported.
- `VennAbersPredictor`: kernel-ridge scorer added.
- `MulticlassVennPrediction`: output type for multiclass Venn predictors —
  |Y| × |Y| multiprobability matrix with `.point` aggregation property.
- `NearestNeighboursVennPredictor`: Online Venn predictor with k-NN voting
  taxonomy (ALRW2 §6.2). Binary and multiclass.
- `VennAbersPredictor`: Full online Venn-Abers predictor (Algorithm 6.1,
  ALRW2 §6.4). First known Python implementation of full/transductive variant.
- `VennPrediction`: Unified output type for all Venn predictors.
- `log_loss_point(p0, p1)`, `brier_point(p0, p1)`: merge Venn pairs into
  single probabilities minimising log loss / Brier loss.
- `ConformalNearestNeighboursRegressor`: Online conformal k-NN regressor
  (§2.4, ALRW2) with leave-one-out predictions, configurable k,
  mean/median aggregation, and custom distance functions.
- `VilleWrapper`: Ville's inequality procedure (§8.4.1, ALRW2).
- `SleeperStayer`: Algorithm 9.4 (ALRW2) for change-point detection.
- `SleeperDrifter`: Algorithm 9.5 (ALRW2) for gradual drift detection.
- `CUSUMWrapper`: Page CUSUM wrapper (§8.3, ALRW2).
- `ShiryaevRobertsWrapper`: Shiryaev-Roberts wrapper (§8.3, ALRW2).
- `PiecewiseConstantBetting`: betting function f_{(a,b)} (§9.2, ALRW2).
- `plot_detector`: visualise change-point detection wrappers with alarm markers.
- `kernel_induced_distance`, `kernel_matrix_to_distance_matrix`: convert
  kernels to distance metrics for k-NN methods.
- Label-conditional Mondrian classifier (`category_fn='label'`).
- Type annotations on all public API methods.
- "Which method?" decision guide (`docs/guide.md`, `notebooks/guide.ipynb`).
- Benchmarking infrastructure: 5 datasets, 12 model configs, CLI.
- **API contract specification** (`.roadmap/REQUIREMENTS.md`):
  - Formal interface contracts for all 8 module categories: regressors, classifiers, Venn, CPS, martingales, betting strategies, decision-making, evaluation.
  - Versioning & deprecation policy (SemVer, 1-minor deprecation cycle).
  - Stability classification (Stable/Beta/Experimental per category).
  - Thread safety disclaimer.
- **Weak & Lazy Teacher evaluation** (ALRW2, §3.3): all four progressive-
  validation functions (`progressive_val`, `iter_progressive_val`,
  `progressive_val_venn`, `iter_progressive_val_venn`) now accept a
  `delay` parameter (int or callable `(step, x, y) → int`) that schedules
  labels in a min-heap priority queue and resolves them when they arrive,
  directly implementing Vovk's teaching-schedule formalism:
  - **Weak / slow teacher**: fixed or dynamic label lag; LIL-rate asymptotic
    validity preserved for invariant conformal predictors (Thm 3.7–3.11).
  - **Lazy teacher**: pass `y = None` in stream items to skip metric update
    and learning for that step while still emitting a prediction.
  - `iter_*` functions emit a final teardown snapshot after the stream is
    exhausted so the last yielded snapshot is always fully resolved.
  - `delay=0` (default) is backward-compatible with prior behaviour.

### Fixed

- **Property test suite aligned with LeanCheck idiom** (`tests/test_properties.py`,
  `tests/test_properties_adversarial.py`):
  - `leancheck.precondition()` now used for all vacuous-case guards (8 locations).
    Previously `if condition: return True` inflated the passed-test count; skipped
    cases are now reported honestly (e.g. `passed 354 tests` instead of `360`).
  - Domain-specific `Enumerator` types registered as float subclasses:
    `Epsilon` (12 significance levels including 0.01, 0.02), `UnitProb` (τ, p₀/p₁
    on a 101-point [0, 1] grid), `PValue` (99-point open-(0, 1) grid). Property
    signatures now express domain constraints directly; int→domain helper functions
    (`_eps`, `_unit_prob`, `_tau_val`, `_pvals`) removed. LeanCheck exhausts finite
    enumerators and reports `(exhausted)` — nesting properties now confirm complete
    pairwise coverage at 132 tests, CPD boundary conditions at 101 tests.
  - Three-tier test budget (`_TESTS_SLOW = 360`, `_TESTS_MED = 720`,
    `_TESTS_FAST = 3600`) replaces the former two-tier `MAX_TESTS = 200` / 500 split.
    Sequence-loop and matrix-decomposition properties were previously misclassified
    as "fast"; they now use the correct MED tier. `minimum_training_set` properties
    switched from `k: int` with modular arithmetic (wasted 3500+ repetitions at 3600
    tests) to `eps: PValue` (exhausted at 99 tests in < 5 ms).
  - `leancheck.main(verbose=True, exit_on_failure=False)` added to both files so
    `python3 tests/test_properties.py` runs all properties with LeanCheck's native
    per-property report.
  - `_check()` wrapper removed; all `test_*` functions call `leancheck.check()`
    directly with an explicit, named budget constant.

- **martingale.py direct script execution**: Handle relative imports with try/except fallback for both package context and direct script execution (needed for CI `run-modules` step).
- **Holistic audit findings** (pre-v0.3.0 freeze):
  - Exported but undocumented classes added to API docs: `Kernel`, `CustomKernel` (kernels.md), `ConformalPredictiveDecisionMaker` (decision.md), `MulticlassVennPrediction` (venn.md).
  - New dedicated documentation page for betting strategies (`docs/api/betting.md`, was scattered in martingale.md).
  - Removed experimental `ConformalClassifierWrapper` reference from README (not exported).
  - Version alignment: CITATION.cff updated 0.1.1 → 0.2.0.

### Changed

- **Documentation pass** — all public docstrings enriched for v0.3.0:
  ALRW2 section/theorem citations, MathJax LaTeX formulas, property
  classifications (proper scoring rules vs. efficiency criteria), and full
  parameter docs across all modules. RST directives (`.. math::`,
  `.. warning::`) converted to MkDocs/admonition syntax. Pre-existing
  broken module-level doctests fixed (`evaluate`, `Metrics`, `PluginMartingale`,
  `UtilityFunction`). `martingale_legendre_dev.py` removed (superseded by
  `legendre.py`).

- **BREAKING**: `VennPrediction` is now a unified class for binary *and*
  multiclass predictions. Binary: `VennPrediction.binary(p0, p1)`.
  Multiclass: `VennPrediction(probs, label_space)`.
- **BREAKING**: Label-space policy for `NearestNeighboursVennPredictor` and
  conformal classifiers: default is now `label_space=None` (adaptive).
  Pass explicit `label_space=[...]` to lock.
- **BREAKING**: `VennAbersPrediction` renamed to `VennPrediction`.
- **BREAKING**: `CRPS` now delegates to `TruncatedCRPS` (identical
  behaviour, emits deprecation warning).
- Decision criteria renamed: `alpha_utility` / `alpha_regret` (was
  `hurwicz` / `minimax_regret`).
- Martingale architecture: martingales are pure evidence processes;
  statistical decision procedures are separate wrappers.
- CPS module: removed unnecessary parameter constraints, improved
  performance with `solve_triangular`, improved tie handling.
- `GaussianKDE` numba functions use `cache=False` to avoid stale bytecode.
- API consistency fixes: `PeriodicKernel.name`, `LinearCombinationKernel.name`,
  `evaluate.py` tau handling, `predict()` canonical on Venn/CPS.
- README updated with decision-making section, expanded Features table,
  and proper references (Lei 2019, Vovk & Bendtsen 2018).

### Removed

- `update_martingale_value()` alias — use `.update(p)` directly.
- `warnings` and `warning_level` parameters from martingale constructors.
- `check_warning()`, `.max`, `.log_max` from martingale base class.
- `conformal_expectation` from CPS module (use `cps_decision` instead).

## [0.2.0] — 2026-05-19

### Added

- **Mondrian conformal prediction**: `MondrianConformalRegressor` and `MondrianConformalClassifier` for group-conditional coverage via a single pooled model with category-filtered calibration.
- **Streaming evaluation**: `progressive_val()` and `iter_progressive_val()` — River-style test-then-train loops with composable metrics.
- **Plotting utilities**: `plot_coverage`, `plot_martingale`, `plot_intervals`, `plot_set_sizes`.
- **Composable metrics module**: `ErrorRate`, `IntervalWidth`, `WinklerScore`, `CRPS`, `SetSize`, `ObservedExcess`, `ObservedFuzziness` — combine with `+`, query with `.get()` and `.cumulative_mean()`.
- **Optional numba acceleration**: install with `pip install online-cp[fast]` for faster Lasso homotopy and KDE.
- **Multi-level predictions**: pass `epsilon=[0.01, 0.05, 0.1]` to get predictions at multiple significance levels in a single call.

### Changed

- Martingale module redesigned: cleaner API with `PluginMartingale`, `SimpleMixtureMartingale`, `SimpleJumper`, `CompositeJumper`.
- Development status upgraded from Pre-Alpha to Alpha.

## [0.1.1] — 2024-12-01

### Added

- Initial release on PyPI.
- `ConformalRidgeRegressor`, `KernelConformalRidgeRegressor`, `ConformalLassoRegressor`.
- `ConformalNearestNeighboursClassifier`, `ConformalSupportVectorMachine`.
- Conformal predictive systems: `RidgePredictionMachine`, `KernelRidgePredictionMachine`, `NearestNeighboursPredictionMachine`, `DempsterHillConformalPredictiveSystem`.
- Kernel library: `GaussianKernel`, `LinearKernel`, `PolynomialKernel`, `PeriodicKernel`, `LinearCombinationKernel`.
- Test martingales: `PluginMartingale`, `SimpleMixtureMartingale`.

[0.2.0]: https://github.com/egonmedhatten/online-cp/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/egonmedhatten/online-cp/releases/tag/v0.1.1
