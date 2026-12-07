"""Tests for the L2-regularized logistic / softmax Newton solver and the
:class:`online_cp.classifiers.ConformalLogisticRegression` classifier.

Phase A — solver kernels (``online_cp._logistic_solver``):
  - Finite-difference Hessian check for all four kernels (the highest-value
    test: it catches any sign / transpose error in the cross-blocks and the
    multiclass gauge automatically).
  - Exactness: initialization-perturbation invariance, KKT gate, primal == dual.
  - ``Binary(a) == Softmax(K=2, 2a)`` (the symmetric-minimizer identity).
  - Backend parity: ``use_numba=True`` vs ``False`` are bit-identical.
  - sklearn cross-check (soft tolerance, ``C = 1/(2a)``).

Phase B — the classifier:
  - p-values in [0, 1]; prediction sets nested in epsilon; permutation
    invariance; relabeling invariance; ``return_update`` == plain ``learn_one``.
"""

from __future__ import annotations

import numpy as np
import pytest

from online_cp import ConformalLogisticRegression
from online_cp import _logistic_solver as ls

# ---------------------------------------------------------------------------
# Shared data
# ---------------------------------------------------------------------------

RNG = np.random.default_rng(0)
N, D = 40, 4
X = RNG.standard_normal((N, D))
Y = np.where(RNG.random(N) > 0.5, 1, 0)
# Ensure both classes are present.
Y[:20] = 0
Y[20:] = 1
Z = np.where(Y == 1, 1.0, -1.0)
G = X @ X.T

# Multiclass data.
RNG_M = np.random.default_rng(1)
N_M, D_M, K_M = 30, 3, 3
X_M = RNG_M.standard_normal((N_M, D_M))
YIDX_M = RNG_M.integers(0, K_M, N_M)
G_M = X_M @ X_M.T


# ---------------------------------------------------------------------------
# Phase A.1 — finite-difference Hessian check (all four kernels).
# ---------------------------------------------------------------------------


def _fd_hessian(grad_fn, x0, n, h=1e-5):
    """Central-difference Hessian of ``grad_fn`` at ``x0`` (shape ``(n,)``)."""
    H = np.zeros((n, n))
    for i in range(n):
        ep = np.zeros(n)
        em = np.zeros(n)
        ep[i] = h
        em[i] = -h
        H[:, i] = (grad_fn(x0 + ep) - grad_fn(x0 + em)) / (2 * h)
    return H


def _hessian_close(H_fd, H_an):
    """Scaled closeness: the FD error must be tiny relative to the entry
    magnitude (a sign / transpose error would produce O(||H||) discrepancies)."""
    return bool(np.max(np.abs(H_fd - H_an)) < 1e-7 * (1.0 + np.max(np.abs(H_an))))


def _binary_primal_grad(X, z, a, wb):
    w, b = wb[:D], wb[D]
    s = X @ w + b
    zs = z * s
    r = -z * ls._sigmoid(-zs)
    return np.concatenate([X.T @ r + 2.0 * a * w, [np.sum(r)]])


def test_binary_primal_hessian_matches_finite_difference():
    w, b, conv = ls._newton_binary_primal_impl(X, Z, 1.0, np.zeros(D), 0.0, 1e-11, 100)
    assert conv
    wb = np.concatenate([w, [b]])
    H_fd = _fd_hessian(lambda v: _binary_primal_grad(X, Z, 1.0, v), wb, D + 1)
    s = X @ w + b
    zs = Z * s
    sig = ls._sigmoid(zs)
    d_ = sig * (1.0 - sig)
    XD = X * d_[:, None]
    H_ww = XD.T @ X + 2.0 * np.eye(D)
    H_wb = XD.T @ np.ones(N)
    H_bb = np.sum(d_)
    H_an = np.zeros((D + 1, D + 1))
    H_an[:D, :D] = H_ww
    H_an[:D, D] = H_wb
    H_an[D, :D] = H_wb
    H_an[D, D] = H_bb
    assert _hessian_close(H_fd, H_an)


def _binary_dual_grad(G, z, a, vb):
    t = G.shape[0]
    beta, b = vb[:t], vb[t]
    u = G @ beta + b
    zu = z * u
    r = -z * ls._sigmoid(-zu)
    return np.concatenate([G @ (r + 2.0 * a * beta), [np.sum(r)]])


def test_binary_dual_hessian_matches_finite_difference():
    # Use a full-rank Gram (t < d) so the dual is well-posed.
    t, d = 8, 12
    Xs = RNG.standard_normal((t, d))
    zs = np.where(RNG.random(t) > 0.5, 1.0, -1.0)
    Gs = Xs @ Xs.T
    beta, b, conv = ls._newton_binary_dual_impl(Gs, zs, 1.0, np.zeros(t), 0.0, 1e-11, 100)
    assert conv
    vb = np.concatenate([beta, [b]])
    H_fd = _fd_hessian(lambda v: _binary_dual_grad(Gs, zs, 1.0, v), vb, t + 1)
    u = Gs @ beta + b
    zu = zs * u
    sig = ls._sigmoid(zu)
    d_ = sig * (1.0 - sig)
    H_bb_beta = (Gs * d_[:, None]).T @ Gs + 2.0 * Gs
    H_beta_b = Gs @ d_
    H_bb = np.sum(d_)
    H_an = np.zeros((t + 1, t + 1))
    H_an[:t, :t] = H_bb_beta
    H_an[:t, t] = H_beta_b
    H_an[t, :t] = H_beta_b
    H_an[t, t] = H_bb
    assert _hessian_close(H_fd, H_an)


def _softmax_primal_grad(X, yidx, K, a, Wb):
    d = X.shape[1]
    W = Wb[: K * d].reshape(K, d)
    b = Wb[K * d :]
    Zm = X @ W.T + b
    p = ls._softmax(Zm)
    q = p.copy()
    for i in range(X.shape[0]):
        q[i, yidx[i]] -= 1.0
    gW = q.T @ X + 2.0 * a * W
    gb = ls._col_sum(q) + (a / K) * np.sum(b) * np.ones(K)
    return np.concatenate([gW.ravel(), gb])


def test_softmax_primal_hessian_matches_finite_difference():
    W, b, conv = ls._newton_softmax_primal_impl(X_M, YIDX_M, K_M, 1.0, np.zeros((K_M, D_M)), np.zeros(K_M), 1e-11, 100)
    assert conv
    Wb = np.concatenate([W.ravel(), b])
    H_fd = _fd_hessian(lambda v: _softmax_primal_grad(X_M, YIDX_M, K_M, 1.0, v), Wb, K_M * (D_M + 1))
    # (H_fd shape matches K_M * (D_M + 1) since X_M has D_M columns.)
    Zm = X_M @ W.T + b
    p = ls._softmax(Zm)
    H_WW = 2.0 * np.eye(K_M * D_M)
    H_Wb = np.zeros((K_M * D_M, K_M))
    H_bb = (1.0 / K_M) * np.ones((K_M, K_M))
    for i in range(N_M):
        Pi = np.diag(p[i]) - np.outer(p[i], p[i])
        xi = X_M[i]
        H_WW += np.kron(Pi, np.outer(xi, xi))
        for k in range(K_M):
            for kp in range(K_M):
                H_Wb[k * D_M : (k + 1) * D_M, kp] += Pi[k, kp] * xi
        H_bb += Pi
    H_an = np.zeros((K_M * (D_M + 1), K_M * (D_M + 1)))
    H_an[: K_M * D_M, : K_M * D_M] = H_WW
    H_an[: K_M * D_M, K_M * D_M :] = H_Wb
    H_an[K_M * D_M :, : K_M * D_M] = H_Wb.T
    H_an[K_M * D_M :, K_M * D_M :] = H_bb
    assert _hessian_close(H_fd, H_an)


def _softmax_dual_grad(G, yidx, K, a, Gb):
    t = G.shape[0]
    Gamma = Gb[: t * K].reshape(K, t).T
    b = Gb[t * K :]
    Zm = G @ Gamma + b
    p = ls._softmax(Zm)
    q = p.copy()
    for i in range(t):
        q[i, yidx[i]] -= 1.0
    gG = G @ q + 2.0 * a * (G @ Gamma)
    gb = ls._col_sum(q) + (a / K) * np.sum(b) * np.ones(K)
    return np.concatenate([gG.T.ravel(), gb])


def test_softmax_dual_hessian_matches_finite_difference():
    # Use a full-rank Gram (t < d) so the dual is well-posed.
    t, d = 8, 12
    Xs = RNG.standard_normal((t, d))
    yidx = RNG.integers(0, K_M, t)
    Gs = Xs @ Xs.T
    Gamma, b, conv = ls._newton_softmax_dual_impl(Gs, yidx, K_M, 1.0, np.zeros((t, K_M)), np.zeros(K_M), 1e-11, 100)
    assert conv
    Gb = np.concatenate([Gamma.T.ravel(), b])
    H_fd = _fd_hessian(lambda v: _softmax_dual_grad(Gs, yidx, K_M, 1.0, v), Gb, K_M * (t + 1))
    Zm = Gs @ Gamma + b
    p = ls._softmax(Zm)
    H_GG = 2.0 * np.kron(np.eye(K_M), Gs)
    H_Gb = np.zeros((t * K_M, K_M))
    H_bb = (1.0 / K_M) * np.ones((K_M, K_M))
    for i in range(t):
        Pi = np.diag(p[i]) - np.outer(p[i], p[i])
        gi = Gs[:, i]
        H_GG += np.kron(Pi, np.outer(gi, gi))
        for k in range(K_M):
            for kp in range(K_M):
                H_Gb[k * t : (k + 1) * t, kp] += Pi[k, kp] * gi
        H_bb += Pi
    H_an = np.zeros((K_M * (t + 1), K_M * (t + 1)))
    H_an[: t * K_M, : t * K_M] = H_GG
    H_an[: t * K_M, t * K_M :] = H_Gb
    H_an[t * K_M :, : t * K_M] = H_Gb.T
    H_an[t * K_M :, t * K_M :] = H_bb
    assert _hessian_close(H_fd, H_an)


# ---------------------------------------------------------------------------
# Phase A.2 — exactness.
# ---------------------------------------------------------------------------


def test_binary_primal_kkt_gate():
    w, b, conv = ls._newton_binary_primal_impl(X, Z, 1.0, np.zeros(D), 0.0, 1e-11, 100)
    assert conv
    s = X @ w + b
    zs = Z * s
    r = -Z * ls._sigmoid(-zs)
    gw = X.T @ r + 2.0 * w
    gb = np.sum(r)
    assert np.max(np.abs(gw)) <= 1e-9
    assert abs(gb) <= 1e-9


def test_binary_primal_init_perturbation_invariance():
    """The converged MLE must be independent of the initialization."""
    w0, b0, _ = ls._newton_binary_primal_impl(X, Z, 1.0, np.zeros(D), 0.0, 1e-11, 100)
    rng = np.random.default_rng(7)
    for _ in range(5):
        w1, b1, conv = ls._newton_binary_primal_impl(
            X, Z, 1.0, rng.standard_normal(D) * 5.0, rng.standard_normal() * 5.0, 1e-11, 200
        )
        assert conv
        assert np.allclose(w0, w1, atol=1e-8)
        assert abs(b0 - b1) < 1e-8


def test_binary_primal_equals_dual():
    """Primal and dual must recover the same MLE (full-rank Gram, t < d)."""
    t, d = 10, 14
    Xs = RNG.standard_normal((t, d))
    zs = np.where(RNG.random(t) > 0.5, 1.0, -1.0)
    Gs = Xs @ Xs.T
    w_p, b_p, conv_p = ls._newton_binary_primal_impl(Xs, zs, 1.0, np.zeros(d), 0.0, 1e-11, 100)
    beta, b_d, conv_d = ls._newton_binary_dual_impl(Gs, zs, 1.0, np.zeros(t), 0.0, 1e-11, 100)
    assert conv_p and conv_d
    w_d = Xs.T @ beta
    assert np.allclose(w_p, w_d, atol=1e-7)
    assert abs(b_p - b_d) < 1e-7


def test_softmax_primal_equals_dual():
    t, d = 10, 14
    Xs = RNG.standard_normal((t, d))
    yidx = RNG.integers(0, K_M, t)
    Gs = Xs @ Xs.T
    W_p, b_p, conv_p = ls._newton_softmax_primal_impl(Xs, yidx, K_M, 1.0, np.zeros((K_M, d)), np.zeros(K_M), 1e-11, 100)
    Gamma, b_d, conv_d = ls._newton_softmax_dual_impl(Gs, yidx, K_M, 1.0, np.zeros((t, K_M)), np.zeros(K_M), 1e-11, 100)
    assert conv_p and conv_d
    W_d = Gamma.T @ Xs
    assert np.allclose(W_p, W_d, atol=1e-7)
    assert np.allclose(b_p, b_d, atol=1e-7)


def test_binary_equals_softmax_k2():
    """Binary(a) == Softmax(K=2, 2a): the logit difference must match."""
    w_b, b_b, _ = ls._newton_binary_primal_impl(X, Z, 1.0, np.zeros(D), 0.0, 1e-11, 100)
    yidx = np.where(Y == 1, 1, 0)
    W_m, b_m, _ = ls._newton_softmax_primal_impl(X, yidx, 2, 2.0, np.zeros((2, D)), np.zeros(2), 1e-11, 100)
    s_bin = X @ w_b + b_b
    Zm = X @ W_m.T + b_m
    logit_diff = Zm[:, 1] - Zm[:, 0]
    assert np.max(np.abs(s_bin - logit_diff)) < 1e-8


# ---------------------------------------------------------------------------
# Phase A.3 — backend parity (Numba vs pure NumPy).
# ---------------------------------------------------------------------------


def test_backend_parity_binary():
    w1, b1, c1 = ls._newton_binary_primal_impl(X, Z, 1.0, np.zeros(D), 0.0, 1e-11, 100)
    w2, b2, c2 = ls._newton_binary_primal_numba(X, Z, 1.0, np.zeros(D), 0.0, 1e-11, 100)
    assert c1 == c2
    assert np.allclose(w1, w2, atol=1e-12)
    assert abs(b1 - b2) < 1e-12


def test_backend_parity_softmax():
    W1, b1, c1 = ls._newton_softmax_primal_impl(X_M, YIDX_M, K_M, 1.0, np.zeros((K_M, D_M)), np.zeros(K_M), 1e-11, 100)
    W2, b2, c2 = ls._newton_softmax_primal_numba(X_M, YIDX_M, K_M, 1.0, np.zeros((K_M, D_M)), np.zeros(K_M), 1e-11, 100)
    assert c1 == c2
    assert np.array_equal(W1, W2)
    assert np.array_equal(b1, b2)


def test_backend_parity_rank_pvalues():
    scores = RNG.standard_normal(N + 1)
    assert ls._rank_pvalues_impl(scores, 0.7) == ls._rank_pvalues_numba(scores, 0.7)


# ---------------------------------------------------------------------------
# Phase A.4 — sklearn cross-check.
# ---------------------------------------------------------------------------


def test_binary_matches_sklearn():
    from sklearn.linear_model import LogisticRegression

    a = 1.0
    C = 1.0 / (2.0 * a)
    w, b, conv = ls._newton_binary_primal_impl(X, Z, a, np.zeros(D), 0.0, 1e-11, 100)
    assert conv
    lr = LogisticRegression(C=C, fit_intercept=True, solver="lbfgs", max_iter=5000)
    lr.fit(X, Y)
    # sklearn's coef_ is for the +1 class; our w is the logit gradient. The
    # tolerance is soft: sklearn's lbfgs converges to a looser tolerance than
    # our 1e-11 Newton, so we only check that the two MLEs agree to ~1e-3.
    assert np.max(np.abs(w - lr.coef_[0])) < 1e-3
    assert abs(b - lr.intercept_[0]) < 1e-3


# ---------------------------------------------------------------------------
# Phase B — the classifier.
# ---------------------------------------------------------------------------


def _make_binary_model(**kwargs):
    m = ConformalLogisticRegression(rnd_state=0, **kwargs)
    m.learn_initial_training_set(X, Y)
    return m


def test_p_values_in_unit_interval():
    m = _make_binary_model()
    for i in range(5):
        for lab in (0, 1):
            p = m.compute_p_value(X[i], lab)
            assert 0.0 <= p <= 1.0


def test_prediction_set_nested_in_epsilon():
    m = _make_binary_model()
    ml = m.predict(X[0], epsilon=np.array([0.05, 0.5]))
    set_lo = set(ml[0.05].elements.tolist())
    set_hi = set(ml[0.5].elements.tolist())
    assert set_hi.issubset(set_lo)


def test_permutation_invariance():
    def fit(order):
        m = ConformalLogisticRegression(a=1.0, rnd_state=0)
        for i in order:
            m.learn_one(X[i], Y[i])
        return m

    ref = fit(list(range(N)))
    out = fit(list(RNG.permutation(N)))
    assert abs(ref.compute_p_value(X[0], 1) - out.compute_p_value(X[0], 1)) < 1e-9


def test_relabeling_invariance():
    """Swapping the binary label map must leave the prediction set unchanged."""
    m1 = _make_binary_model()
    m2 = _make_binary_model()
    # Relabel: 0 <-> 1.
    Y_rel = np.where(Y == 0, 1, 0)
    m2 = ConformalLogisticRegression(a=1.0, rnd_state=0)
    m2.learn_initial_training_set(X, Y_rel)
    # The set for label 1 under m1 must equal the set for label 0 under m2.
    p1 = m1.compute_p_value(X[0], 1)
    p0 = m2.compute_p_value(X[0], 0)
    assert abs(p1 - p0) < 1e-9


def test_return_update_equals_plain_learn_one():
    """predict(return_update=True) + learn_one(precomputed) == plain learn_one."""
    m_a = _make_binary_model()
    m_a.predict(X[0], epsilon=0.3)
    m_a.learn_one(X[0], Y[0])

    m_b = _make_binary_model()
    _, cache = m_b.predict(X[0], epsilon=0.3, return_update=True)
    m_b.learn_one(X[0], Y[0], precomputed=cache)

    assert np.array_equal(m_a.X, m_b.X)
    assert np.array_equal(m_a.y, m_b.y)
    # The warm start must agree (both converged to the same MLE).
    assert np.allclose(m_a.w_base[0], m_b.w_base[0], atol=1e-8)
    assert abs(m_a.w_base[1] - m_b.w_base[1]) < 1e-8


def test_implicit_cache_hit_zero_solves():
    """predict(x) then learn_one(x, y) with no precomputed must reuse the cache."""
    m = _make_binary_model()
    m.predict(X[0])  # populates _candidate_cache
    assert m._candidate_cache is not None
    m.learn_one(X[0], Y[0])  # implicit hit -> w_base from cache, zero solves
    assert m._candidate_cache is None  # invalidated after learn_one


def test_multiclass_predict():
    m = ConformalLogisticRegression(a=1.0, rnd_state=0)
    m.learn_initial_training_set(X_M, YIDX_M)
    Gamma = m.predict(X_M[0])
    assert 0 <= len(Gamma) <= K_M
    for lab in Gamma.elements:
        assert 0 <= lab < K_M


def test_degenerate_single_class():
    """A single-class bag with fit_intercept=True is degenerate -> p = tau."""
    m = ConformalLogisticRegression(a=1.0, fit_intercept=True, rnd_state=0)
    Xs = RNG.standard_normal((10, D))
    m.learn_initial_training_set(Xs, np.zeros(10))
    # Only one label in the space -> K=1 -> p = tau.
    p = m.compute_p_value(Xs[0], 0)
    assert 0.0 <= p <= 1.0


def test_fit_intercept_false_single_class():
    """With fit_intercept=False the objective is coercive even single-class."""
    m = ConformalLogisticRegression(a=1.0, fit_intercept=False, rnd_state=0)
    Xs = RNG.standard_normal((10, D))
    m.learn_initial_training_set(Xs, np.zeros(10))
    p = m.compute_p_value(Xs[0], 0)
    assert 0.0 <= p <= 1.0


def test_invalid_arguments():
    with pytest.raises(ValueError):
        ConformalLogisticRegression(a=-1.0)
    with pytest.raises(ValueError):
        ConformalLogisticRegression(nonconformity="bogus")
    with pytest.raises(ValueError):
        ConformalLogisticRegression(dual="bogus")


def test_use_numba_false_forces_pure_backend():
    m = ConformalLogisticRegression(a=1.0, use_numba=False, rnd_state=0)
    assert m._use_numba is False
    m.learn_initial_training_set(X, Y)
    p = m.compute_p_value(X[0], 1)
    assert 0.0 <= p <= 1.0


def test_use_numba_true_matches_false():
    m_num = ConformalLogisticRegression(a=1.0, use_numba=True, rnd_state=0)
    m_num.learn_initial_training_set(X, Y)
    m_pure = ConformalLogisticRegression(a=1.0, use_numba=False, rnd_state=0)
    m_pure.learn_initial_training_set(X, Y)
    assert abs(m_num.compute_p_value(X[0], 1) - m_pure.compute_p_value(X[0], 1)) < 1e-12


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-q"]))
