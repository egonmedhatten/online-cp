r"""Exact Newton--IRLS solvers for L2-regularized logistic / softmax regression.

This private module provides the solver kernels used by
:class:`online_cp.classifiers.ConformalLogisticRegression`.  Each kernel solves
the strictly-convex regularized maximum-likelihood problem to a tight gradient
tolerance so that the converged weights are independent of the initialization
(the MLE is unique, and damped Newton converges to it from any start).

Four kernels are provided, each in a *primal* and a *dual* (representer) form:

- :func:`_newton_binary_primal` / :func:`_newton_binary_dual` — scalar logistic
  loss, $K = 2$ classes.  The primal solves in $(w, b) \in \mathbb{R}^{d+1}$;
  the dual solves in $(\beta, b) \in \mathbb{R}^{t+1}$ with $w = X^\top \beta$
  and the penalty $a\,\beta^\top G \beta$ on the Gram matrix $G = X X^\top$.
- :func:`_newton_softmax_primal` / :func:`_newton_softmax_dual` — full-$K$
  softmax (multinomial) loss, $K \ge 2$ classes.  The primal solves in
  $(W, b) \in \mathbb{R}^{K \times d} \times \mathbb{R}^K$; the dual solves in
  $(\Gamma, b) \in \mathbb{R}^{t \times K} \times \mathbb{R}^K$ with
  $W = \Gamma^\top X$.

The dual form is beneficial when $t < d$ (fewer unknowns); the primal is
preferred when $t \ge d$.  The model class switches automatically and falls
back to the primal if the dual Cholesky factorization fails.

Numba
-----
Every kernel is written once in Numba-compatible NumPy (hand-rolled Cholesky,
no SciPy) and exposed in two forms:

- ``<name>_impl`` — the pure-Python/NumPy body (what ``coverage`` traces and
  what runs when Numba is absent or ``use_numba=False``);
- ``<name>_numba`` — the same body wrapped in ``@njit(cache=True)``.

Because both forms are the *identical* code, they are bit-identical: the
``use_numba`` flag only toggles compilation, never the arithmetic.  ``fastmath``
is deliberately **not** used, so the compiled path is bit-reproducible (required
by the permutation / save-load / batch-parity tests).

Mathematical notes
------------------
Binary primal (labels $z_i \in \{-1, +1\}$, $s_i = w^\top x_i + b$,
$\ell(u) = \log(1 + e^{-u})$):

.. math::
    \min_{w,b} \; \sum_i \ell(z_i s_i) + a\|w\|^2 ,

with $b$ unpenalized.  Defining $r_i = -z_i\,\sigma(-z_i s_i)$ and
$d_i = \sigma'(z_i s_i)$ (note $\sigma'$ is even, so $z_i^2$ drops out):

.. math::
    \nabla_w = X^\top r + 2 a w, \quad \nabla_b = \mathbf{1}^\top r,
    \quad H_{ww} = X^\top D X + 2 a I, \; H_{wb} = X^\top d, \; H_{bb} = \mathbf{1}^\top d .

Binary dual ($w = X^\top \beta$, $u_i = (G\beta)_i + b$, $G = X X^\top$):

.. math::
    \nabla_\beta = G(r + 2 a \beta), \quad \nabla_b = \mathbf{1}^\top r,
    \quad H_{\beta\beta} = G D G + 2 a G, \; H_{\beta b} = G d, \; H_{bb} = \mathbf{1}^\top d .

Multiclass (full-$K$ $W \in \mathbb{R}^{K \times d}$, free $b \in \mathbb{R}^K$,
penalty $a\|W\|_F^2$): the softmax Hessian is singular along the bias direction
$\mathbf{1}_K$ (the loss is invariant under $b \mapsto b + c\,\mathbf{1}$).  A
gauge penalty $\frac{a}{2K}(\mathbf{1}^\top b)^2$ is added to the objective,
which contributes $\frac{a}{K}\mathbf{1}\mathbf{1}^\top$ to the $b$-block of the
Hessian and makes the full system positive definite for $a > 0$.  This is exact
(not a heuristic): $\mathbf{1}^\top \nabla_b L \equiv 0$ identically, so the
gauge pins the mean of $b$ to zero without altering the MLE of the logits.
"""

from __future__ import annotations

import warnings

import numpy as np

# ---------------------------------------------------------------------------
# Numba shim (warn-once, NO fastmath — bit-reproducibility is load-bearing).
# ---------------------------------------------------------------------------
try:
    from numba import njit

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover - numba is optional

    _WARNED = False

    def njit(*args, **kwargs):
        """Identity fallback when Numba is unavailable.

        Warns once so the silent perf degradation (pure-Python Newton instead of
        the compiled one) is never mistaken for a typing bug.
        """
        global _WARNED
        if not _WARNED:
            _WARNED = True
            warnings.warn(
                "numba is not installed; the logistic-regression Newton solver "
                "is running in pure Python. Install the 'fast' extra "
                "(online-cp[fast]) to enable the Numba-accelerated path.",
                stacklevel=2,
            )
        if args and callable(args[0]):
            return args[0]
        return lambda function: function


# ---------------------------------------------------------------------------
# Numerically-stable scalar helpers (Numba-compatible).
# ---------------------------------------------------------------------------


@njit(cache=True)
def _sigmoid(x):
    """Stable logistic sigmoid $1 / (1 + e^{-x})$."""
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    e = np.exp(x[~pos])
    out[~pos] = e / (1.0 + e)
    return out


@njit(cache=True)
def _log1pexp(x):
    r"""Stable $\log(1 + e^{x}) = \max(x, 0) + \log(1 + e^{-|x|})$."""
    return np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x)))


@njit(cache=True)
def _row_max(Z):
    """Row-wise max of a 2-D array (Numba has no ``np.max(Z, axis=1)``)."""
    t = Z.shape[0]
    K = Z.shape[1]
    out = np.empty(t)
    for i in range(t):
        m = Z[i, 0]
        for k in range(1, K):
            if Z[i, k] > m:
                m = Z[i, k]
        out[i] = m
    return out


@njit(cache=True)
def _row_sum(Z):
    """Row-wise sum of a 2-D array (Numba has no ``np.sum(Z, axis=1)``)."""
    t = Z.shape[0]
    K = Z.shape[1]
    out = np.empty(t)
    for i in range(t):
        s = 0.0
        for k in range(K):
            s += Z[i, k]
        out[i] = s
    return out


@njit(cache=True)
def _col_sum(Z):
    """Column-wise sum of a 2-D array (Numba has no ``np.sum(Z, axis=0)``)."""
    t = Z.shape[0]
    K = Z.shape[1]
    out = np.empty(K)
    for k in range(K):
        s = 0.0
        for i in range(t):
            s += Z[i, k]
        out[k] = s
    return out


@njit(cache=True)
def _diag_select(Z, yidx):
    """Vector ``[Z[i, yidx[i]] for i]`` (Numba has no fancy indexing)."""
    t = Z.shape[0]
    out = np.empty(t)
    for i in range(t):
        out[i] = Z[i, yidx[i]]
    return out


@njit(cache=True)
def _softmax(Z):
    """Row-wise numerically-stable softmax of ``Z`` (shape ``(t, K)``).

    Uses manual row reductions (Numba has no ``np.max(Z, axis=1)``) and
    ``Zmax[:, None]`` rather than ``keepdims=True``.
    """
    Zmax = _row_max(Z)
    expZ = np.exp(Z - Zmax[:, None])
    return expZ / _row_sum(expZ)[:, None]


# ---------------------------------------------------------------------------
# Hand-rolled Cholesky (Numba-compatible; used by BOTH backends so that the
# pure-Python and compiled paths are bit-identical).
# ---------------------------------------------------------------------------


@njit(cache=True)
def _cholesky_lower(A, jitter):
    """Lower-triangular Cholesky factor of ``A + jitter*I``.

    Returns ``(L, ok)`` where ``ok`` is ``False`` if the matrix is not
    positive definite (a diagonal pivot was non-positive).
    """
    n = A.shape[0]
    L = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1):
            s = 0.0
            for k in range(j):
                s += L[i, k] * L[j, k]
            if i == j:
                val = A[i, i] + jitter - s
                if val <= 0.0:
                    return L, False
                L[i, i] = np.sqrt(val)
            else:
                L[i, j] = (A[i, j] - s) / L[j, j]
    return L, True


@njit(cache=True)
def _cholesky_solve(L, b):
    """Solve $L L^\top x = b$ given the lower-triangular factor ``L``."""
    n = L.shape[0]
    y = np.zeros(n)
    for i in range(n):
        s = 0.0
        for k in range(i):
            s += L[i, k] * y[k]
        y[i] = (b[i] - s) / L[i, i]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        s = 0.0
        for k in range(i + 1, n):
            s += L[k, i] * x[k]
        x[i] = (y[i] - s) / L[i, i]
    return x


# ---------------------------------------------------------------------------
# Objective helpers (Numba-compatible; used by the Armijo line search).
# ---------------------------------------------------------------------------


@njit(cache=True)
def _binary_objective(X, z, a, w, b):
    r"""$\sum_i \log(1 + e^{-z_i s_i}) + a\|w\|^2$ with $s_i = w^\top x_i + b$."""
    s = X @ w + b
    return np.sum(_log1pexp(-z * s)) + a * np.dot(w, w)


@njit(cache=True)
def _softmax_objective(X, yidx, K, a, W, b):
    r"""$\sum_i \bigl[\log\sum_k e^{z_{ik}} - z_{i,y_i}\bigr] + a\|W\|_F^2
    + \frac{a}{2K}(\mathbf{1}^\top b)^2$ with $z_i = W x_i + b$."""
    Z = X @ W.T + b  # (t, K) + (K,) broadcasts; Numba has no newaxis indexing
    Zmax = _row_max(Z)
    logsumexp = Zmax + np.log(_row_sum(np.exp(Z - Zmax[:, None])))
    loss = np.sum(logsumexp - _diag_select(Z, yidx))
    penalty = a * np.sum(W * W) + (a / (2.0 * K)) * (np.sum(b) ** 2)
    return loss + penalty


# ---------------------------------------------------------------------------
# Binary primal Newton.
# ---------------------------------------------------------------------------


def _newton_binary_primal_impl(X, z, a, w0, b0, tol, max_iter):
    r"""Damped Newton for $\min_{w,b} \sum_i \ell(z_i s_i) + a\|w\|^2$.

    Parameters
    ----------
    X : (t, d) array; z : (t,) array in {-1, +1}; a : float (> 0).
    w0 : (d,) warm-start; b0 : float warm-start.
    tol : gradient-infinity-norm tolerance; max_iter : iteration cap.

    Returns
    -------
    (w, b, converged)
    """
    t, d = X.shape
    w = w0.copy()
    b = float(b0)
    f_cur = _binary_objective(X, z, a, w, b)
    for _ in range(max_iter):
        s = X @ w + b
        zs = z * s
        sig = _sigmoid(zs)
        d_ = sig * (1.0 - sig)
        r = -z * _sigmoid(-zs)
        grad_w = X.T @ r + 2.0 * a * w
        grad_b = np.sum(r)
        if max(np.max(np.abs(grad_w)), abs(grad_b)) <= tol:
            return w, b, True
        XD = X * d_[:, None]
        H_ww = XD.T @ X + 2.0 * a * np.eye(d)
        H_wb = XD.T @ np.ones(t)
        H_bb = np.sum(d_)
        H = np.empty((d + 1, d + 1))
        H[:d, :d] = H_ww
        H[:d, d] = H_wb
        H[d, :d] = H_wb
        H[d, d] = H_bb
        g = np.empty(d + 1)
        g[:d] = grad_w
        g[d] = grad_b
        L, ok = _cholesky_lower(H, 0.0)
        if not ok:
            jitter = 1e-10 * np.trace(H) / (d + 1)
            L, ok = _cholesky_lower(H, jitter)
            if not ok:
                return w, b, False
        delta = _cholesky_solve(L, -g)
        dw = delta[:d]
        db = delta[d]
        alpha = 1.0
        c1 = 1e-4
        accepted = False
        for _ls in range(30):
            w_trial = w + alpha * dw
            b_trial = b + alpha * db
            f_trial = _binary_objective(X, z, a, w_trial, b_trial)
            # The slack (1e-12 * (1 + |f_cur|)) accepts the step when the
            # predicted decrease is below floating-point resolution, which
            # happens near the optimum and would otherwise stall the iteration.
            if np.isfinite(f_trial) and f_trial <= f_cur + c1 * alpha * np.dot(g, delta) + 1e-12 * (1.0 + abs(f_cur)):
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            return w, b, False
        w = w_trial
        b = b_trial
        f_cur = f_trial
    return w, b, False


_newton_binary_primal_numba = njit(cache=True)(_newton_binary_primal_impl)


# ---------------------------------------------------------------------------
# Binary dual Newton.
# ---------------------------------------------------------------------------


@njit(cache=True)
def _binary_dual_objective(G, z, a, beta, b):
    r"""$\sum_i \log(1 + e^{-z_i u_i}) + a\,\beta^\top G \beta$ with
    $u_i = (G\beta)_i + b$."""
    u = G @ beta + b
    return np.sum(_log1pexp(-z * u)) + a * np.dot(beta, G @ beta)


def _newton_binary_dual_impl(G, z, a, beta0, b0, tol, max_iter):
    r"""Damped Newton for the binary dual $\min_{\beta,b} \sum_i \ell(z_i u_i)
    + a\,\beta^\top G \beta$ with $u_i = (G\beta)_i + b$.

    Returns ``(beta, b, converged)``; the caller recovers $w = X^\top \beta$.
    """
    t = G.shape[0]
    beta = beta0.copy()
    b = float(b0)
    f_cur = _binary_dual_objective(G, z, a, beta, b)
    for _ in range(max_iter):
        u = G @ beta + b
        zu = z * u
        sig = _sigmoid(zu)
        d_ = sig * (1.0 - sig)
        r = -z * _sigmoid(-zu)
        grad_beta = G @ (r + 2.0 * a * beta)
        grad_b = np.sum(r)
        if max(np.max(np.abs(grad_beta)), abs(grad_b)) <= tol:
            return beta, b, True
        GDG = (G * d_[:, None]).T @ G
        H_bb_beta = GDG + 2.0 * a * G
        H_beta_b = G @ d_
        H_bb = np.sum(d_)
        H = np.empty((t + 1, t + 1))
        H[:t, :t] = H_bb_beta
        H[:t, t] = H_beta_b
        H[t, :t] = H_beta_b
        H[t, t] = H_bb
        g = np.empty(t + 1)
        g[:t] = grad_beta
        g[t] = grad_b
        L, ok = _cholesky_lower(H, 0.0)
        if not ok:
            jitter = 1e-10 * np.trace(H) / (t + 1)
            L, ok = _cholesky_lower(H, jitter)
            if not ok:
                return beta, b, False
        delta = _cholesky_solve(L, -g)
        dbeta = delta[:t]
        db = delta[t]
        alpha = 1.0
        c1 = 1e-4
        accepted = False
        for _ls in range(30):
            beta_trial = beta + alpha * dbeta
            b_trial = b + alpha * db
            f_trial = _binary_dual_objective(G, z, a, beta_trial, b_trial)
            if np.isfinite(f_trial) and f_trial <= f_cur + c1 * alpha * np.dot(g, delta) + 1e-12 * (1.0 + abs(f_cur)):
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            return beta, b, False
        beta = beta_trial
        b = b_trial
        f_cur = f_trial
    return beta, b, False


_newton_binary_dual_numba = njit(cache=True)(_newton_binary_dual_impl)


# ---------------------------------------------------------------------------
# Softmax (multiclass) primal Newton.
# ---------------------------------------------------------------------------


def _newton_softmax_primal_impl(X, yidx, K, a, W0, b0, tol, max_iter):
    r"""Damped Newton for the full-$K$ softmax MLE with penalty $a\|W\|_F^2$
    and the gauge $\frac{a}{2K}(\mathbf{1}^\top b)^2$.

    Returns ``(W, b, converged)`` with ``W`` of shape ``(K, d)``.
    """
    t, d = X.shape
    W = W0.copy()
    b = b0.copy()
    f_cur = _softmax_objective(X, yidx, K, a, W, b)
    for _ in range(max_iter):
        Z = X @ W.T + b  # (t, K) + (K,) broadcasts; Numba has no newaxis indexing
        p = _softmax(Z)
        q = p.copy()
        for i in range(t):
            q[i, yidx[i]] -= 1.0
        grad_W = q.T @ X + 2.0 * a * W
        grad_b = _col_sum(q) + (a / K) * np.sum(b) * np.ones(K)
        if max(np.max(np.abs(grad_W)), np.max(np.abs(grad_b))) <= tol:
            return W, b, True
        H_WW = 2.0 * a * np.eye(K * d)
        H_Wb = np.zeros((K * d, K))
        H_bb = (a / K) * np.ones((K, K))
        for i in range(t):
            Pi = np.diag(p[i]) - np.outer(p[i], p[i])
            xi = X[i]
            H_WW += np.kron(Pi, np.outer(xi, xi))
            for k in range(K):
                for kp in range(K):
                    H_Wb[k * d : (k + 1) * d, kp] += Pi[k, kp] * xi
            H_bb += Pi
        H = np.empty((K * (d + 1), K * (d + 1)))
        H[: K * d, : K * d] = H_WW
        H[: K * d, K * d :] = H_Wb
        H[K * d :, : K * d] = H_Wb.T
        H[K * d :, K * d :] = H_bb
        g = np.empty(K * (d + 1))
        g[: K * d] = grad_W.ravel()
        g[K * d :] = grad_b
        L, ok = _cholesky_lower(H, 0.0)
        if not ok:
            jitter = 1e-10 * np.trace(H) / (K * (d + 1))
            L, ok = _cholesky_lower(H, jitter)
            if not ok:
                return W, b, False
        delta = _cholesky_solve(L, -g)
        dW = delta[: K * d].reshape(K, d)
        db = delta[K * d :]
        alpha = 1.0
        c1 = 1e-4
        accepted = False
        for _ls in range(30):
            W_trial = W + alpha * dW
            b_trial = b + alpha * db
            f_trial = _softmax_objective(X, yidx, K, a, W_trial, b_trial)
            if np.isfinite(f_trial) and f_trial <= f_cur + c1 * alpha * np.dot(g, delta) + 1e-12 * (1.0 + abs(f_cur)):
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            return W, b, False
        W = W_trial
        b = b_trial
        f_cur = f_trial
    return W, b, False


_newton_softmax_primal_numba = njit(cache=True)(_newton_softmax_primal_impl)


# ---------------------------------------------------------------------------
# Softmax (multiclass) dual Newton.
# ---------------------------------------------------------------------------


@njit(cache=True)
def _softmax_dual_objective(G, yidx, K, a, Gamma, b):
    r"""$\sum_i \bigl[\log\sum_k e^{z_{ik}} - z_{i,y_i}\bigr] + a\,\mathrm{tr}
    (\Gamma^\top G \Gamma) + \frac{a}{2K}(\mathbf{1}^\top b)^2$ with
    $Z = G\Gamma + \mathbf{1} b^\top$."""
    Z = G @ Gamma + b  # (t, K) + (K,) broadcasts; Numba has no newaxis indexing
    Zmax = _row_max(Z)
    logsumexp = Zmax + np.log(_row_sum(np.exp(Z - Zmax[:, None])))
    loss = np.sum(logsumexp - _diag_select(Z, yidx))
    # a * tr(Gamma^T G Gamma): (Gamma.T @ G) is (K, t), times Gamma (t, K) is
    # (K, K); its trace is the scalar penalty. Numba-compatible (no einsum).
    penalty = a * np.trace((Gamma.T @ G) @ Gamma) + (a / (2.0 * K)) * (np.sum(b) ** 2)
    return loss + penalty


def _newton_softmax_dual_impl(G, yidx, K, a, Gamma0, b0, tol, max_iter):
    r"""Damped Newton for the full-$K$ softmax dual with $W = \Gamma^\top X$,
    logits $Z = G\Gamma + \mathbf{1} b^\top$, penalty $a\,\mathrm{tr}(\Gamma^\top
    G \Gamma)$ and the gauge $\frac{a}{2K}(\mathbf{1}^\top b)^2$.

    Returns ``(Gamma, b, converged)`` with ``Gamma`` of shape ``(t, K)``; the
    caller recovers $W = \Gamma^\top X$.
    """
    t = G.shape[0]
    Gamma = Gamma0.copy()
    b = b0.copy()
    f_cur = _softmax_dual_objective(G, yidx, K, a, Gamma, b)
    for _ in range(max_iter):
        Z = G @ Gamma + b  # (t, K) + (K,) broadcasts; Numba has no newaxis indexing
        p = _softmax(Z)
        q = p.copy()
        for i in range(t):
            q[i, yidx[i]] -= 1.0
        grad_Gamma = G @ q + 2.0 * a * (G @ Gamma)
        grad_b = _col_sum(q) + (a / K) * np.sum(b) * np.ones(K)
        if max(np.max(np.abs(grad_Gamma)), np.max(np.abs(grad_b))) <= tol:
            return Gamma, b, True
        # Hessian blocks.
        H_GG = 2.0 * a * np.kron(np.eye(K), G)
        H_Gb = np.zeros((t * K, K))
        H_bb = (a / K) * np.ones((K, K))
        for i in range(t):
            Pi = np.diag(p[i]) - np.outer(p[i], p[i])
            gi = G[:, i]
            H_GG += np.kron(Pi, np.outer(gi, gi))
            for k in range(K):
                for kp in range(K):
                    H_Gb[k * t : (k + 1) * t, kp] += Pi[k, kp] * gi
            H_bb += Pi
        H = np.empty((K * (t + 1), K * (t + 1)))
        H[: t * K, : t * K] = H_GG
        H[: t * K, t * K :] = H_Gb
        H[t * K :, : t * K] = H_Gb.T
        H[t * K :, t * K :] = H_bb
        # The Hessian is built in *class-major* order (position k*t + i), so the
        # gradient and step must be ravelled / reshaped the same way: Gamma.T is
        # (K, t) and its ravel is class-major.
        g = np.empty(K * (t + 1))
        g[: t * K] = grad_Gamma.T.ravel()
        g[t * K :] = grad_b
        L, ok = _cholesky_lower(H, 0.0)
        if not ok:
            jitter = 1e-10 * np.trace(H) / (K * (t + 1))
            L, ok = _cholesky_lower(H, jitter)
            if not ok:
                return Gamma, b, False
        delta = _cholesky_solve(L, -g)
        dGamma = delta[: t * K].reshape(K, t).T
        db = delta[t * K :]
        alpha = 1.0
        c1 = 1e-4
        accepted = False
        for _ls in range(30):
            Gamma_trial = Gamma + alpha * dGamma
            b_trial = b + alpha * db
            f_trial = _softmax_dual_objective(G, yidx, K, a, Gamma_trial, b_trial)
            if np.isfinite(f_trial) and f_trial <= f_cur + c1 * alpha * np.dot(g, delta) + 1e-12 * (1.0 + abs(f_cur)):
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            return Gamma, b, False
        Gamma = Gamma_trial
        b = b_trial
        f_cur = f_trial
    return Gamma, b, False


_newton_softmax_dual_numba = njit(cache=True)(_newton_softmax_dual_impl)


# ---------------------------------------------------------------------------
# Rank-based p-value (O(t), two comparisons — no argsort, so tie ambiguity is
# structurally impossible and permutation invariance is structural).
# ---------------------------------------------------------------------------


def _rank_pvalues_impl(scores, tau):
    r"""Smoothed conformal p-value.

    ``scores`` is the nonconformity vector with the *test* score last.  Returns
    $(\#\{s_i > s_t\} + \tau\,\#\{s_i = s_t\}) / (t + 1)$, matching the base
    class ``_compute_p_value`` (strict equality for the tie count).  With
    ``tau = 1`` this is the unsmoothed p-value.  Using ``==`` (not ``>=``) is
    essential: ``>=`` would double-count every strictly-greater score and push
    the p-value above 1.
    """
    s_t = scores[-1]
    gt = np.sum(scores > s_t)
    eq = np.sum(scores == s_t)
    return (gt + tau * eq) / scores.shape[0]


_rank_pvalues_numba = njit(cache=True)(_rank_pvalues_impl)
