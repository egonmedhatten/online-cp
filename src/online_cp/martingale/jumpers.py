"""Jumper and mixture martingale implementations.

These are the "classic" conformal test martingales from ALRW2 (Vovk, Gammerman
& Shafer, 2022) that aggregate a family of constant betting functions indexed
by a parameter ``epsilon`` via a wealth-weighted mixture:

- :class:`PluginMartingale` — wraps any ``BettingStrategy``; the strategy's
  predictive density is the betting function at each step (predict-then-learn).
- :class:`SimpleJumper` — Algorithm 8.1. A single Markov chain jumps between
  experts with betting functions ``f_eps(p) = 1 + eps * (p - 0.5)``.
- :class:`CompositeJumper` — averages a :class:`SimpleJumper` over several
  jump rates (an equal-weight mixture), adapting the timescale.
- :class:`SimpleMixtureMartingale` — the canonical parameter-free exchangeability
  test (Vovk 2013, eq. 7.5): uniformly mix the power betting functions over
  ``eps in [0, 1]``; has a closed-form capital and a closed-form CDF.
"""

from __future__ import annotations

import warnings
from copy import deepcopy
from typing import Any

import numpy as np
from scipy.special import gammainc, gammaln, logsumexp

from ..betting import (
    BettingStrategy,
    GaussianKDE,
)
from .base import ConformalTestMartingale


class PluginMartingale(ConformalTestMartingale):
    """Plugin martingale using a betting strategy for density estimation.

    The martingale wraps a ``BettingStrategy`` whose ``bet(p)`` method provides
    the predictive density (betting function) at each step. The strategy is
    updated *after* the bet — predict-then-learn order — preserving the
    martingale property.

    Protocol per step:
    1. **Predict**: evaluate ``strategy.bet(p)`` (uses past data only)
    2. **Accumulate**: ``logM += log(bet)``
    3. **Learn**: call ``strategy.update(p)``
    4. **Expose**: set ``b_n`` and ``B_n`` for the *next* step

    For cautious behaviour during early steps (small sample), use
    :class:`ExpertAggregationStrategy` to mix the primary strategy with a
    uniform baseline, or wrap in a :class:`SleeperStayer`.

    Parameters
    ----------
    betting_strategy : BettingStrategy or type
        An instantiated strategy, or a class to be instantiated with kwargs.
    **kwargs
        Passed to the strategy constructor if a class is given.

    Examples
    --------
    >>> from online_cp.betting import FixedStrategy
    >>> strat = FixedStrategy(pdf=lambda x: 1.5 if x < 0.5 else 0.5, check_integration=False)
    >>> m = PluginMartingale(betting_strategy=strat)
    >>> m.update(0.1)
    >>> bool(np.isclose(m.M, 1.5))
    True
    >>> m.update(0.9)
    >>> bool(np.isclose(m.M, 0.75))
    True
    """

    def __init__(
        self,
        betting_strategy: type[BettingStrategy] | BettingStrategy = GaussianKDE,
        store_p_values: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(store_p_values)

        if isinstance(betting_strategy, BettingStrategy):
            self.strategy = betting_strategy
        else:
            betting_kwargs = kwargs if kwargs else {}
            self.strategy = betting_strategy(**betting_kwargs)

        # Expose initial b_n / B_n
        self._update_exposed_functions()

    def _update_exposed_functions(self):
        """Set b_n and B_n for the *next* step (using current strategy state)."""
        strategy_snapshot = deepcopy(self.strategy)

        def b_n(x, _s=strategy_snapshot):
            return _s.bet(x)

        def B_n(x, _s=strategy_snapshot):
            return _s.integrate(x)

        self.b_n = b_n
        self.B_n = B_n

    def _step(self, p: float) -> None:
        """Bet on one p-value with the current strategy, then learn from it.

        Evaluates the betting density at ``p``, multiplies it into the
        martingale (guarding against invalid densities), and updates the
        underlying betting strategy.

        Parameters
        ----------
        p : float
            New p-value in $[0, 1]$.
        """
        # 1. Predict: evaluate current betting function
        b = self.strategy.bet(p)

        # 2. Safeguard: ensure b is a valid positive density
        # Betting functions should be > 0 (probability densities/likelihoods)
        if not np.isfinite(b) or b <= 0:
            warnings.warn(
                f"Betting function returned invalid value b={b} for p={p}. Using fallback b=1.0 (uniform betting)",
                RuntimeWarning,
                stacklevel=2,
            )
            b = 1.0

        # 3. Accumulate wealth
        self.logM += np.log(b)

        # 4. Learn
        self.strategy.update(p)


class SimpleJumper(ConformalTestMartingale):
    """Simple Jumper betting martingale (Algorithm 8.1 of ALRW2).

    Uses a set of experts indexed by epsilon with betting functions
    f_epsilon(p) = 1 + epsilon*(p - 0.5). A Markov chain with jump rate J
    tracks the best expert, enabling adaptation to changing alternatives.

    Parameters
    ----------
    J : float
        Jump rate (probability of switching expert per step).
    E : list of float or None
        Expert grid. Default is [-1, -0.5, 0, 0.5, 1] (Algorithm 8.1).

    References
    ----------
    Vovk, Gammerman & Shafer (2022). *Algorithmic Learning in a Random World*,
    2nd edition, Algorithm 8.1. Cambridge University Press.

    Examples
    --------
    >>> sj = SimpleJumper(J=0.1)
    >>> for _ in range(5):
    ...     sj.update(0.0001)
    >>> bool(sj.M > 1.0)
    True
    """

    def __init__(self, J=0.01, E=None, store_p_values=True, **kwargs):
        super().__init__(store_p_values)
        self.J = J
        if E is None:
            self.E = [-1, -0.5, 0, 0.5, 1]
        else:
            self.E = list(E)
        self._n_experts = len(self.E)
        self.log_C_epsilon = {eps: -np.log(self._n_experts) for eps in self.E}
        self.log_C = 0.0

        self.b_epsilon = lambda u, epsilon: 1 + epsilon * (u - 1 / 2)

        # Expose the initial b_n / B_n / B_n_inv.  Without this the n = 0 bet
        # falls back to the base default b_n == 1, which is only correct for a
        # grid symmetric about 0 (see _update_exposed_functions).
        self._update_exposed_functions()

    def _step(self, p: float) -> None:
        r"""Advance the Simple Jumper mixture by one p-value.

        Mixes a sleeping family of constant betting functions indexed by
        $\epsilon$ with jump probability ``J``, updating the per-$\epsilon$ and
        pooled log-wealth in log-space.

        Parameters
        ----------
        p : float
            New p-value in $[0, 1]$.
        """
        if self.J == 1:
            log_1_minus_J = -np.inf
        else:
            log_1_minus_J = np.log(1 - self.J)

        log_J_div_E = np.log(self.J / self._n_experts)

        new_log_C_epsilon = {}

        for epsilon in self.E:
            term1 = log_1_minus_J + self.log_C_epsilon[epsilon]
            term2 = log_J_div_E + self.log_C
            log_C_mixed = np.logaddexp(term1, term2)
            bet_val = self.b_epsilon(p, epsilon)
            # Safeguard: betting function must be > 0
            if bet_val <= 0 or not np.isfinite(bet_val):
                warnings.warn(
                    f"Betting function returned invalid value for epsilon={epsilon}, "
                    f"p={p}: b={bet_val}. Using fallback b=1.0",
                    RuntimeWarning,
                    stacklevel=2,
                )
                bet_val = 1.0
            new_log_C_epsilon[epsilon] = log_C_mixed + np.log(bet_val)

        self.log_C_epsilon = new_log_C_epsilon
        self.log_C = logsumexp(list(self.log_C_epsilon.values()))

        self.logM = self.log_C

    def _update_exposed_functions(self):
        r"""Set the effective betting/protection functions for the next step.

        The next-step betting function is the wealth-weighted mixture of the
        per-expert constant betting functions ``1 + eps * (u - 0.5)``. Because
        this family is affine in ``eps``, the mixture collapses to a *single*
        effective betting function

            ``b_n(u) = 1 + eps_bar * (u - 0.5),``

        with an effective parameter ``eps_bar`` built from the current wealth
        weights ``w_eps = C_eps / C``. The code takes

            ``eps_bar = (1 - J) * sum_eps eps * w_eps + J * mean(E),``

        i.e. the wealth-weighted mean of the *non-re-randomised* fraction
        ``(1 - J)`` of the capital, plus the re-randomised fraction ``J`` spread
        uniformly over the grid, which contributes the grid mean ``mean(E)``.
        The ``J * mean(E)`` term vanishes for the default symmetric grid
        ``[-1, -0.5, 0, 0.5, 1]`` but is required for correctness on a general
        (asymmetric) grid: it is exactly the slope the ``_step`` re-randomisation
        injects, so omitting it makes the exposed ``b_n`` disagree with the
        realised multiplier.

        The protection function is the corresponding CDF in closed form,

            ``B_n(u) = (eps_bar / 2) * u**2 + (1 - eps_bar / 2) * u,``

        with a closed-form inverse (a quadratic solve) set as ``B_n_inv`` when
        ``|eps_bar|`` is non-negligible, falling back to the identity
        ``B_n_inv(u) = u`` when ``eps_bar`` is near zero.
        """
        # b_n(u) = sum_eps w_eps * (1 + eps*(u - 0.5))
        #        = 1 + eps_bar * (u - 0.5)
        # where eps_bar is the wealth-weighted mean of the non-re-randomised
        # (1 - J) fraction plus the grid mean of the re-randomised J fraction
        # (the term _step injects via log_J_div_E + log_C).
        weights = {eps: np.exp(self.log_C_epsilon[eps] - self.log_C) for eps in self.E}
        epsilon_bar = (1 - self.J) * sum(eps * weights[eps] for eps in self.E) + self.J * (
            sum(self.E) / self._n_experts
        )

        self.b_n = lambda u: 1 + epsilon_bar * (u - 1 / 2)
        self.B_n = lambda u: (epsilon_bar / 2) * u**2 + (1 - epsilon_bar / 2) * u
        self.B_n_inv = lambda u: (
            (epsilon_bar - 2) / (2 * epsilon_bar)
            + np.sqrt(epsilon_bar * (8 * u + epsilon_bar - 4) + 4) / (2 * epsilon_bar)
            if abs(epsilon_bar) > 1e-9
            else u
        )


class CompositeJumper(ConformalTestMartingale):
    """Composite Jumper that averages over multiple jump rates.

    Creates one :class:`SimpleJumper` per jump rate and reports their
    equal-weight arithmetic mean as the martingale value. Averaging over
    several ``J`` values adapts the detection timescale: a small ``J`` tracks
    slow drift while a large ``J`` reacts quickly to abrupt changes, and the
    mixture covers both.

    The composite log-martingale is the log-mean of the component
    log-martingales, ``logM = logmean([logM_j for j in J])``; because each
    component is a non-negative martingale with ``M_0 = 1``, their equal-weight
    mixture is also a non-negative martingale started at ``1``. The exposed
    betting / protection functions are the wealth-weighted combination of the
    components (weights proportional to each component's current capital).

    Parameters
    ----------
    J : list of float or None
        Jump rates. Default is ``[1e-4, 1e-3, 1e-2, 1e-1, 1.0]``.
    store_p_values : bool
        Whether to record the p-values.

    Examples
    --------
    >>> cj = CompositeJumper()
    >>> for _ in range(5):
    ...     cj.update(0.001)
    >>> bool(cj.M > 1)
    True
    """

    def __init__(self, J=None, store_p_values=True):
        super().__init__(store_p_values)
        if J is None:
            self.J = [10 ** (-4), 10 ** (-3), 10 ** (-2), 10 ** (-1), 1]
        else:
            self.J = J

        self.Jumpers = {j: SimpleJumper(J=j, store_p_values=False) for j in self.J}

    def _step(self, p: float) -> None:
        """Advance every sub-jumper and recompute the pooled martingale.

        Updates each component jumper on ``p`` and sets the composite
        log-martingale to the (equal-weight) log-mean of the components.

        Parameters
        ----------
        p : float
            New p-value in $[0, 1]$.
        """
        for m in self.Jumpers.values():
            m.update(p)

        log_M_values = [m.logM for m in self.Jumpers.values()]
        self.logM = logsumexp(log_M_values) - np.log(len(self.Jumpers))

    def _update_exposed_functions(self):
        """Compute wealth-weighted betting function from sub-jumpers."""
        log_M_values = [m.logM for m in self.Jumpers.values()]
        log_sum_M = self.logM + np.log(len(self.Jumpers))
        weights = np.exp(np.array(log_M_values) - log_sum_M)

        current_b_ns = [m.b_n for m in self.Jumpers.values()]
        current_B_ns = [m.B_n for m in self.Jumpers.values()]

        self.b_n = lambda u: np.dot(weights, [f(u) for f in current_b_ns])
        self.B_n = lambda u: np.dot(weights, [F(u) for F in current_B_ns])


class SimpleMixtureMartingale(ConformalTestMartingale):
    """Simple Mixture Martingale (Vovk 2013, eq. 7.5; Fedorova et al. 2012).

    The canonical "parameter-free" exchangeability test martingale.  It
    uniformly mixes the *power* betting functions over ``epsilon in [0, 1]``.

    For a fixed ``epsilon`` the power betting function is ``f(p) =
    epsilon * p**(epsilon - 1)``, a probability density on ``[0, 1]``
    (``int_0^1 f dp = 1``) that rewards small p-values; the corresponding
    power capital is ``M_n(eps) = prod_i f(p_i) = eps**n * prod_i p_i**(eps - 1)``.
    The simple mixture averages these over ``epsilon``::

        M_n = int_0^1 eps**n * prod_i p_i**(eps - 1) d eps

    Letting ``b = -sum_i log(p_i) >= 0`` this reduces to

        M_n = exp(b) * int_0^1 eps**n * exp(-b * eps) d eps
            = exp(b) * gamma(n + 1, b) / b**(n + 1),

    where ``gamma(n + 1, b)`` is the (lower) incomplete gamma function — the
    closed form evaluated by ``_compute_logM``.

    The simple mixture is a **true martingale** with initial value ``M_0 = 1``:
    each component power capital ``M_n(eps)`` is itself a martingale (its
    betting function ``eps * p**(eps - 1)`` integrates to 1 over ``[0, 1]``),
    and a (fixed-weight) mixture of martingales is a martingale.  Consequently
    the betting function

        ``b_n(p) = M_{n+1} / M_n``

    satisfies ``int_0^1 b_n(p) dp = 1`` exactly (by Fubini's theorem), and the
    capital satisfies ``E[M_n | F_{n-1}] == M_{n-1}`` under the null.  It grows
    only when there are many small p-values in the sequence; if the p-values
    concentrate elsewhere it does not grow.

    After each step, ``b_n`` and ``B_n`` are set:
    - ``b_n(p) = M_n(sum_log_p + log p) / M_n(sum_log_p)`` is the capital
      ratio used as the betting function.
    - ``B_n(p) = int_0^p b_n(t) dt = p * M_n(sum_log_p + log p) /
      M_n(sum_log_p)`` is its CDF, available in closed form (no quadrature
      required).

    Examples
    --------
    >>> sm = SimpleMixtureMartingale()
    >>> sm.update(0.01)
    >>> sm.update(0.01)
    >>> bool(sm.M > 0)
    True
    >>> sm.update(0.5)
    >>> bool(sm.M > 0)
    True
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._n = 0
        self.sum_log_p = 0.0
        self._update_exposed_functions()

    def _compute_logM(self, n, sum_log_p):
        """Compute the log-martingale value from the sufficient statistics.

        Evaluates ``log`` of

            ``M_n = exp(b) * gamma(n + 1, b) / b**(n + 1)``,

        where ``b = -sum_log_p >= 0`` and ``gamma`` is the (lower) incomplete
        gamma function, obtained from ``scipy``'s regularized lower incomplete
        gamma via ``gammaln(n + 1) + log(gammainc(n + 1, b))``.

        Parameters
        ----------
        n : int
            Number of p-values observed so far.
        sum_log_p : float
            Running sum of ``log(p_i)`` over the observed p-values (``<= 0``).

        Returns
        -------
        float
            ``log(M_n)``.  Returns ``0.0`` when ``n == 0`` and
            ``sum_log_p == 0`` (``M_0 = 1``).  The general formula also covers
            ``n == 0`` with a *shifted* ``sum_log_p`` (as used by the exposed
            CDF ``B_n``), where ``M_0 = (exp(b) - 1) / b``.
        """
        L = sum_log_p
        if np.isclose(L, 0):
            return -np.log(n + 1)
        arg = -L
        log_gamma_n_plus_1 = gammaln(n + 1)
        val_gammainc = gammainc(n + 1, arg)
        if val_gammainc <= 0:
            log_incomplete_gamma = -700  # underflow floor (~1e-304)
        else:
            log_incomplete_gamma = log_gamma_n_plus_1 + np.log(val_gammainc)
        return -L + log_incomplete_gamma - (n + 1) * np.log(arg)

    def _update_exposed_functions(self):
        """Set the betting function ``b_n`` and its CDF ``B_n`` for the next step.

        ``b_n(p) = M_n(sum_log_p + log p) / M_n(sum_log_p)`` is the capital
        ratio used as the betting function (it integrates to 1 over
        ``[0, 1]``, exactly, by Fubini's theorem).

        ``B_n(p) = int_0^p b_n(t) dt`` is its CDF.  It has a closed form that
        avoids the ``t**(eps-1)`` singularity at ``t = 0`` that makes naive
        quadrature of ``b_n`` inaccurate near the lower limit::

            B_n(p) = p * M_n(sum_log_p + log p) / M_n(sum_log_p)

        which is derived by Fubini's theorem from the wealth-weighted form
        ``B_n(p) = int_0^1 eps * p**eps * w(eps) d eps`` with
        ``w(eps) = M_n(eps) / M_n``.
        """
        n = self._n
        slp = self.sum_log_p
        current_logM = self.logM

        def b_n(p, _n=n, _slp=slp, _logM=current_logM):
            # Clip at 1e-300 to match B_n: the density's heavy 1/(p log^2 p)
            # tail means int_0^eps b_n = B_n(eps) is NOT negligible, so a
            # coarser clip here than in B_n silently discards mass and makes
            # int_0^1 b_n < 1.  1e-300 keeps log(p) finite without overflowing
            # _compute_logM (the smallest double 5e-324 overflows it to inf).
            p_c = np.clip(p, 1e-300, 1.0)
            next_logM = self._compute_logM(_n + 1, _slp + np.log(p_c))
            return np.exp(next_logM - _logM)

        def B_n(p, _n=n, _slp=slp, _logM=current_logM):
            # B_n(p) = int_0^p b_n(t) dt = p * M_n(slp + log p) / M_n(slp)
            if p <= 0.0:
                return 0.0
            if p >= 1.0 - 1e-12:
                return 1.0
            p_c = np.clip(p, 1e-300, 1.0)
            next_logM = self._compute_logM(_n, _slp + np.log(p_c))
            # B_n(p) = p * exp(M_n(slp+log p) - M_n(slp))
            return float(p_c * np.exp(next_logM - _logM))

        self.b_n = b_n
        self.B_n = B_n

    def _step(self, p: float) -> None:
        """Advance the simple mixture martingale by one p-value.

        Accumulates $\\sum \\log p$ and recomputes the closed-form mixture
        log-martingale from the running count and log-sum.

        Parameters
        ----------
        p : float
            New p-value in $[0, 1]$.
        """
        self._n += 1
        p_clipped = np.clip(p, 1e-12, 1.0)
        self.sum_log_p += np.log(p_clipped)

        self.logM = self._compute_logM(self._n, self.sum_log_p)
