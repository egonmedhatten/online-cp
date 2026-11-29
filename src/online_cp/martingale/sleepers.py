"""Sleeper/Stayer and Sleeper/Drifter martingale implementations (ALRW2 §9.4, 9.5).

Both martingales maintain a grid of piecewise-constant "expert" betting
functions together with a *sleeping capital* reserve. The idea is to keep a
large family of threshold experts dormant until capital trickles (or is
batch-dumped) from the reserve into them, so the mixture adapts over time
instead of committing all capital to experts up front. The betting function of
an expert indexed by ``(a, b)`` is ``f(p) = b/a`` if ``p <= a`` else
``(1 - b)/(1 - a)`` — targeting a shift of the conformal p-values toward mass
``b`` below threshold ``a``. The martingale value is the total capital across
the sleeping reserve and all active experts (computed in log-space for
stability).

- :class:`SleeperStayer` (Algorithm 9.4) — every step, a fixed fraction ``R``
  of the sleeping capital is redistributed equally into *all* experts; the
  experts stay on the fixed grid (they "stay").
- :class:`SleeperDrifter` (Algorithm 9.5) — new experts wake up in batches every
  ``M`` steps, and each expert's threshold *drifts* over time, interpolating
  between its initial guess ``a`` and target ``b``; this adds sensitivity to
  gradual shifts.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import logsumexp

from .base import ConformalTestMartingale


class SleeperStayer(ConformalTestMartingale):
    """Sleeper/Stayer conformal test martingale (Algorithm 9.4 of ALRW2).

    Maintains a grid of piecewise-constant betting experts indexed by (a, b)
    together with a sleeping capital account. At each step, a fraction R of the
    sleeping capital is redistributed equally to all active experts.

    Each expert uses the betting function f_{(a,b)}(p) = b/a if p <= a, else
    (1-b)/(1-a). This targets change-points where the conformal p-values shift
    from Uniform to having mass b below threshold a.

    Parameters
    ----------
    R : float
        Wake-up rate: fraction of sleeping capital redistributed per step.
    G : int
        Grid resolution. The grid is {1/G, 2/G, ..., (G-1)/G}^2.

    References
    ----------
    Vovk, Gammerman & Shafer (2022). *Algorithmic Learning in a Random World*,
    2nd edition, Algorithm 9.4 (Sleeper). Cambridge University Press.

    Examples
    --------
    >>> ss = SleeperStayer(R=0.01, G=5)
    >>> for _ in range(50):
    ...     ss.update(0.05)
    >>> bool(ss.M > 1.0)
    True
    """

    def __init__(self, R=0.001, G=10, store_p_values=True):
        super().__init__(store_p_values)
        self.R = R
        self.G = G

        # Build the grid: (a, b) pairs with a, b in {1/G, ..., (G-1)/G}
        grid_vals = np.arange(1, G) / G
        self._grid = [(a, b) for a in grid_vals for b in grid_vals]
        self._n_experts = len(self._grid)

        # Precompute betting values for each expert in log-space
        self._left = np.array([b / a for a, b in self._grid])
        self._right = np.array([(1 - b) / (1 - a) for a, b in self._grid])
        self._log_left = np.log(self._left)
        self._log_right = np.log(self._right)
        self._thresholds = np.array([a for a, _ in self._grid])

        # Capital in log-space: all starts in sleeping account
        self._log_S_active = np.full(self._n_experts, -np.inf)  # no capital yet
        self._log_S_sleep = 0.0  # log(1) = 0
        self._log_1_minus_R = math.log(1.0 - R)
        self._log_R_div_n = math.log(R / self._n_experts)
        self._n = 0

    def _step(self, p: float) -> None:
        """Advance the Sleeper/Stayer martingale by one p-value.

        Each active threshold expert bets on ``p`` (left vs right of its
        threshold) while a sleeping reserve preserves capital; the martingale is
        the total capital across the sleeping and active experts.

        Parameters
        ----------
        p : float
            New p-value in $[0, 1]$.
        """
        self._n += 1

        # Step 1: Bet — add log(bet) to each active expert's log-capital
        log_bets = np.where(p <= self._thresholds, self._log_left, self._log_right)
        self._log_S_active += log_bets

        # Step 2: Output — total capital = exp(log_S_sleep) + sum(exp(log_S_active))
        # Compute in log-space via logsumexp
        log_active_sum = logsumexp(self._log_S_active)
        self.logM = np.logaddexp(self._log_S_sleep, log_active_sum)

        # Step 3: Redistribute — move fraction R of sleeping capital to active experts
        # log(transfer) = log(R / n_experts) + log_S_sleep
        log_transfer = self._log_R_div_n + self._log_S_sleep
        self._log_S_active = np.logaddexp(self._log_S_active, log_transfer)
        self._log_S_sleep += self._log_1_minus_R

    def _update_exposed_functions(self):
        """Set b_n/B_n as the capital-weighted bet over *all* capital.

        The realised multiplier is

            ``M_n / M_{n-1} = [S_sleep + sum_k S_k bet_k(p)] / [S_sleep + sum_k S_k]``

        i.e. the capital-weighted average of the expert bets *together with the
        sleeping reserve*, which preserves capital and therefore bets the
        constant ``1`` (density ``1``, CDF ``u``).  The weights are the current
        capitals normalised by the total ``M_{n-1}``: ``w_sleep = S_sleep /
        M_{n-1}`` and ``w_k = S_k / M_{n-1}``.  An earlier version normalised
        over the active experts only and dropped the sleeping term, so the
        exposed bet disagreed with the realised multiplier whenever the reserve
        still held capital (which is most of the time for small ``R``).  At
        ``n = 0`` all capital is asleep, so ``w_sleep = 1`` and the bet is
        ``1`` — matching the base default, hence no ``__init__`` exposure is
        needed.
        """
        log_active_sum = logsumexp(self._log_S_active)
        log_total = np.logaddexp(self._log_S_sleep, log_active_sum)
        w_sleep = float(np.exp(self._log_S_sleep - log_total))
        weights = np.exp(self._log_S_active - log_total)  # active capitals / M_{n-1}
        left_vals = self._left
        right_vals = self._right
        thresholds = self._thresholds
        grid = self._grid

        def _b_n(u, ws=w_sleep, w=weights, l=left_vals, r=right_vals, t=thresholds):
            bets = np.where(u <= t, l, r)
            return ws + float(np.dot(w, bets))

        def _B_n(u, ws=w_sleep, w=weights, l=left_vals, r=right_vals, t=thresholds, g=grid):
            # CDF of the weighted mixture: sleeping reserve contributes ws * u
            # (it bets the constant density 1), each expert contributes its own
            # piecewise-linear CDF.
            expert_cdfs = np.where(u <= t, l * u, np.array([b + r_i * (u - a) for (a, b), r_i in zip(g, r)]))
            return ws * u + float(np.dot(w, expert_cdfs))

        self.b_n = _b_n
        self.B_n = _B_n


class SleeperDrifter(ConformalTestMartingale):
    """Sleeper/Drifter conformal test martingale (Algorithm 9.5 of ALRW2).

    Extension of the Sleeper/Stayer that wakes experts in batches every M steps
    and uses a drifting threshold that interpolates between the initial guess a
    and the target b over time.

    The drifting threshold for expert (i, a, b) at step n is:
        a' = (i*M/n)*a + (1 - i*M/n)*b

    This makes the martingale more sensitive to gradual distribution shifts.

    Parameters
    ----------
    R : float
        Wake-up rate per batch: fraction of sleeping capital allocated when
        a new batch wakes up.
    G : int
        Grid resolution. The grid is {1/G, 2/G, ..., (G-1)/G}^2.
    M : int
        Batch interval: new experts wake up every M steps.

    References
    ----------
    Vovk, Gammerman & Shafer (2022). *Algorithmic Learning in a Random World*,
    2nd edition, Algorithm 9.5 (Drifter). Cambridge University Press.

    Examples
    --------
    >>> sd = SleeperDrifter(R=0.01, G=5, M=10)
    >>> for _ in range(50):
    ...     sd.update(0.05)
    >>> bool(sd.M > 1.0)
    True
    """

    def __init__(self, R=0.001, G=10, M=100, store_p_values=True):
        super().__init__(store_p_values)
        self.R = R
        self.G = G
        self._batch_interval = M

        # Grid of (a, b) pairs
        grid_vals = np.arange(1, G) / G
        self._grid = [(a, b) for a in grid_vals for b in grid_vals]
        self._n_grid = len(self._grid)

        # Active experts: dict of (batch_index, grid_index) -> log-capital
        self._experts = {}  # (i, j) -> log_capital
        self._log_S_sleep = 0.0  # log(1) = 0
        self._n = 0
        self._log_prune_threshold = math.log(1e-15)

    def _get_drifted_threshold(self, batch_idx, grid_idx):
        """Compute a' = (i*M/n)*a + (1 - i*M/n)*b for expert (i, a, b)."""
        a, b = self._grid[grid_idx]
        ratio = (batch_idx * self._batch_interval) / self._n
        ratio = min(ratio, 1.0)  # Clamp
        return ratio * a + (1 - ratio) * b

    def _step(self, p: float) -> None:
        """Advance the Sleeper/Drifter martingale by one p-value.

        Like :class:`SleeperStayer`, but each expert's threshold *drifts* over
        time, so the bet uses the current drifted threshold of every active
        expert before pooling their capital.

        Parameters
        ----------
        p : float
            New p-value in $[0, 1]$.
        """
        self._n += 1

        # Step 1: Bet — update all active experts in log-space
        keys_to_remove = []
        for key, log_capital in self._experts.items():
            batch_idx, grid_idx = key
            a_prime = self._get_drifted_threshold(batch_idx, grid_idx)
            _, b = self._grid[grid_idx]

            # Bet using f_{(a', b)}(p)
            if a_prime <= 0 or a_prime >= 1:
                log_bet_val = 0.0  # log(1) = no bet
            else:
                bet_val = b / a_prime if p <= a_prime else (1 - b) / (1 - a_prime)
                log_bet_val = math.log(bet_val)

            new_log_capital = log_capital + log_bet_val
            if new_log_capital < self._log_prune_threshold:
                keys_to_remove.append(key)
            else:
                self._experts[key] = new_log_capital

        for key in keys_to_remove:
            del self._experts[key]

        # Step 2: Output — total capital in log-space
        if self._experts:
            log_active_sum = logsumexp(list(self._experts.values()))
            self.logM = np.logaddexp(self._log_S_sleep, log_active_sum)
        else:
            self.logM = self._log_S_sleep

        # Step 3: Wake new batch (if n is divisible by M) — prepares for next step
        if self._n % self._batch_interval == 0:
            batch_idx = self._n // self._batch_interval
            # log(transfer_per_expert) = log(R * M) + log_S_sleep - log(n_grid)
            log_transfer = math.log(self.R * self._batch_interval) + self._log_S_sleep - math.log(self._n_grid)
            # S_sleep *= (1 - R*M), clamped to avoid negative
            rm = self.R * self._batch_interval
            if rm >= 1.0:
                self._log_S_sleep = -np.inf
            else:
                self._log_S_sleep += math.log(1.0 - rm)
            for j in range(self._n_grid):
                key = (batch_idx, j)
                if key in self._experts:
                    self._experts[key] = np.logaddexp(self._experts[key], log_transfer)
                else:
                    self._experts[key] = log_transfer

    def _update_exposed_functions(self):
        """Set b_n/B_n as the capital-weighted bet over *all* capital.

        The realised multiplier is

            ``M_n / M_{n-1} = [S_sleep + sum_k S_k bet_k(p)] / [S_sleep + sum_k S_k]``

        i.e. the capital-weighted average of the (drifted) expert bets *together
        with the sleeping reserve*, which preserves capital and therefore bets
        the constant ``1`` (density ``1``, CDF ``u``).  The weights are the
        current capitals normalised by the total ``M_{n-1}``: ``w_sleep =
        S_sleep / M_{n-1}`` and ``w_k = S_k / M_{n-1}``.  An earlier version
        normalised over the active experts only and dropped the sleeping term,
        so the exposed bet disagreed with the realised multiplier whenever the
        reserve still held capital.  If every expert has been pruned all capital
        is asleep and the bet is ``1`` — matching the base default.
        """
        if self._experts:
            log_active_sum = logsumexp(list(self._experts.values()))
        else:
            log_active_sum = -np.inf
        log_total = np.logaddexp(self._log_S_sleep, log_active_sum)
        w_sleep = float(np.exp(self._log_S_sleep - log_total))
        expert_items = [(key, math.exp(log_cap - log_total)) for key, log_cap in self._experts.items()]
        n_next = self._n + 1

        def _b_n(u, ws=w_sleep, _items=expert_items, _n=n_next, _grid=self._grid, _M=self._batch_interval):
            val = ws
            for (bi, gi), w in _items:
                a, b = _grid[gi]
                ratio = min((bi * _M) / _n, 1.0)
                a_prime = ratio * a + (1 - ratio) * b
                if 0 < a_prime < 1:
                    f = b / a_prime if u <= a_prime else (1 - b) / (1 - a_prime)
                else:
                    f = 1.0
                val += w * f
            return val

        def _B_n(u, ws=w_sleep, _items=expert_items, _n=n_next, _grid=self._grid, _M=self._batch_interval):
            if u <= 0.0:
                return 0.0
            if u >= 1.0:
                return 1.0
            # Sleeping reserve contributes ws * u (it bets the constant density 1)
            val = ws * u
            for (bi, gi), w in _items:
                a, b = _grid[gi]
                ratio = min((bi * _M) / _n, 1.0)
                a_prime = ratio * a + (1 - ratio) * b
                if 0 < a_prime < 1:
                    if u <= a_prime:
                        val += w * (b / a_prime) * u
                    else:
                        val += w * (b + (1 - b) / (1 - a_prime) * (u - a_prime))
                else:
                    val += w * u
            return val

        self.b_n = _b_n
        self.B_n = _B_n
