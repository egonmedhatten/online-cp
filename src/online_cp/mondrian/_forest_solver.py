r"""Numba-accelerated exact sweepline solver for Mondrian forest conformal prediction.

Terminology note. Each *Mondrian tree* in the forest is only an unsupervised
partitioner; it supplies the **nonconformity measure** (residual from the leaf
mean) and carries no statistical guarantee. The **conformal p-value** is what
provides validity: the per-tree NCMs are averaged and the test point is ranked
against **all** of the n training points (a single full-bag comparison bag,
denominator n + 1). The trees build the NCM, they are not comparison
categories, so the predictor is **marginally valid** (unconditional) — not a
"Mondrian conformal predictor" in the ALRW2 §4.6.2 sense (which would restrict
the p-value to a taxonomy category and be leaf-conditional). This solver
computes that full-bag p-value and the set {y : p(y) > epsilon}; it does not
alter the partitions.

This solver achieves true O(Mn log(Mn)) complexity and strict mathematical correctness.
It guarantees no state-drift by:
1. Finding every exact zero-crossing of D_i(y), including roots on the infinite tails.
2. Tracking exactly which training points cross zero at each root.
3. Safely evaluating the state of ONLY the active points in the open intervals
   between roots, guaranteeing O(1) updates.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

try:
    from numba import njit
except ImportError:  # pragma: no cover - numba is a hard dep in practice
    import warnings as _warnings

    def njit(*args, **kwargs):
        """Identity fallback when Numba is unavailable.

        Warns once so the silent perf degradation (pure-Python sweepline
        instead of the compiled one) is never mistaken for a typing bug or
        an experimental-design issue.
        """
        global _WARNED
        if not _WARNED:
            _WARNED = True
            _warnings.warn(
                "numba is not installed; the exact Mondrian-forest sweepline "
                "solver is running in pure Python. Install the 'fast' extra "
                "(online-cp[fast]) to enable the Numba-accelerated path.",
                stacklevel=2,
            )
        if args and callable(args[0]):
            return args[0]
        return lambda function: function


_WARNED = False


__all__ = ["forest_sweepline_solver"]


@njit(fastmath=True)
def _eval_test_score_numba(m_arr, S_arr, y, M):
    """Evaluate the forest's test nonconformity score at ``y``."""
    score = 0.0
    for tree_idx in range(M):
        m = m_arr[tree_idx]
        if m > 0.0:
            score += abs(m * y - S_arr[tree_idx]) / (m + 1.0)
    return score / M


@njit(fastmath=True)
def _eval_train_score_numba(
    m_arr, S_arr, in_leaf_mask, base_ncm_matrix, y_train, y, i, M
):
    """Evaluate training point ``i``'s forest nonconformity score at ``y``."""
    score = 0.0
    for tree_idx in range(M):
        m = m_arr[tree_idx]
        if in_leaf_mask[tree_idx, i]:
            score += abs((m + 1.0) * y_train[i] - S_arr[tree_idx] - y) / (m + 1.0)
        else:
            score += base_ncm_matrix[tree_idx, i]
    return score / M


@njit(fastmath=True)
def _coalesce_pairs(vals, jumps, n_items):
    """Sort ``(vals[:n_items], jumps[:n_items])`` by value and merge ties within 1e-11."""
    if n_items == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), 0
    order = np.argsort(vals[:n_items])
    u_v = np.empty(n_items, dtype=np.float64)
    u_j = np.empty(n_items, dtype=np.float64)
    idx0 = order[0]
    u_v[0] = vals[idx0]
    u_j[0] = jumps[idx0]
    count = 1
    for k in range(1, n_items):
        idx = order[k]
        v = vals[idx]
        j = jumps[idx]
        if v - u_v[count - 1] <= 1e-11:
            u_j[count - 1] += j
        else:
            u_v[count] = v
            u_j[count] = j
            count += 1
    return u_v, u_j, count


@njit(fastmath=True)
def _emit_event(events_y, events_i, events_state_after, num_events, y_val, pt_idx, state_after):
    """Append event, coalescing consecutive events for the same point within 1e-11."""
    if num_events > 0 and events_i[num_events - 1] == pt_idx and abs(y_val - events_y[num_events - 1]) <= 1e-11:
        events_state_after[num_events - 1] = state_after
        return num_events
    events_y[num_events] = y_val
    events_i[num_events] = pt_idx
    events_state_after[num_events] = state_after
    return num_events + 1


@njit(fastmath=True)
def _find_all_events_compiled(m_arr, S_arr, in_leaf_mask, base_ncm_matrix, y_train, M, n):
    """Find all critical zero-crossing and zero-touching events with O(1)-per-kink walks.

    Precomputes the convex piecewise-linear profile of alpha_n(y) in O(M log M),
    handles strictly outside points (c_i = 0) in O(log M) via binary search, and
    merges pre-sorted test vertices with each inside point's c_i vertices while
    maintaining running slope and value in O(1) per kink.
    """
    max_events = 4 * M * n + 2 * n
    events_y = np.empty(max_events, dtype=np.float64)
    events_i = np.empty(max_events, dtype=np.int64)
    events_state_after = np.empty(max_events, dtype=np.int8)
    init_state = np.zeros(n, dtype=np.int8)
    num_events = 0

    # Collect active test-leaf vertices and slopes once in O(M log M)
    raw_tv = np.empty(M, dtype=np.float64)
    raw_tj = np.empty(M, dtype=np.float64)
    n_active = 0
    A_n_left = 0.0
    for m in range(M):
        mm = m_arr[m]
        if mm > 0.0:
            raw_tv[n_active] = S_arr[m] / mm
            raw_tj[n_active] = -(2.0 * mm) / (M * (mm + 1.0))  # negative in D_i = alpha_i - alpha_n
            A_n_left -= mm / (M * (mm + 1.0))
            n_active += 1

    # All-empty test leaves: alpha_n(y) == 0 everywhere, D_i(y) is constant.
    if n_active == 0:
        for i in range(n):
            val = 0.0
            for m in range(M):
                val += base_ncm_matrix[m, i]
            val /= M
            if val > 1e-11:
                init_state[i] = 1
            elif val < -1e-11:
                init_state[i] = -1
            else:
                init_state[i] = 0
        return events_y[:0], events_i[:0], events_state_after[:0], init_state

    tv, tj, U = _coalesce_pairs(raw_tv, raw_tj, n_active)

    # Precompute alpha_n(y) profile at vertices u_0 < ... < u_{U-1}
    an_vals = np.empty(U, dtype=np.float64)
    an_slopes = np.empty(U + 1, dtype=np.float64)  # an_slopes[0] = A_n_left; an_slopes[k+1] on (u_k, u_{k+1})
    an_slopes[0] = A_n_left
    an_vals[0] = _eval_test_score_numba(m_arr, S_arr, tv[0], M)
    for k in range(U):
        an_slopes[k + 1] = an_slopes[k] - tj[k]
        if k + 1 < U:
            an_vals[k + 1] = an_vals[k] + an_slopes[k + 1] * (tv[k + 1] - tv[k])

    # Locate minimum of convex alpha_n: strictly decreasing on (-inf, u_{j_lo}],
    # possibly flat on [u_{j_lo}, u_{j_hi}], strictly increasing on [u_{j_hi}, +inf)
    j_lo = 0
    while j_lo < U - 1 and an_slopes[j_lo + 1] < -1e-12:
        j_lo += 1
    j_hi = j_lo
    if abs(an_slopes[j_lo + 1]) <= 1e-12 and j_lo + 1 < U:
        j_hi = j_lo + 1
    an_min = an_vals[j_lo]

    # Scratch arrays for inside-point vertices & merged kinks
    raw_iv = np.empty(M, dtype=np.float64)
    raw_ij = np.empty(M, dtype=np.float64)
    merged_v = np.empty(U + M, dtype=np.float64)
    merged_j = np.empty(U + M, dtype=np.float64)

    for i in range(n):
        c_i = 0
        out_sum = 0.0
        A_i_left = 0.0
        for m in range(M):
            if in_leaf_mask[m, i]:
                mm = m_arr[m]
                raw_iv[c_i] = (mm + 1.0) * y_train[i] - S_arr[m]
                raw_ij[c_i] = 2.0 / (M * (mm + 1.0))
                A_i_left -= 1.0 / (M * (mm + 1.0))
                c_i += 1
            else:
                out_sum += base_ncm_matrix[m, i]
        alpha_out = out_sum / M

        # Fast path for strictly outside points (c_i == 0): O(log M) binary search on alpha_n
        if c_i == 0:
            init_state[i] = -1  # alpha_n(y) -> +inf while alpha_i(y) = alpha_out
            if alpha_out < an_min - 1e-11:
                continue
            if abs(alpha_out - an_min) <= 1e-11:
                if j_hi > j_lo:
                    num_events = _emit_event(events_y, events_i, events_state_after, num_events, tv[j_lo], i, 0)
                    num_events = _emit_event(events_y, events_i, events_state_after, num_events, tv[j_hi], i, -1)
                else:
                    num_events = _emit_event(events_y, events_i, events_state_after, num_events, tv[j_lo], i, -1)
                continue

            # Left root r_L < tv[j_lo]
            if alpha_out >= an_vals[0] - 1e-11:
                if abs(alpha_out - an_vals[0]) <= 1e-11:
                    r_L = tv[0]
                else:
                    r_L = tv[0] + (alpha_out - an_vals[0]) / an_slopes[0]
            else:
                lo_idx = 0
                hi_idx = j_lo - 1
                while lo_idx < hi_idx:
                    mid = (lo_idx + hi_idx) // 2
                    if an_vals[mid + 1] > alpha_out:
                        lo_idx = mid + 1
                    else:
                        hi_idx = mid
                if abs(alpha_out - an_vals[lo_idx]) <= 1e-11:
                    r_L = tv[lo_idx]
                elif abs(alpha_out - an_vals[lo_idx + 1]) <= 1e-11:
                    r_L = tv[lo_idx + 1]
                else:
                    r_L = tv[lo_idx] + (alpha_out - an_vals[lo_idx]) / an_slopes[lo_idx + 1]
            num_events = _emit_event(events_y, events_i, events_state_after, num_events, r_L, i, 1)

            # Right root r_R > tv[j_hi]
            if alpha_out >= an_vals[U - 1] - 1e-11:
                if abs(alpha_out - an_vals[U - 1]) <= 1e-11:
                    r_R = tv[U - 1]
                else:
                    r_R = tv[U - 1] + (alpha_out - an_vals[U - 1]) / an_slopes[U]
            else:
                lo_idx = j_hi
                hi_idx = U - 2
                while lo_idx < hi_idx:
                    mid = (lo_idx + hi_idx) // 2
                    if an_vals[mid + 1] < alpha_out:
                        lo_idx = mid + 1
                    else:
                        hi_idx = mid
                if abs(alpha_out - an_vals[lo_idx]) <= 1e-11:
                    r_R = tv[lo_idx]
                elif abs(alpha_out - an_vals[lo_idx + 1]) <= 1e-11:
                    r_R = tv[lo_idx + 1]
                else:
                    r_R = tv[lo_idx] + (alpha_out - an_vals[lo_idx]) / an_slopes[lo_idx + 1]
            num_events = _emit_event(events_y, events_i, events_state_after, num_events, r_R, i, -1)
            continue

        # Inside point (c_i >= 1): sort c_i vertices, merge with U test vertices, walk in O(1) per kink
        iv, ij, W = _coalesce_pairs(raw_iv, raw_ij, c_i)

        # Linear two-pointer merge of (tv[:U], tj[:U]) and (iv[:W], ij[:W])
        p_t = 0
        p_w = 0
        K_i = 0
        while p_t < U and p_w < W:
            vt = tv[p_t]
            vw = iv[p_w]
            if abs(vt - vw) <= 1e-11:
                merged_v[K_i] = 0.5 * (vt + vw) if vt != vw else vt
                merged_j[K_i] = tj[p_t] + ij[p_w]
                K_i += 1
                p_t += 1
                p_w += 1
            elif vt < vw:
                merged_v[K_i] = vt
                merged_j[K_i] = tj[p_t]
                K_i += 1
                p_t += 1
            else:
                merged_v[K_i] = vw
                merged_j[K_i] = ij[p_w]
                K_i += 1
                p_w += 1
        while p_t < U:
            merged_v[K_i] = tv[p_t]
            merged_j[K_i] = tj[p_t]
            K_i += 1
            p_t += 1
        while p_w < W:
            merged_v[K_i] = iv[p_w]
            merged_j[K_i] = ij[p_w]
            K_i += 1
            p_w += 1

        s_curr = A_i_left - A_n_left
        z0 = merged_v[0]
        D_curr = _eval_train_score_numba(m_arr, S_arr, in_leaf_mask, base_ncm_matrix, y_train, z0, i, M) - \
                 _eval_test_score_numba(m_arr, S_arr, z0, M)

        # Left infinite ray (-inf, z0)
        if abs(s_curr) <= 1e-12:
            if abs(D_curr) <= 1e-11:
                init_state[i] = 0
            elif D_curr > 0.0:
                init_state[i] = 1
            else:
                init_state[i] = -1
            state_before = init_state[i]
        else:
            init_state[i] = 1 if s_curr < 0.0 else -1
            if abs(D_curr) > 1e-11 and (D_curr * s_curr > 0.0):
                r = z0 - D_curr / s_curr
                state_seg = 1 if s_curr > 0.0 else -1
                num_events = _emit_event(events_y, events_i, events_state_after, num_events, r, i, state_seg)
                state_before = state_seg
            else:
                state_before = init_state[i]

        # Walk kinks z_0 .. z_{K_i - 1} in O(1) per kink
        for j in range(K_i):
            zj = merged_v[j]
            s_next = s_curr + merged_j[j]
            if j < K_i - 1:
                z_next = merged_v[j + 1]
                D_next = D_curr + s_next * (z_next - zj)
                # Refresh exact value only when near zero (O(1) amortized) to prevent drift
                if abs(D_next) <= 1e-9:
                    D_next = _eval_train_score_numba(m_arr, S_arr, in_leaf_mask, base_ncm_matrix, y_train, z_next, i, M) - \
                             _eval_test_score_numba(m_arr, S_arr, z_next, M)

                if abs(D_curr) <= 1e-11:
                    if abs(D_next) <= 1e-11:
                        state_seg = 0
                    elif D_next > 1e-11:
                        state_seg = 1
                    else:
                        state_seg = -1
                    if state_before != 0 or state_seg != 0:
                        num_events = _emit_event(events_y, events_i, events_state_after, num_events, zj, i, state_seg)
                else:
                    if abs(D_next) <= 1e-11:
                        state_seg = 1 if D_curr > 0.0 else -1
                    elif D_curr * D_next < 0.0:
                        r = zj - D_curr * (z_next - zj) / (D_next - D_curr)
                        state_seg = 1 if D_next > 0.0 else -1
                        num_events = _emit_event(events_y, events_i, events_state_after, num_events, r, i, state_seg)
                    else:
                        state_seg = 1 if D_curr > 0.0 else -1

                state_before = state_seg
                s_curr = s_next
                D_curr = D_next
            else:
                # Right infinite ray (z_{K_i - 1}, +inf)
                if abs(D_curr) <= 1e-11:
                    if abs(s_next) <= 1e-12:
                        state_seg = 0
                    elif s_next > 0.0:
                        state_seg = 1
                    else:
                        state_seg = -1
                    if state_before != 0 or state_seg != 0:
                        num_events = _emit_event(events_y, events_i, events_state_after, num_events, zj, i, state_seg)
                else:
                    if abs(s_next) > 1e-12 and (D_curr * s_next < 0.0):
                        r = zj - D_curr / s_next
                        state_seg = 1 if s_next > 0.0 else -1
                        num_events = _emit_event(events_y, events_i, events_state_after, num_events, r, i, state_seg)

    return events_y[:num_events], events_i[:num_events], events_state_after[:num_events], init_state


@njit(fastmath=True)
def _find_all_roots_compiled(m_arr, S_arr, in_leaf_mask, base_ncm_matrix, y_train, test_vertices, M, n):
    """Find all zero-crossings and zero-touching kinks using O(1)-per-kink walks."""
    events_y, events_i, _events_sa, _init_state = _find_all_events_compiled(
        m_arr, S_arr, in_leaf_mask, base_ncm_matrix, y_train, M, n
    )
    return events_y, events_i


@njit(fastmath=True)
def _extract_intervals_from_events(events_y, events_i, events_state_after, init_state, n, tau, epsilon):
    """O(Mn log(Mn)) event-driven sweepline updating rank tallies in O(1) per event."""
    num_events = len(events_y)
    if num_events > 0:
        sort_idx = np.argsort(events_y)
        events_y = events_y[sort_idx]
        events_i = events_i[sort_idx]
        events_state_after = events_state_after[sort_idx]

    state = init_state.copy()
    gt_count = 0
    eq_count = 0
    for i in range(n):
        if state[i] == 1:
            gt_count += 1
        elif state[i] == 0:
            eq_count += 1

    p_init = (gt_count + tau * (eq_count + 1.0)) / (n + 1.0)

    if num_events == 0:
        if p_init > epsilon:
            res = np.empty((1, 2), dtype=np.float64)
            res[0, 0] = -np.inf
            res[0, 1] = np.inf
            return res, np.empty(0, dtype=np.float64)
        return np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=np.float64)

    intervals = np.empty((num_events + 2, 2), dtype=np.float64)
    num_intervals = 0
    inside = p_init > epsilon
    current_lo = -np.inf if inside else 0.0

    idx = 0
    while idx < num_events:
        r = events_y[idx]
        end_idx = idx
        while end_idx < num_events and abs(events_y[end_idx] - r) <= 1e-11:
            end_idx += 1

        # 1. State exactly AT r (every event at r has D_i(r) == 0)
        for k in range(idx, end_idx):
            i = events_i[k]
            old_s = state[i]
            if old_s != 0:
                if old_s == 1:
                    gt_count -= 1
                eq_count += 1
                state[i] = 0

        p_root = (gt_count + tau * (eq_count + 1.0)) / (n + 1.0)
        if p_root > epsilon:
            if not inside:
                current_lo = r
                inside = True
        else:
            if inside:
                intervals[num_intervals, 0] = current_lo
                intervals[num_intervals, 1] = r
                num_intervals += 1
                inside = False

        # 2. State immediately AFTER r in O(1) using precomputed transition flags
        for k in range(idx, end_idx):
            i = events_i[k]
            new_s = events_state_after[k]
            old_s = state[i]
            if old_s != new_s:
                if old_s == 1:
                    gt_count -= 1
                elif old_s == 0:
                    eq_count -= 1

                if new_s == 1:
                    gt_count += 1
                elif new_s == 0:
                    eq_count += 1

                state[i] = new_s

        p_after = (gt_count + tau * (eq_count + 1.0)) / (n + 1.0)
        if p_after > epsilon:
            if not inside:
                current_lo = r
                inside = True
        else:
            if inside:
                intervals[num_intervals, 0] = current_lo
                intervals[num_intervals, 1] = r
                num_intervals += 1
                inside = False

        idx = end_idx

    if inside:
        intervals[num_intervals, 0] = current_lo
        intervals[num_intervals, 1] = np.inf
        num_intervals += 1

    return intervals[:num_intervals], np.unique(events_y)


@njit(fastmath=True)
def _extract_intervals_robust(roots_y, roots_i, m_arr, S_arr, in_leaf_mask, base_ncm_matrix, y_train, M, n, tau, epsilon):
    """O(Mn) Event-driven Sweepline updating ONLY the points that cross zero."""
    num_roots = len(roots_y)
    if num_roots > 0:
        sort_idx = np.argsort(roots_y)
        roots_y = roots_y[sort_idx]
        roots_i = roots_i[sort_idx]

    # Initialize rank state perfectly off to the left of ALL roots
    y_init = roots_y[0] - 1.0 if num_roots > 0 else 0.0
    state = np.zeros(n, dtype=np.int8)
    gt_count = 0
    eq_count = 0

    alpha_n_init = _eval_test_score_numba(m_arr, S_arr, y_init, M)
    for i in range(n):
        alpha_i_init = _eval_train_score_numba(m_arr, S_arr, in_leaf_mask, base_ncm_matrix, y_train, y_init, i, M)
        diff = alpha_i_init - alpha_n_init
        if diff > 1e-12:
            state[i] = 1
            gt_count += 1
        elif diff < -1e-12:
            state[i] = -1
        else:
            state[i] = 0
            eq_count += 1

    p_init = (gt_count + tau * (eq_count + 1.0)) / (n + 1.0)

    if num_roots == 0:
        if p_init > epsilon:
            res = np.empty((1, 2), dtype=np.float64)
            res[0, 0] = -np.inf
            res[0, 1] = np.inf
            return res, np.empty(0, dtype=np.float64)
        return np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=np.float64)

    intervals = np.empty((num_roots + 2, 2), dtype=np.float64)
    num_intervals = 0

    inside = False
    current_lo = 0.0
    if p_init > epsilon:
        inside = True
        current_lo = -np.inf

    idx = 0
    while idx < num_roots:
        r = roots_y[idx]

        # Batch points sharing the exact same root
        end_idx = idx
        while end_idx < num_roots and abs(roots_y[end_idx] - r) <= 1e-11:
            end_idx += 1

        # 1. State exactly AT the root
        for k in range(idx, end_idx):
            i = roots_i[k]
            old_s = state[i]
            if old_s != 0:
                if old_s == 1:
                    gt_count -= 1
                eq_count += 1
                state[i] = 0

        p_root = (gt_count + tau * (eq_count + 1.0)) / (n + 1.0)
        if p_root > epsilon:
            if not inside:
                current_lo = r
                inside = True
        else:
            if inside:
                intervals[num_intervals, 0] = current_lo
                intervals[num_intervals, 1] = r
                num_intervals += 1
                inside = False

        # 2. State safely AFTER the root
        if end_idx < num_roots:
            y_after = (r + roots_y[end_idx]) / 2.0
        else:
            y_after = r + 1.0

        alpha_n_after = _eval_test_score_numba(m_arr, S_arr, y_after, M)
        for k in range(idx, end_idx):
            i = roots_i[k]
            alpha_i_after = _eval_train_score_numba(m_arr, S_arr, in_leaf_mask, base_ncm_matrix, y_train, y_after, i, M)
            diff = alpha_i_after - alpha_n_after

            if diff > 1e-12:
                new_s = 1
            elif diff < -1e-12:
                new_s = -1
            else:
                new_s = 0

            old_s = state[i]
            if old_s != new_s:
                if old_s == 1:
                    gt_count -= 1
                elif old_s == 0:
                    eq_count -= 1

                if new_s == 1:
                    gt_count += 1
                elif new_s == 0:
                    eq_count += 1

                state[i] = new_s

        p_after = (gt_count + tau * (eq_count + 1.0)) / (n + 1.0)
        if p_after > epsilon:
            if not inside:
                current_lo = r
                inside = True
        else:
            if inside:
                intervals[num_intervals, 0] = current_lo
                intervals[num_intervals, 1] = r
                num_intervals += 1
                inside = False

        idx = end_idx

    if inside:
        intervals[num_intervals, 0] = current_lo
        intervals[num_intervals, 1] = np.inf
        num_intervals += 1

    return intervals[:num_intervals], np.unique(roots_y)


def _build_solver_arrays(summaries, n, M):
    """Flatten tree summaries into contiguous arrays for Numba."""
    m_arr = np.zeros(M, dtype=np.float64)
    S_arr = np.zeros(M, dtype=np.float64)
    in_leaf_mask = np.zeros((M, n), dtype=np.bool_)
    base_ncm_matrix = np.zeros((M, n), dtype=np.float64)
    test_kinks = []

    for tree_idx, (base_ncm, leaf_star_idx, leaf_star_mu) in enumerate(summaries):
        leaf_indices = np.asarray(leaf_star_idx, dtype=np.int64)
        m = len(leaf_indices)
        m_arr[tree_idx] = m
        S_arr[tree_idx] = leaf_star_mu * m if m > 0 else 0.0
        base_ncm_matrix[tree_idx] = np.asarray(base_ncm, dtype=np.float64)

        if m > 0:
            test_kinks.append(S_arr[tree_idx] / m)
            in_leaf_mask[tree_idx, leaf_indices] = True

    if test_kinks:
        test_vertices = np.unique(np.array(test_kinks, dtype=np.float64))
    else:
        test_vertices = np.empty(0, dtype=np.float64)

    return (
        np.ascontiguousarray(m_arr),
        np.ascontiguousarray(S_arr),
        np.ascontiguousarray(in_leaf_mask),
        np.ascontiguousarray(base_ncm_matrix),
        np.ascontiguousarray(test_vertices),
    )


def forest_sweepline_solver(
    summaries: list[tuple[NDArray, NDArray, float]],
    y_train: NDArray[np.floating[Any]],
    epsilon: float,
    tau: float,
    n: int,
    M: int,
    return_exact: bool = False,
) -> tuple[float, float] | tuple[list[tuple[float, float]], NDArray[np.floating[Any]]]:
    """Exact O(Mn log(Mn)) sweepline solver for Mondrian forest conformal prediction."""
    y_train_64 = np.asarray(y_train, dtype=np.float64)

    (
        m_arr,
        S_arr,
        in_leaf_mask,
        base_ncm_matrix,
        _test_vertices,
    ) = _build_solver_arrays(summaries, n, M)

    events_y, events_i, events_sa, init_state = _find_all_events_compiled(
        m_arr, S_arr, in_leaf_mask, base_ncm_matrix, y_train_64, M, n
    )

    intervals_arr, sorted_roots = _extract_intervals_from_events(
        events_y, events_i, events_sa, init_state, n, tau, epsilon
    )

    if intervals_arr.shape[0] == 0:
        if return_exact:
            return [], np.array([], dtype=np.float64)
        return np.nan, np.nan

    if not return_exact:
        return float(intervals_arr[0, 0]), float(intervals_arr[-1, 1])

    intervals = [(float(row[0]), float(row[1])) for row in intervals_arr]
    return intervals, sorted_roots
