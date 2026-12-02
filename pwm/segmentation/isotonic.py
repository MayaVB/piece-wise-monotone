"""Weighted isotonic regression (PAVA) and all-segment isotonic cost tables.

``inc_cost_table(y, w)[i, j]`` is the weighted SSE of the best non-decreasing
fit to ``y[i..j]`` (inclusive). For a fixed start ``i`` the table row is built
with an online pool-adjacent-violators pass, which is amortised O(1) per
appended point, so the full table costs O(m^2).

Blocks are stored as (weight, mean, within-block SS); merges use the stable
parallel-variance update, avoiding sum-of-squares cancellation.
"""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def _pava_inc(y, w):
    m = y.shape[0]
    bw = np.empty(m)
    bm = np.empty(m)
    bs = np.empty(m, np.int64)
    nb = 0
    for j in range(m):
        bw[nb] = w[j]
        bm[nb] = y[j]
        bs[nb] = j
        nb += 1
        while nb > 1 and bm[nb - 2] > bm[nb - 1]:
            W = bw[nb - 2] + bw[nb - 1]
            bm[nb - 2] = (bw[nb - 2] * bm[nb - 2] + bw[nb - 1] * bm[nb - 1]) / W
            bw[nb - 2] = W
            nb -= 1
    out = np.empty(m)
    for b in range(nb):
        end = bs[b + 1] if b + 1 < nb else m
        for j in range(bs[b], end):
            out[j] = bm[b]
    return out


@njit(cache=True)
def _inc_cost_table(y, w):
    m = y.shape[0]
    C = np.full((m, m), np.inf)
    bw = np.empty(m)
    bm = np.empty(m)
    bss = np.empty(m)
    for i in range(m):
        nb = 0
        total = 0.0
        for j in range(i, m):
            bw[nb] = w[j]
            bm[nb] = y[j]
            bss[nb] = 0.0
            nb += 1
            while nb > 1 and bm[nb - 2] > bm[nb - 1]:
                w1 = bw[nb - 2]
                w2 = bw[nb - 1]
                W = w1 + w2
                d = bm[nb - 2] - bm[nb - 1]
                total -= bss[nb - 2] + bss[nb - 1]
                bss[nb - 2] = bss[nb - 2] + bss[nb - 1] + w1 * w2 / W * d * d
                bm[nb - 2] = (w1 * bm[nb - 2] + w2 * bm[nb - 1]) / W
                bw[nb - 2] = W
                total += bss[nb - 2]
                nb -= 1
            C[i, j] = total if total > 0.0 else 0.0
    return C


def _as_arrays(y, w):
    y = np.ascontiguousarray(y, dtype=np.float64)
    if w is None:
        w = np.ones_like(y)
    else:
        w = np.ascontiguousarray(w, dtype=np.float64)
    return y, w


def isotonic_fit(y, w=None, increasing: bool = True) -> np.ndarray:
    """Weighted least-squares monotone fit of ``y``."""
    y, w = _as_arrays(y, w)
    if increasing:
        return _pava_inc(y, w)
    return -_pava_inc(-y, w)


def cost_tables(y, w=None):
    """Return (C_inc, C_dec), each (m, m); entry [i, j] = SSE on y[i..j]."""
    y, w = _as_arrays(y, w)
    return _inc_cost_table(y, w), _inc_cost_table(-y, w)
