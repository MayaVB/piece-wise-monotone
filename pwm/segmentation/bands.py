"""Simultaneous confidence bands for a risk curve and the minimum number of
monotone pieces of any curve that fits inside a band.

Band selector logic
-------------------
If the band [lo, up] covers the population risk R on the whole grid (prob.
~1-beta), then R itself is a feasible curve, hence

    K_band := min #monotone pieces of g with lo <= g <= up   <=   K(R).

So turning points declared by K_band are spurious with prob. <= ~beta. A turning
point of R whose prominence (smaller adjacent rise/fall) exceeds 4x the band
half-width cannot be removed and is always detected.

``min_pieces_in_band`` is exact: a segment is feasible as non-decreasing iff
max_{i<=j} lo_i <= up_j for all j in it, feasibility is inherited by
sub-intervals, so the greedy scan (extend each piece as far as possible, then
switch direction) is optimal for a fixed starting direction (exchange
argument); we take the better of the two starting directions.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numba import njit

from .isotonic import isotonic_fit


@dataclass
class Band:
    center: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    halfwidth: np.ndarray
    kind: str
    level: float  # 1 - beta
    info: dict = field(default_factory=dict)


def bootstrap_deviations(L: np.ndarray, B: int = 1000, scheme: str = "efron", rng=None):
    """Bootstrap draws of the noise process: returns (Rhat, dev) with dev (B, m) = R*_b - Rhat.

    One draw can be shared by several band constructions / levels (the bands in
    this module consume the RNG identically through this function)."""
    rng = np.random.default_rng(rng)
    L = np.asarray(L, dtype=np.float64)
    n, m = L.shape
    Rhat = L.mean(axis=0)
    if scheme == "efron":
        W = rng.multinomial(n, np.full(n, 1.0 / n), size=B).astype(np.float64)
        dev = W @ L / n - Rhat
    elif scheme == "gaussian":
        dev = rng.standard_normal((B, n)) @ (L - Rhat) / n
    else:
        raise ValueError(scheme)
    return Rhat, dev


def bootstrap_band(
    L: np.ndarray,
    beta: float = 0.1,
    B: int = 1000,
    studentize: bool = True,
    scheme: str = "efron",
    rng=None,
    s_floor: float = 1e-3,
) -> Band:
    """Simultaneous (1-beta) band for E[L(lambda_j)] from per-example losses.

    Bootstraps the sup over the grid of |R*_j - R_j| (divided by s_j if
    ``studentize``), which automatically accounts for the heteroscedastic and
    strongly grid-correlated noise of an average of step-function losses.
    """
    L = np.asarray(L, dtype=np.float64)
    n, m = L.shape
    s = L.std(axis=0, ddof=1) if n > 1 else np.zeros(m)
    s_eff = np.maximum(s, s_floor)
    Rhat, dev = bootstrap_deviations(L, B=B, scheme=scheme, rng=rng)
    dev = np.abs(dev)
    if studentize:
        T = np.sqrt(n) * (dev / s_eff).max(axis=1)
        c = float(np.quantile(T, 1.0 - beta))
        h = c * s_eff / np.sqrt(n)
    else:
        T = dev.max(axis=1)
        c = float(np.quantile(T, 1.0 - beta))
        h = np.full(m, c)
    return Band(Rhat, Rhat - h, Rhat + h, h, f"bootstrap-{scheme}{'-stud' if studentize else ''}",
                1.0 - beta, {"c": c, "B": B, "n": n})


def oscillation_band(L: np.ndarray, beta: float = 0.1, B: int = 1000, scheme: str = "efron", rng=None) -> Band:
    """Band of constant half-width delta/2, delta = (1-beta) quantile of the bootstrap
    oscillation  max_j eps*_j - min_j eps*_j  of the noise process eps = Rhat - R.

    Same guarantee as a sup-norm band for the structural question: if
    osc(eps) <= delta, then R + c lies in Rhat +- delta/2 for the constant
    c = (max eps + min eps)/2, and a constant shift does not change monotone
    structure, so  K_band(osc) <= K(R).  Since osc(eps)/2 <= sup|eps| it is never
    wider than the (unstudentized) sup band, and much narrower when per-example
    losses are strongly correlated across the grid (a common level shift does not
    count as noise for the structure).
    """
    L = np.asarray(L, dtype=np.float64)
    n, m = L.shape
    Rhat, dev = bootstrap_deviations(L, B=B, scheme=scheme, rng=rng)
    osc = dev.max(axis=1) - dev.min(axis=1)
    delta = float(np.quantile(osc, 1.0 - beta))
    hw = np.full(m, delta / 2.0)
    return Band(Rhat, Rhat - hw, Rhat + hw, hw, f"oscillation-{scheme}", 1.0 - beta,
                {"c": delta, "delta": delta, "B": B, "n": n})


def hoeffding_band(L: np.ndarray, beta: float = 0.1, lo: float = 0.0, hi: float = 1.0) -> Band:
    """Finite-sample valid band for losses in [lo, hi] (Hoeffding + union bound over grid)."""
    L = np.asarray(L, dtype=np.float64)
    n, m = L.shape
    Rhat = L.mean(axis=0)
    h = (hi - lo) * np.sqrt(np.log(2.0 * m / beta) / (2.0 * n))
    hw = np.full(m, h)
    return Band(Rhat, Rhat - hw, Rhat + hw, hw, "hoeffding", 1.0 - beta, {"n": n})


@njit(cache=True)
def _greedy_pieces(lo, up, d0):
    m = lo.shape[0]
    ends = np.empty(m, np.int64)
    dirs = np.empty(m, np.int64)
    K = 0
    pos = 0
    d = d0
    while pos < m:
        j = pos
        if d == 0:
            run = lo[pos]
            while j + 1 < m:
                r = run if run > lo[j + 1] else lo[j + 1]
                if r <= up[j + 1]:
                    run = r
                    j += 1
                else:
                    break
        else:
            run = up[pos]
            while j + 1 < m:
                r = run if run < up[j + 1] else up[j + 1]
                if r >= lo[j + 1]:
                    run = r
                    j += 1
                else:
                    break
        ends[K] = j
        dirs[K] = d
        K += 1
        pos = j + 1
        d = 1 - d
    return K, ends[:K].copy(), dirs[:K].copy()


def min_pieces_in_band(lower, upper):
    """Exact minimum number of monotone pieces of a curve inside [lower, upper].

    Returns (K, segments) where segments are (start, end, +1/-1) of a greedy
    (right-pushed) minimal partition. Ties between the two starting directions
    go to the partition whose first piece extends further.
    """
    lo = np.ascontiguousarray(lower, dtype=np.float64)
    up = np.ascontiguousarray(upper, dtype=np.float64)
    best = None
    for d0 in (0, 1):
        K, ends, dirs = _greedy_pieces(lo, up, d0)
        key = (K, -ends[0])
        if best is None or key < best[0]:
            best = (key, K, ends, dirs)
    _, K, ends, dirs = best
    segs, s = [], 0
    for e, d in zip(ends, dirs):
        segs.append((int(s), int(e), 1 if d == 0 else -1))
        s = e + 1
    return int(K), segs


def straightened_curve(center, lower, upper, segments) -> np.ndarray:
    """A curve inside the band that is monotone on each given segment.

    On a non-decreasing segment every feasible g satisfies
    runmax(lower) <= g <= reverse-runmin(upper); both envelopes are
    non-decreasing, so clipping the isotonic fit of ``center`` between them
    stays monotone and inside the band (mirror for non-increasing).
    """
    g = np.empty_like(np.asarray(center, dtype=float))
    for s, e, d in segments:
        c, lo, up = center[s : e + 1], lower[s : e + 1], upper[s : e + 1]
        if d == 1:
            env_lo = np.maximum.accumulate(lo)
            env_up = np.minimum.accumulate(up[::-1])[::-1]
            f = isotonic_fit(c, increasing=True)
        else:
            env_lo = np.maximum.accumulate(lo[::-1])[::-1]
            env_up = np.minimum.accumulate(up)
            f = isotonic_fit(c, increasing=False)
        g[s : e + 1] = np.clip(f, env_lo, env_up)
    return g
