"""Exact alternating piecewise-isotonic least squares via dynamic programming.

Solves, for every K = 1..K_max,

    S(K) = min_{partition into K contiguous segments, alternating directions}
           sum_j w_j (y_j - f_j)^2 / sum_j w_j,

where f is non-decreasing / non-increasing on each segment. Disjoint
alternating segments with free jumps at the junctions describe exactly the
curves with at most K weakly-monotone pieces (each jump is absorbed by one of
the two adjacent pieces), so this is the exact K-piece L2 projection.

The penalised problem  min_K S(K) + eta*K  is solved for any eta from the path.
S is normalised by the total weight so that, on a uniform grid, it approximates
the (range-normalised) integrated squared error and eta has the same meaning for
every grid size m.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from .isotonic import cost_tables, isotonic_fit
from .result import Segmentation, turning_points


@njit(cache=True)
def _dp(Cinc, Cdec, K_max):
    m = Cinc.shape[0]
    F = np.full((K_max + 1, m, 2), np.inf)
    P = np.full((K_max + 1, m, 2), -1, np.int64)
    for j in range(m):
        F[1, j, 0] = Cinc[0, j]
        F[1, j, 1] = Cdec[0, j]
    for k in range(2, K_max + 1):
        for j in range(k - 1, m):
            for d in range(2):
                best = np.inf
                arg = -1
                for i in range(k - 2, j):
                    if d == 0:
                        v = F[k - 1, i, 1] + Cinc[i + 1, j]
                    else:
                        v = F[k - 1, i, 0] + Cdec[i + 1, j]
                    if v < best:
                        best = v
                        arg = i
                F[k, j, d] = best
                P[k, j, d] = arg
    return F, P


class MonotonePath:
    """Optimal K-piece monotone fits for K = 1..K_max of a single curve."""

    def __init__(self, y, w=None, K_max: int = 15):
        self.y = np.ascontiguousarray(y, dtype=np.float64)
        self.m = len(self.y)
        self.w = np.ones(self.m) if w is None else np.ascontiguousarray(w, dtype=np.float64)
        self.K_max = int(min(K_max, self.m))
        Cinc, Cdec = cost_tables(self.y, self.w)
        F, P = _dp(Cinc, Cdec, self.K_max)
        self._P = P
        last = F[1:, self.m - 1, :]  # (K_max, 2)
        self._last_dir = np.argmin(last, axis=1)  # tie -> INC
        self.sse = last.min(axis=1)  # raw weighted SSE, exactly K segments
        self.S = self.sse / self.w.sum()  # normalised
        self._cache = {}

    # ------------------------------------------------------------------
    def segments(self, K: int) -> list:
        """Segments (start, end, +1/-1) of the optimal exactly-K fit."""
        P = self._P
        j, d = self.m - 1, int(self._last_dir[K - 1])
        segs = []
        for k in range(K, 0, -1):
            i = int(P[k, j, d]) if k > 1 else -1
            segs.append((i + 1, j, 1 if d == 0 else -1))
            j, d = i, 1 - d
        return segs[::-1]

    def fit(self, K: int):
        """(segments, fitted values) of the optimal exactly-K fit."""
        if K not in self._cache:
            segs = self.segments(K)
            f = np.empty(self.m)
            for s, e, d in segs:
                f[s : e + 1] = isotonic_fit(self.y[s : e + 1], self.w[s : e + 1], increasing=(d == 1))
            self._cache[K] = (segs, f)
        return self._cache[K]

    def n_blocks(self, K: int, tol: float = 1e-10) -> int:
        """Number of constant runs in the fitted curve (isotonic degrees of freedom)."""
        _, f = self.fit(K)
        return int(1 + np.sum(np.abs(np.diff(f)) > tol))

    def S_le(self) -> np.ndarray:
        """Best normalised SSE with at most K pieces (cumulative minimum)."""
        return np.minimum.accumulate(self.S)

    def K_for_eta(self, eta) -> np.ndarray:
        """argmin_K S(K) + eta*K for scalar or array eta (smallest K on ties)."""
        eta = np.atleast_1d(np.asarray(eta, dtype=float))
        K = np.arange(1, self.K_max + 1)
        crit = self.S[None, :] + eta[:, None] * K[None, :]
        return np.argmin(crit, axis=1) + 1

    def segmentation(self, K: int, selector: str = "", grid=None, info=None) -> Segmentation:
        segs, f = self.fit(K)
        idx, block, typ = turning_points(f, segs)
        return Segmentation(
            K=int(K),
            segments=segs,
            fit=f,
            curve=self.y,
            turning_idx=idx,
            turning_block=block,
            turning_type=typ,
            selector=selector,
            grid=None if grid is None else np.asarray(grid),
            info={} if info is None else info,
        )
