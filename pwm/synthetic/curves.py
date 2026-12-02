"""Population risk curves with a known number K of monotone regions.

Curves live on the continuous domain x in [0, 1] (the lambda range rescaled), so
changing the grid size m refines the same problem instead of changing it. The
ground truth used for evaluation is the structure ON THE GRID (a segment shorter
than the grid spacing can disappear at coarse m; we record that).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..segmentation import MonotonePath, min_pieces_in_band


@dataclass
class PiecewiseCurve:
    knots: np.ndarray          # (K+1,) 0 = x_0 < ... < x_K = 1
    values: np.ndarray         # (K+1,) values at the knots (alternating up / down)
    shape: str = "linear"      # "linear" or "cosine" (zero slope at turning points)

    @property
    def K(self):
        return len(self.knots) - 1

    @property
    def turning_points(self):
        return self.knots[1:-1]

    @property
    def directions(self):
        return np.sign(np.diff(self.values)).astype(int)

    @property
    def amplitudes(self):
        return np.abs(np.diff(self.values))

    def __call__(self, x):
        x = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
        k = np.clip(np.searchsorted(self.knots, x, side="right") - 1, 0, self.K - 1)
        u = (x - self.knots[k]) / (self.knots[k + 1] - self.knots[k])
        if self.shape == "cosine":
            u = 0.5 * (1.0 - np.cos(np.pi * u))
        elif self.shape != "linear":
            raise ValueError(self.shape)
        return self.values[k] + (self.values[k + 1] - self.values[k]) * u


@dataclass
class TabulatedCurve:
    """A curve given by values on a uniform grid of [0, 1] (e.g. the COCO reference fit)."""
    y: np.ndarray
    name: str = "tabulated"

    def __call__(self, x):
        return np.interp(np.asarray(x, dtype=float), np.linspace(0, 1, len(self.y)), self.y)


def make_curve(K: int, amplitude: float = 0.02, amplitudes=None, lengths=None, start: str = "dec",
               level: float = 0.35, shape: str = "linear", short_frac: float | None = None) -> PiecewiseCurve:
    """K alternating monotone pieces.

    amplitude   : common rise/fall of every piece (the prominence of every turning point)
    amplitudes  : per-piece override (length K)
    lengths     : per-piece relative lengths (default equal)
    short_frac  : shortcut for K >= 3: one middle piece of this fraction of the domain,
                  the others share the rest equally
    level       : midpoint of the curve's range
    """
    a = np.full(K, float(amplitude)) if amplitudes is None else np.asarray(amplitudes, float)
    if short_frac is not None:
        if K < 3:
            raise ValueError("short_frac needs K >= 3")
        lengths = np.full(K, (1.0 - short_frac) / (K - 1))
        lengths[K // 2] = short_frac
    w = np.full(K, 1.0 / K) if lengths is None else np.asarray(lengths, float) / np.sum(lengths)
    knots = np.concatenate([[0.0], np.cumsum(w)])
    knots[-1] = 1.0
    d = -1 if start == "dec" else 1
    v = [0.0]
    for k in range(K):
        v.append(v[-1] + d * a[k])
        d = -d
    v = np.array(v)
    v += level - 0.5 * (v.max() + v.min())
    return PiecewiseCurve(knots=knots, values=v, shape=shape)


def grid_truth(curve, grid01, K_max: int = 15) -> dict:
    """Exact structure of the curve evaluated on the grid.

    K_grid       min #monotone pieces of the discretized curve (zero-width band)
    tp_idx       true turning points in (fractional) grid-index units: the continuous
                 knots if the discretization keeps all of them, otherwise the
                 turning points of the exact K_grid-piece fit of the discretized curve
    d0           first direction; types: -1 min / +1 max
    """
    R = curve(grid01)
    K_grid, _ = min_pieces_in_band(R, R)
    seg = MonotonePath(R, K_max=max(K_max, K_grid)).segmentation(K_grid)
    step = grid01[1] - grid01[0]
    if isinstance(curve, PiecewiseCurve) and K_grid == curve.K:
        tp = (curve.turning_points - grid01[0]) / step
        d0 = int(curve.directions[0])
        exact = True
    else:
        tp = np.asarray(seg.turning_idx, float)
        d0 = int(seg.directions[0])
        exact = False
    types = np.array([(-1 if (d0 == -1) == (k % 2 == 0) else 1) for k in range(K_grid - 1)], dtype=int)
    return {"R": R, "K_grid": int(K_grid), "K_cont": int(getattr(curve, "K", K_grid)), "tp_idx": tp, "d0": d0,
            "types": types, "fit": seg.fit, "knots_exact": exact}
