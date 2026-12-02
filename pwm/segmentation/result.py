"""Container for a piecewise-monotone segmentation of a risk curve."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

INC, DEC = 0, 1  # internal direction codes used by the DP / band scan


@dataclass
class Segmentation:
    """Piecewise-monotone structure of a curve on a grid of m points.

    Conventions
    -----------
    * ``segments``: list of (start, end, direction) with inclusive integer grid
      indices; direction is +1 (non-decreasing) or -1 (non-increasing).
      Consecutive segments alternate direction.
    * ``turning_idx``: (K-1,) float grid indices of the turning points, defined
      as the midpoint of the extreme plateau of the fitted curve at each
      junction (the raw breakpoint is not identified inside a plateau).
    * ``turning_block``: (K-1, 2) inclusive index range of that plateau.
    * ``turning_type``: (K-1,) +1 for a local maximum, -1 for a local minimum.
    """

    K: int
    segments: list
    fit: np.ndarray
    curve: np.ndarray
    turning_idx: np.ndarray
    turning_block: np.ndarray
    turning_type: np.ndarray
    selector: str = ""
    grid: Optional[np.ndarray] = None
    info: dict = field(default_factory=dict)

    @property
    def m(self) -> int:
        return len(self.curve)

    @property
    def directions(self) -> np.ndarray:
        return np.array([d for (_, _, d) in self.segments], dtype=int)

    @property
    def breakpoints(self) -> np.ndarray:
        """End index of every segment except the last."""
        return np.array([e for (_, e, _) in self.segments[:-1]], dtype=int)

    @property
    def junction_values(self) -> np.ndarray:
        """Values of the fit at the ends of the monotone pieces, with the (free) jump between
        two fitted segments absorbed into the piece it extends: at a minimum the junction
        value is min(f[e], f[e+1]), at a maximum max(f[e], f[e+1]); plus f[0] and f[m-1]."""
        v = [self.fit[0]]
        for (s, e, d) in self.segments[:-1]:
            a, b = self.fit[e], self.fit[e + 1]
            v.append(min(a, b) if d == -1 else max(a, b))
        v.append(self.fit[-1])
        return np.array(v, dtype=float)

    @property
    def segment_amplitudes(self) -> np.ndarray:
        """Total rise/fall of each monotone piece of the fit (junction jumps included)."""
        return np.abs(np.diff(self.junction_values))

    @property
    def prominences(self) -> np.ndarray:
        """Per turning point: min of the amplitudes of its two adjacent pieces."""
        a = self.segment_amplitudes
        return np.minimum(a[:-1], a[1:]) if len(a) > 1 else np.zeros(0)

    @property
    def turning_lambda(self) -> np.ndarray:
        if self.grid is None:
            raise ValueError("grid not set")
        return np.interp(self.turning_idx, np.arange(self.m), self.grid)

    def summary(self) -> dict:
        out = {
            "selector": self.selector,
            "K": int(self.K),
            "directions": self.directions.tolist(),
            "turning_idx": self.turning_idx.tolist(),
            "turning_type": self.turning_type.tolist(),
            "turning_block": self.turning_block.tolist(),
            "segment_amplitudes": self.segment_amplitudes.tolist(),
            "prominences": self.prominences.tolist(),
        }
        if self.grid is not None:
            out["turning_lambda"] = self.turning_lambda.tolist()
        return out


def turning_points(fit: np.ndarray, segments: list, tol: float = 1e-10):
    """Locate turning points of a piecewise-monotone fit.

    For each junction between segment k and k+1, take the plateau at the end of
    segment k and the plateau at the start of segment k+1; the turning point is
    the more extreme of the two (both if tied), reported as the plateau midpoint.
    """
    K = len(segments)
    idx = np.zeros(K - 1)
    block = np.zeros((K - 1, 2), dtype=int)
    typ = np.zeros(K - 1, dtype=int)
    for k in range(K - 1):
        s1, e1, d1 = segments[k]
        s2, e2, _ = segments[k + 1]
        a = e1
        while a - 1 >= s1 and abs(fit[a - 1] - fit[e1]) <= tol:
            a -= 1
        b = s2
        while b + 1 <= e2 and abs(fit[b + 1] - fit[s2]) <= tol:
            b += 1
        v1, v2 = fit[e1], fit[s2]
        t = 1 if d1 == 1 else -1  # inc -> dec is a max, dec -> inc is a min
        if abs(v1 - v2) <= tol:
            lo, hi = a, b
        elif (t == 1 and v1 > v2) or (t == -1 and v1 < v2):
            lo, hi = a, e1
        else:
            lo, hi = s2, b
        idx[k] = 0.5 * (lo + hi)
        block[k] = (lo, hi)
        typ[k] = t
    return idx, block, typ
