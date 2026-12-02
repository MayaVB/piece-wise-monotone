"""Correctness tests for the segmentation core against independent brute force."""
import itertools

import _runner  # noqa: F401  (sets sys.path)
import numpy as np
from scipy.optimize import linprog
from sklearn.isotonic import IsotonicRegression

from pwm.segmentation import (MonotonePath, cost_tables, isotonic_fit, min_pieces_in_band,
                              segment, straightened_curve)


def _sk_sse(y, w, inc):
    f = IsotonicRegression(increasing=inc).fit_transform(np.arange(len(y)), y, sample_weight=w)
    return float(np.sum(w * (y - f) ** 2))


def _partitions(m):
    """All ordered partitions of range(m) into contiguous segments (as end-index lists)."""
    for r in range(m):
        for ends in itertools.combinations(range(m - 1), r):
            yield list(ends) + [m - 1]


def test_isotonic_fit_matches_sklearn():
    rng = np.random.default_rng(0)
    for _ in range(50):
        m = rng.integers(1, 40)
        y, w = rng.normal(size=m), rng.uniform(0.1, 3, size=m)
        for inc in (True, False):
            ref = IsotonicRegression(increasing=inc).fit_transform(np.arange(m), y, sample_weight=w)
            assert np.allclose(isotonic_fit(y, w, increasing=inc), ref, atol=1e-10)


def test_cost_tables_match_sklearn():
    rng = np.random.default_rng(1)
    for _ in range(10):
        m = rng.integers(2, 25)
        y, w = rng.normal(size=m), rng.uniform(0.1, 3, size=m)
        Ci, Cd = cost_tables(y, w)
        for i in range(m):
            for j in range(i, m):
                assert abs(Ci[i, j] - _sk_sse(y[i:j + 1], w[i:j + 1], True)) < 1e-9
                assert abs(Cd[i, j] - _sk_sse(y[i:j + 1], w[i:j + 1], False)) < 1e-9


def test_dp_matches_brute_force():
    rng = np.random.default_rng(2)
    for trial in range(25):
        m = int(rng.integers(2, 10))
        y = rng.normal(size=m) if trial % 2 else np.cumsum(rng.normal(size=m))
        w = rng.uniform(0.2, 2, size=m)
        best = np.full(m, np.inf)
        for ends in _partitions(m):
            K = len(ends)
            for d0 in (True, False):
                cost, s, d = 0.0, 0, d0
                for e in ends:
                    cost += _sk_sse(y[s:e + 1], w[s:e + 1], d)
                    s, d = e + 1, not d
                best[K - 1] = min(best[K - 1], cost)
        p = MonotonePath(y, w, K_max=m)
        assert np.allclose(p.sse, best, atol=1e-9), (p.sse, best)
        # the returned fit realises the optimum and has the claimed structure
        for K in range(1, m + 1):
            segs, f = p.fit(K)
            assert len(segs) == K
            assert abs(np.sum(w * (y - f) ** 2) - best[K - 1]) < 1e-9
            for (s, e, d), nxt in zip(segs, segs[1:] + [None]):
                if nxt is not None:
                    assert nxt[2] == -d and nxt[0] == e + 1
                assert np.all(d * np.diff(f[s:e + 1]) >= -1e-12)
        # at-most-K SSE is non-increasing
        assert np.all(np.diff(p.S_le()) <= 1e-15)


def _lp_feasible(lo, up, segs):
    m = len(lo)
    A, b = [], []
    for s, e, d in segs:
        for j in range(s, e):
            row = np.zeros(m)
            row[j], row[j + 1] = d, -d  # d*(g_j - g_{j+1}) <= 0
            A.append(row)
            b.append(0.0)
    res = linprog(np.zeros(m), A_ub=np.array(A) if A else None, b_ub=np.array(b) if b else None,
                  bounds=list(zip(lo, up)), method="highs")
    return res.status == 0


def test_band_greedy_matches_lp_brute_force():
    rng = np.random.default_rng(3)
    for trial in range(30):
        m = int(rng.integers(1, 9))
        c = np.cumsum(rng.normal(size=m)) if trial % 2 else rng.normal(size=m)
        h = rng.uniform(0.05, 1.5, size=m)
        lo, up = c - h, c + h
        best = m + 1
        for ends in _partitions(m):
            if len(ends) >= best:
                continue
            for d0 in (1, -1):
                segs, s, d = [], 0, d0
                for e in ends:
                    segs.append((s, e, d))
                    s, d = e + 1, -d
                if _lp_feasible(lo, up, segs):
                    best = min(best, len(ends))
                    break
        K, segs = min_pieces_in_band(lo, up)
        assert K == best, (K, best)
        assert _lp_feasible(lo, up, segs)
        g = straightened_curve(c, lo, up, segs)
        assert np.all(g >= lo - 1e-12) and np.all(g <= up + 1e-12)
        for s, e, d in segs:
            assert np.all(d * np.diff(g[s:e + 1]) >= -1e-12)


def test_band_never_exceeds_true_K_when_covering():
    # a K=3 curve inside its own band must give K_band <= 3
    x = np.linspace(0, 1, 200)
    R = np.where(x < 0.3, 1 - x, np.where(x < 0.7, 0.7 + (x - 0.3), 1.1 - 2 * (x - 0.7)))
    rng = np.random.default_rng(4)
    for _ in range(20):
        lo = R - rng.uniform(0, 0.05, size=200)
        up = R + rng.uniform(0, 0.05, size=200)
        K, _ = min_pieces_in_band(lo, up)
        assert K <= 3


def test_osc_band_narrower_and_controls_false_turns():
    from pwm.segmentation import bootstrap_band, oscillation_band
    rng = np.random.default_rng(6)
    m, n = 100, 400
    x = np.linspace(0, 1, m)
    R = 0.5 - 0.3 * x + 0.4 * np.maximum(x - 0.5, 0)  # K = 2
    over = 0
    reps = 200
    for r in range(reps):
        # large common per-example shift + small grid-local noise
        L = R + rng.normal(0, 0.3, size=(n, 1)) + rng.normal(0, 0.05, size=(n, m))
        b_sup = bootstrap_band(L, beta=0.1, B=400, studentize=False, rng=r)
        b_osc = oscillation_band(L, beta=0.1, B=400, rng=r)  # same seed -> same bootstrap draws
        assert b_osc.halfwidth[0] <= b_sup.halfwidth[0] + 1e-12
        K, _ = min_pieces_in_band(b_osc.lower, b_osc.upper)
        over += K > 2
    assert over / reps <= 0.15, over / reps


def test_amplitudes_absorb_junction_jumps():
    # a one-point first piece: the drop 0.20 -> 0.16 is a jump between fitted segments
    y = np.concatenate([[0.20], np.linspace(0.16, 0.80, 30)])
    seg = MonotonePath(y, K_max=3).segmentation(2)
    assert seg.directions.tolist() == [-1, 1]
    assert np.allclose(seg.segment_amplitudes, [0.04, 0.64])
    assert np.allclose(seg.prominences, [0.04])


def test_segment_api_on_noisy_u_curve():
    rng = np.random.default_rng(5)
    m, n = 100, 2000
    x = np.linspace(0, 1, m)
    R = 0.2 + 0.6 * (x - 0.4) ** 2  # K = 2, minimum at 0.4
    L = (rng.uniform(size=(n, 1)) < R[None, :]).astype(float)  # comonotone Bernoulli losses
    out = segment(L, selectors=("band", "osc", "hoeffding", "cv", "penalty", "bic", "sign"), grid=x, rng=0)
    assert out["band"].K == 2, out["band"].K
    assert out["osc"].K == 2, out["osc"].K
    assert out["band"].directions.tolist() == [-1, 1]
    assert abs(out["band"].turning_lambda[0] - 0.4) < 0.1
    assert out["band"].turning_type.tolist() == [-1]


if __name__ == "__main__":
    _runner.run(globals())
