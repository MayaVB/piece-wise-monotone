"""Bounded per-example losses in [0, 1] whose expectation is exactly a given risk curve.

Sampling noise therefore comes from averaging bounded per-example losses (never
from Gaussian noise added to the curve).

threshold_copula
    L_i(x) = (1 - rho) R(x) + rho * 1{ Z_i(x) <= Phi^{-1}(R(x)) }
    Z_i a stationary Gaussian (Ornstein-Uhlenbeck) path with correlation
    exp(-|x - x'| / ell). E L_i = R; Var L_i = rho^2 R(1-R).
    ell -> inf : Z_i constant, losses comonotone in R  -> Rhat = G_n o R cannot
                 create a turning point; ell -> 0 : independent across the grid.

step_model  (COCO-like: each example's loss is a step function of x)
    L_i(x) = b_i + (A_U/J) #{u_ik <= x} - (A_D/J) #{d_ik <= x}
                 + s (#{v_ik <= x} - #{w_ik <= x})
    R = R(0) + U - D (Jordan decomposition, A_U = U(1), A_D = D(1)); signal
    steps u ~ U/A_U, d ~ D/A_D (J each); M balanced nuisance up/down steps of
    size s at uniform locations (mean zero); b_i a symmetric two-point common
    level shift around R(0) of the largest size keeping L_i in [0, 1].
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def ou_paths(n, x, ell, rng):
    x = np.asarray(x, float)
    Z = np.empty((n, len(x)))
    Z[:, 0] = rng.standard_normal(n)
    if np.isinf(ell):
        Z[:] = Z[:, [0]]
        return Z
    for j in range(1, len(x)):
        a = np.exp(-(x[j] - x[j - 1]) / ell)
        Z[:, j] = a * Z[:, j - 1] + np.sqrt(1.0 - a * a) * rng.standard_normal(n)
    return Z


def threshold_copula(R, n, x, rng, rho=0.5, ell=0.1):
    R = np.asarray(R, float)
    if np.any(R <= 0) or np.any(R >= 1):
        raise ValueError("copula needs 0 < R < 1")
    q = norm.ppf(R)
    Z = ou_paths(n, x, ell, rng)
    return (1.0 - rho) * R[None, :] + rho * (Z <= q[None, :])


def _counts_le(locs, x):
    """counts[i, j] = #{k : locs[i, k] <= x_j} for a sorted grid x."""
    n = locs.shape[0]
    pos = np.searchsorted(x, locs, side="left")  # first j with x_j >= loc
    H = np.zeros((n, len(x) + 1), dtype=np.int32)
    np.add.at(H, (np.repeat(np.arange(n), locs.shape[1]), pos.ravel()), 1)
    return np.cumsum(H[:, :-1], axis=1)


def jordan(curve, fine=20001):
    xf = np.linspace(0.0, 1.0, fine)
    Rf = curve(xf)
    dR = np.diff(Rf)
    U = np.concatenate([[0.0], np.cumsum(np.maximum(dR, 0))])
    D = np.concatenate([[0.0], np.cumsum(np.maximum(-dR, 0))])
    return xf, Rf[0], U, D


def step_model(curve, n, x, rng, J=3, M=4, s=0.05, jordan_cache=None):
    xf, R0, U, D = jordan(curve) if jordan_cache is None else jordan_cache
    AU, AD = U[-1], D[-1]
    hb = min(R0 - AD - s * M, 1.0 - AU - s * M - R0)
    if hb < 0:
        raise ValueError(f"step model infeasible: R0={R0:.3f} A_U={AU:.3f} A_D={AD:.3f} sM={s * M:.3f}")
    b = R0 + hb * rng.choice([-1.0, 1.0], size=n)
    L = np.repeat(b[:, None], len(x), axis=1)
    if AU > 0:
        u = np.interp(rng.uniform(size=(n, J)), U / AU, xf)
        L += AU / J * _counts_le(u, x)
    if AD > 0:
        d = np.interp(rng.uniform(size=(n, J)), D / AD, xf)
        L -= AD / J * _counts_le(d, x)
    if M > 0 and s > 0:
        L += s * (_counts_le(rng.uniform(size=(n, M)), x) - _counts_le(rng.uniform(size=(n, M)), x))
    return L


def generate(kind, curve, n, x, rng, **kw):
    if kind == "copula":
        return threshold_copula(curve(x), n, x, rng, **kw)
    if kind == "step":
        return step_model(curve, n, x, rng, **kw)
    raise ValueError(kind)
