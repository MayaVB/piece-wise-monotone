"""Noise constants of a per-example loss distribution, and calibration of the
synthetic generators to COCO.

For an average of n examples the noise process is approx. N(0, Sigma / n), with
Sigma the per-example covariance over the grid. The band half-widths then scale
as c / sqrt(n) with population constants

    c_osc  = q_{1-beta}( max eps - min eps ) / 2         (oscillation band)
    c_sup  = q_{1-beta}( max |eps| )                     (unstudentized sup band)
    c_stud = q_{1-beta}( max |eps_j| / s_j ) * mean(s)   (studentized band, mean half-width)

with eps ~ N(0, Sigma). These are the quantities that govern detection (a turning
point of prominence Delta is detected once Delta >~ 2-4 c / sqrt(n)), so they are
what we match.
"""
from __future__ import annotations

import numpy as np


def noise_constants(L, beta=0.1, draws=4000, rng=0, lag_fracs=(0.05, 0.1, 0.27, 0.5)) -> dict:
    rng = np.random.default_rng(rng)
    L = np.asarray(L, float)
    m = L.shape[1]
    S = np.cov(L, rowvar=False)
    w, V = np.linalg.eigh(S)
    root = V * np.sqrt(np.clip(w, 0, None))
    eps = rng.standard_normal((draws, m)) @ root.T
    s = np.sqrt(np.clip(np.diag(S), 0, None))
    s_eff = np.maximum(s, 1e-3)
    with np.errstate(invalid="ignore", divide="ignore"):
        C = S / np.outer(s, s)
    acf = {}
    for f in lag_fracs:
        k = int(round(f * (m - 1)))
        if 0 < k < m:
            acf[f"{f:g}"] = float(np.nanmean(np.diag(C, k)))
    return {
        "c_osc": float(np.quantile(eps.max(1) - eps.min(1), 1 - beta) / 2),
        "c_sup": float(np.quantile(np.abs(eps).max(1), 1 - beta)),
        "c_stud": float(np.quantile((np.abs(eps) / s_eff).max(1), 1 - beta) * s_eff.mean()),
        "sd_mean": float(s.mean()),
        "acf": acf,
    }


def calibrate_copula(curve, x, target, n_sim=20000, ell_grid=None, rng=0, beta=0.1):
    """rho from the mean per-example sd; ell (by grid search) to match c_osc."""
    from .generators import threshold_copula
    R = curve(x)
    rho = float(min(1.0, target["sd_mean"] / np.mean(np.sqrt(R * (1 - R)))))
    ell_grid = np.logspace(-3, 1, 25) if ell_grid is None else np.asarray(ell_grid, float)
    rows = []
    for ell in ell_grid:
        L = threshold_copula(R, n_sim, x, np.random.default_rng(rng), rho=rho, ell=ell)
        nc = noise_constants(L, beta=beta, rng=rng)
        rows.append({"ell": float(ell), **nc})
    k = int(np.argmin([abs(r["c_osc"] - target["c_osc"]) for r in rows]))
    return {"rho": rho, "ell": rows[k]["ell"], "achieved": rows[k], "scan": rows}


def calibrate_step(curve, x, target, n_sim=20000, J=3, M=4, s_grid=None, rng=0, beta=0.1):
    """nuisance step size s (J, M fixed) to match c_osc."""
    from .generators import jordan, step_model
    jc = jordan(curve)
    s_grid = np.linspace(0.0, 0.12, 25) if s_grid is None else np.asarray(s_grid, float)
    rows = []
    for s in s_grid:
        try:
            L = step_model(curve, n_sim, x, np.random.default_rng(rng), J=J, M=M, s=s, jordan_cache=jc)
        except ValueError:
            break
        rows.append({"s": float(s), **noise_constants(L, beta=beta, rng=rng)})
    k = int(np.argmin([abs(r["c_osc"] - target["c_osc"]) for r in rows]))
    return {"J": J, "M": M, "s": rows[k]["s"], "achieved": rows[k], "scan": rows}
