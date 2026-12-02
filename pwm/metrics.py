"""Structural recovery metrics (spec section 7, plus Hausdorff and excess-risk metrics).

Turning points are handled in grid-index units (float; plateau midpoints may be
half-integers). For a uniform grid, lambda error = index error * grid step.
"""
from __future__ import annotations

import numpy as np


def k_summary(K_hat, K_ref) -> dict:
    """Exact recovery, |K_hat - K_ref| summaries and the empirical distribution of K_hat."""
    K_hat = np.asarray(K_hat)
    K_ref = np.broadcast_to(np.asarray(K_ref), K_hat.shape)
    err = K_hat.astype(float) - K_ref
    vals, cnt = np.unique(K_hat, return_counts=True)
    return {
        "reps": int(K_hat.size),
        "p_exact": float(np.mean(err == 0)),
        "p_under": float(np.mean(err < 0)),
        "p_over": float(np.mean(err > 0)),
        "abs_err_mean": float(np.mean(np.abs(err))),
        "abs_err_median": float(np.median(np.abs(err))),
        "abs_err_sd": float(np.std(np.abs(err), ddof=1)) if err.size > 1 else 0.0,
        "signed_err_mean": float(np.mean(err)),
        "dist": {int(v): float(c / K_hat.size) for v, c in zip(vals, cnt)},
    }


def matched_tp_errors(tp_hat, K_hat, d0_hat, tp_ref, d0_ref):
    """Order-matched turning-point errors for repetitions with K_hat == K_ref and the same
    first direction (hence identical direction sequence).

    tp_hat (R, P) NaN-padded indices; returns (ok_mask (R,), signed errors (R_ok, K_ref-1)).
    """
    tp_ref = np.asarray(tp_ref, dtype=float)
    k = len(tp_ref)
    ok = (np.asarray(K_hat) == k + 1) & (np.asarray(d0_hat) == d0_ref)
    if k == 0:
        return ok, np.zeros((int(ok.sum()), 0))
    e = np.asarray(tp_hat, dtype=float)[ok][:, :k] - tp_ref[None, :]
    return ok, e


def hausdorff(tp_hat_row, tp_ref) -> float:
    """Hausdorff distance between turning-point sets (NaN if either set is empty)."""
    a = np.asarray(tp_hat_row, dtype=float)
    a = a[~np.isnan(a)]
    b = np.asarray(tp_ref, dtype=float)
    if a.size == 0 or b.size == 0:
        return np.nan
    d = np.abs(a[:, None] - b[None, :])
    return float(max(d.min(axis=1).max(), d.min(axis=0).max()))


def excess_risk(tp_idx, ref_fit, tp_ref, ref_types):
    """Excess reference risk at estimated turning points (order-matched).

    For a minimum (type -1): f_ref(tau_hat) - f_ref(tau_ref) >= 0; for a maximum the
    sign is flipped. f_ref is the reference piecewise-monotone fit, interpolated at
    fractional indices. tp_idx (R, k) -> (R, k)."""
    x = np.arange(len(ref_fit))
    tp_idx = np.atleast_2d(np.asarray(tp_idx, dtype=float))
    f_hat = np.interp(tp_idx, x, ref_fit)
    f_ref = np.interp(np.asarray(tp_ref, dtype=float), x, ref_fit)
    return -np.asarray(ref_types)[None, :] * (f_hat - f_ref[None, :])


def describe(x) -> dict:
    x = np.asarray(x, dtype=float).ravel()
    x = x[~np.isnan(x)]
    if x.size == 0:
        return {"count": 0}
    q = np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {"count": int(x.size), "mean": float(x.mean()), "sd": float(x.std(ddof=1)) if x.size > 1 else 0.0,
            "q05": float(q[0]), "q25": float(q[1]), "median": float(q[2]), "q75": float(q[3]), "q95": float(q[4])}


def tp_summary(tp_hat, K_hat, d0_hat, tp_ref, d0_ref, step, ref_fit=None, ref_types=None) -> dict:
    """Turning-point metrics for one selector across repetitions."""
    ok, e = matched_tp_errors(tp_hat, K_hat, d0_hat, tp_ref, d0_ref)
    out = {"n_matched": int(ok.sum()),
           "abs_err_idx": describe(np.abs(e)),
           "abs_err_lambda": describe(np.abs(e) * step),
           "per_tp_abs_err_idx": [describe(np.abs(e[:, j])) for j in range(e.shape[1])]}
    if len(tp_ref):
        H = np.array([hausdorff(r, tp_ref) for r in np.asarray(tp_hat)])
        out["hausdorff_idx_all"] = describe(H)
        if ref_fit is not None and ok.any():
            ex = excess_risk(np.asarray(tp_hat, dtype=float)[ok][:, : len(tp_ref)], ref_fit, tp_ref, ref_types)
            out["excess_risk"] = describe(ex)
    return out
