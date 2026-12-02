"""Complexity selectors: choose the number K of monotone regions.

All selectors share one ``MonotonePath`` (exact K-piece L2 fits). Turning-point
locations and directions are always taken from the L2 fit at the selected K.

Selectors
---------
band       min #pieces inside a simultaneous (studentized sup-norm) bootstrap band
osc        min #pieces inside Rhat +- delta/2, delta = bootstrap quantile of the noise
           oscillation (max - min); same guarantee, never wider than a sup band
hoeffding  same, with a finite-sample-valid Hoeffding/union-bound band
cv         image-level V-fold CV of held-out curve-fitting error, 1-SE rule on
           paired (per-fold) differences
penalty    argmin S(K) + eta*K for a fixed eta (diagnostic / sensitivity)
bic        naive BIC assuming iid noise (baseline; expected to overfit)
sign       naive count of sign changes of finite differences (baseline)
"""
from __future__ import annotations

import numpy as np

from .bands import bootstrap_band, hoeffding_band, min_pieces_in_band, oscillation_band, straightened_curve
from .dp import MonotonePath
from .result import Segmentation

DEFAULTS = {
    "K_max": 15,
    "band": {"beta": 0.1, "B": 1000, "studentize": True, "scheme": "efron", "s_floor": 1e-3},
    "osc": {"beta": 0.1, "B": 1000, "scheme": "efron"},
    "hoeffding": {"beta": 0.1},
    "cv": {"V": 10, "repeats": 1, "one_se": True},
    "penalty": {"eta": 1e-6},
}


# ---------------------------------------------------------------------------
def select_band(L, path: MonotonePath, rng=None, beta=0.1, B=1000, studentize=True,
                scheme="efron", s_floor=1e-3, keep_band=False):
    band = bootstrap_band(L, beta=beta, B=B, studentize=studentize, scheme=scheme, rng=rng, s_floor=s_floor)
    K, segs = min_pieces_in_band(band.lower, band.upper)
    info = {"band_c": band.info["c"], "band_kind": band.kind, "band_mean_halfwidth": float(band.halfwidth.mean()),
            "band_segments": segs}
    if keep_band:
        info["band"] = band
        info["straightened"] = straightened_curve(band.center, band.lower, band.upper, segs)
    return K, info


def select_osc(L, path: MonotonePath, rng=None, beta=0.1, B=1000, scheme="efron", keep_band=False):
    band = oscillation_band(L, beta=beta, B=B, scheme=scheme, rng=rng)
    K, segs = min_pieces_in_band(band.lower, band.upper)
    info = {"osc_delta": band.info["delta"], "band_mean_halfwidth": float(band.halfwidth[0]),
            "band_segments": segs}
    if keep_band:
        info["band"] = band
        info["straightened"] = straightened_curve(band.center, band.lower, band.upper, segs)
    return K, info


def select_hoeffding(L, path: MonotonePath, beta=0.1, keep_band=False):
    band = hoeffding_band(L, beta=beta)
    K, segs = min_pieces_in_band(band.lower, band.upper)
    info = {"band_halfwidth": float(band.halfwidth[0]), "band_segments": segs}
    if keep_band:
        info["band"] = band
        info["straightened"] = straightened_curve(band.center, band.lower, band.upper, segs)
    return K, info


def cv_errors(L, K_max=15, V=10, repeats=1, rng=None):
    """Held-out curve-fitting error e[r*V+v, K-1] = mean_j (Rhat_test - f_K^train)^2."""
    rng = np.random.default_rng(rng)
    L = np.asarray(L, dtype=np.float64)
    n, m = L.shape
    K_max = min(K_max, m)
    errs = np.empty((repeats * V, K_max))
    tot = L.sum(axis=0)
    row = 0
    for _ in range(repeats):
        folds = np.array_split(rng.permutation(n), V)
        for f in folds:
            s_test = L[f].sum(axis=0)
            test = s_test / len(f)
            train = (tot - s_test) / (n - len(f))
            p = MonotonePath(train, K_max=K_max)
            for K in range(1, K_max + 1):
                errs[row, K - 1] = np.mean((test - p.fit(K)[1]) ** 2)
            row += 1
    return errs


def select_cv(L, path: MonotonePath, rng=None, V=10, repeats=1, one_se=True):
    errs = cv_errors(L, K_max=path.K_max, V=V, repeats=repeats, rng=rng)
    return cv_choice(errs, one_se=one_se)


def cv_choice(errs, one_se=True):
    """K from a (folds, K_max) held-out error table: argmin, or smallest K within 1 paired SE."""
    mean = errs.mean(axis=0)
    K_min = int(np.argmin(mean)) + 1
    # paired SE of e(K) - e(K_min): the fold noise term ||Rhat_test - R||^2 is
    # common to all K within a fold and cancels in the difference.
    diff = errs - errs[:, [K_min - 1]]
    se = diff.std(axis=0, ddof=1) / np.sqrt(errs.shape[0])
    K = K_min
    if one_se:
        ok = np.where(mean <= mean[K_min - 1] + se)[0]
        K = int(ok.min()) + 1
    return K, {"cv_mean": mean, "cv_se_paired": se, "cv_K_min": K_min}


def select_penalty(path: MonotonePath, eta=1e-6):
    return int(path.K_for_eta(eta)[0]), {"eta": eta}


def select_bic(path: MonotonePath):
    """Naive BIC: iid Gaussian noise with sigma from the MAD of first differences."""
    y = path.y
    dy = np.diff(y)
    sigma = 1.4826 * np.median(np.abs(dy - np.median(dy))) / np.sqrt(2.0)
    sigma = max(sigma, 1e-12)
    m = path.m
    crit = np.array([path.sse[K - 1] / sigma**2 + (path.n_blocks(K) + K - 1) * np.log(m)
                     for K in range(1, path.K_max + 1)])
    return int(np.argmin(crit)) + 1, {"bic": crit, "sigma_mad": sigma}


def select_sign(path: MonotonePath):
    dy = np.diff(path.y)
    sg = np.sign(dy[dy != 0])
    return int(1 + np.sum(sg[1:] != sg[:-1])), {}


# ---------------------------------------------------------------------------
def segment(L=None, curve=None, selectors=("band",), grid=None, K_max=15, rng=None,
            params=None, path=None, keep_band=False) -> dict:
    """Run one or more selectors on a curve sharing a single DP path.

    Parameters
    ----------
    L : (n, m) per-example losses (needed for 'band', 'hoeffding', 'cv').
    curve : (m,) empirical risk curve; defaults to L.mean(0).
    selectors : iterable of selector names.
    params : dict overriding DEFAULTS per selector, e.g. {"band": {"beta": .05}}.

    Returns
    -------
    dict selector -> Segmentation (the 'sign' selector returns a Segmentation
    whose K is the naive count; its fit is the L2 fit at min(K, K_max)).
    """
    rng = np.random.default_rng(rng)
    p = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    for k, v in (params or {}).items():
        if isinstance(v, dict):
            p.setdefault(k, {}).update(v)
        else:
            p[k] = v
    if curve is None:
        curve = np.asarray(L, dtype=np.float64).mean(axis=0)
    if path is None:
        path = MonotonePath(curve, K_max=p["K_max"] if K_max is None else K_max)

    out = {}
    for name in selectors:
        if name == "band":
            K, info = select_band(L, path, rng=rng, keep_band=keep_band, **p["band"])
        elif name == "osc":
            K, info = select_osc(L, path, rng=rng, keep_band=keep_band, **p["osc"])
        elif name == "hoeffding":
            K, info = select_hoeffding(L, path, keep_band=keep_band, **p["hoeffding"])
        elif name == "cv":
            K, info = select_cv(L, path, rng=rng, **p["cv"])
        elif name == "penalty":
            K, info = select_penalty(path, **p["penalty"])
        elif name == "bic":
            K, info = select_bic(path)
        elif name == "sign":
            K, info = select_sign(path)
        else:
            raise ValueError(f"unknown selector {name}")
        K_fit = int(min(K, path.K_max))
        info["K_raw"] = int(K)
        seg = path.segmentation(K_fit, selector=name, grid=grid, info=info)
        seg.K = int(K)
        out[name] = seg
    return out
