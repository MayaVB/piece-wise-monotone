"""Run every complexity selector (and its sensitivity variants) on one sample.

Shared by the COCO subsampling experiment (E3/E4) and the synthetic experiment
(E5) so that both are evaluated by literally the same code. All selectors see
the same sample (paired comparison); the band-type selectors at all levels beta
share ONE bootstrap draw of the noise process.

Setting names
-------------
osc_b{beta}    oscillation band at level 1-beta          (primary: osc_b0.1)
band_b{beta}   studentized sup-norm bootstrap band
hoeff_b{beta}  Hoeffding + union-bound band (finite-sample valid)
cv{V}_1se      image-level V-fold CV, 1-SE rule           (comparator: cv10_1se)
cv{V}_min      image-level V-fold CV, argmin
bic            naive iid BIC (baseline)
sign           sign-change count of finite differences (baseline)
plus K(eta) for a whole grid of fixed penalties (diagnostic only).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .segmentation import MonotonePath, bootstrap_deviations, cv_choice, cv_errors, min_pieces_in_band
from .segmentation.selectors import select_bic, select_sign

PRIMARY = {"osc": "osc_b0.1", "band": "band_b0.1", "cv": "cv10_1se", "bic": "bic",
           "hoeffding": "hoeff_b0.1", "sign": "sign"}


def _bname(prefix, b):
    return f"{prefix}_b{b:g}"


@dataclass
class EvalSpec:
    K_max: int = 15
    B: int = 1000
    scheme: str = "efron"
    betas: tuple = (0.01, 0.05, 0.1, 0.2, 0.3, 0.5)
    cv_V: tuple = (5, 10, 20)
    s_floor: float = 1e-3
    eta: dict = field(default_factory=lambda: {"log10_lo": -9, "log10_hi": -2, "num": 141})
    tp_settings: tuple = ("osc_b0.1", "band_b0.1", "cv10_1se", "bic", "hoeff_b0.1")
    loss_range: tuple = (0.0, 1.0)

    @classmethod
    def from_dict(cls, d):
        d = dict(d or {})
        for k in ("betas", "cv_V", "tp_settings", "loss_range"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**d)

    def to_dict(self):
        return asdict(self)

    @property
    def etas(self):
        e = self.eta
        return np.logspace(e["log10_lo"], e["log10_hi"], e["num"])

    @property
    def settings(self):
        s = [_bname("osc", b) for b in self.betas] + [_bname("band", b) for b in self.betas]
        s += [_bname("hoeff", b) for b in self.betas]
        for V in self.cv_V:
            s += [f"cv{V}_1se", f"cv{V}_min"]
        return s + ["bic", "sign"]

    def check(self):
        missing = [t for t in self.tp_settings if t not in self.settings]
        if missing:
            raise ValueError(f"tp_settings not computed: {missing}")


def evaluate_sample(L, spec: EvalSpec, rng, K_oracle: int | None = None, store_curve: bool = False) -> dict:
    """Evaluate all settings on the (n, m) loss sample L. Returns a dict of small arrays.

    K         (S,)          selected K for each name in spec.settings
    tp        (T, K_max-1)  turning-point grid indices (NaN padded) of the L2 fit at the
                            selected K, for each name in spec.tp_settings
    d0        (T,)          direction of the first piece (+1 inc / -1 dec)
    tp_oracle (K_oracle-1,) turning points of the L2 fit at the oracle K (location error
                            with model selection factored out)
    K_eta     (E,)          argmin_K S(K) + eta K over spec.etas
    hw_osc, hw_band (len(betas),)  band half-widths (band: mean over grid)
    """
    L = np.asarray(L, dtype=np.float64)
    n, m = L.shape
    curve = L.mean(axis=0)
    path = MonotonePath(curve, K_max=spec.K_max)
    Kmx = path.K_max
    K = {}

    # band-type selectors: one bootstrap draw, all levels
    _, dev = bootstrap_deviations(L, B=spec.B, scheme=spec.scheme, rng=rng)
    osc = dev.max(axis=1) - dev.min(axis=1)
    s_eff = np.maximum(L.std(axis=0, ddof=1), spec.s_floor)
    T = (np.abs(dev) / s_eff).max(axis=1)
    lo_r, hi_r = spec.loss_range
    hw_osc, hw_band, hw_hoeff = [], [], []
    for b in spec.betas:
        d = float(np.quantile(osc, 1.0 - b)) / 2.0
        K[_bname("osc", b)] = min_pieces_in_band(curve - d, curve + d)[0]
        h = float(np.quantile(T, 1.0 - b)) * s_eff
        K[_bname("band", b)] = min_pieces_in_band(curve - h, curve + h)[0]
        hh = (hi_r - lo_r) * np.sqrt(np.log(2.0 * m / b) / (2.0 * n))
        K[_bname("hoeff", b)] = min_pieces_in_band(curve - hh, curve + hh)[0]
        hw_osc.append(d)
        hw_band.append(float(h.mean()))
        hw_hoeff.append(hh)

    for V in spec.cv_V:
        errs = cv_errors(L, K_max=Kmx, V=V, repeats=1, rng=rng)
        K[f"cv{V}_1se"] = cv_choice(errs, one_se=True)[0]
        K[f"cv{V}_min"] = cv_choice(errs, one_se=False)[0]
    K["bic"] = select_bic(path)[0]
    K["sign"] = select_sign(path)[0]

    tp = np.full((len(spec.tp_settings), max(spec.K_max - 1, 1)), np.nan, dtype=np.float32)
    d0 = np.zeros(len(spec.tp_settings), dtype=np.int8)
    for t, name in enumerate(spec.tp_settings):
        seg = path.segmentation(int(min(K[name], Kmx)))
        tp[t, : seg.K - 1] = seg.turning_idx
        d0[t] = seg.directions[0]

    out = {
        "K": np.array([K[s] for s in spec.settings], dtype=np.int16),
        "tp": tp,
        "d0": d0,
        "K_eta": path.K_for_eta(spec.etas).astype(np.int8),
        "hw_osc": np.array(hw_osc, dtype=np.float32),
        "hw_band": np.array(hw_band, dtype=np.float32),
        "hw_hoeff": np.array(hw_hoeff, dtype=np.float32),
    }
    if K_oracle is not None and K_oracle >= 1:
        seg = path.segmentation(int(min(K_oracle, Kmx)))
        out["tp_oracle"] = np.asarray(seg.turning_idx, dtype=np.float32)
        out["d0_oracle"] = np.int8(seg.directions[0])
    if store_curve:
        out["curve"] = curve.astype(np.float32)
    return out


def stack_results(results: list[dict]) -> dict:
    """Stack a list of evaluate_sample dicts along a new leading axis (keys present in all)."""
    keys = set(results[0])
    for r in results[1:]:
        keys &= set(r)
    return {k: np.stack([np.asarray(r[k]) for r in results]) for k in sorted(keys)}
