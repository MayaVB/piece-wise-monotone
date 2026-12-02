"""The shared evaluator must reproduce the standalone selectors exactly; metric sanity checks."""
import _runner  # noqa: F401
import numpy as np

from pwm.evaluate import EvalSpec, evaluate_sample
from pwm.metrics import excess_risk, hausdorff, k_summary, matched_tp_errors
from pwm.segmentation import segment


def _sample(seed=0, n=300, m=80):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, m)
    R = 0.3 + 0.25 * (x - 0.45) ** 2 * 4
    return (rng.uniform(size=(n, 1)) < R[None, :]).astype(float) * 0.7 + 0.3 * rng.uniform(size=(n, m)) * R


def test_evaluator_matches_segment_api():
    for seed in range(4):
        L = _sample(seed)
        spec = EvalSpec(B=300, betas=(0.05, 0.1), cv_V=(10,))
        r = evaluate_sample(L, spec, np.random.default_rng(seed), K_oracle=2)
        names = spec.settings
        for sel, key in (("osc", "osc_b0.1"), ("band", "band_b0.1")):
            ref = segment(L, selectors=(sel,), rng=seed, params={sel: {"B": 300, "beta": 0.1}})[sel]
            assert r["K"][names.index(key)] == ref.K, (sel, r["K"][names.index(key)], ref.K)
            if sel == "osc":
                assert abs(r["hw_osc"][1] - ref.info["osc_delta"] / 2) < 1e-12
        ref = segment(L, selectors=("bic", "sign", "hoeffding"), rng=0)
        assert r["K"][names.index("bic")] == ref["bic"].K
        assert r["K"][names.index("sign")] == ref["sign"].K
        assert r["K"][names.index("hoeff_b0.1")] == ref["hoeffding"].K


def test_metrics():
    s = k_summary([2, 2, 1, 3], 2)
    assert s["p_exact"] == 0.5 and s["p_under"] == 0.25 and s["abs_err_mean"] == 0.5
    tp = np.array([[10, np.nan], [12, np.nan], [5, 20]], dtype=float)
    ok, e = matched_tp_errors(tp, [2, 2, 3], [-1, 1, -1], [11.0], -1)
    assert ok.tolist() == [True, False, False] and e.ravel().tolist() == [-1.0]
    assert hausdorff([5, 20], [11]) == 9.0
    fit = np.array([3, 2, 1, 1, 2, 3], dtype=float)
    ex = excess_risk([[0.0], [2.5]], fit, [2.5], [-1])
    assert np.allclose(ex.ravel(), [2.0, 0.0])


if __name__ == "__main__":
    _runner.run(globals())
