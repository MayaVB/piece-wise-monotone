"""Synthetic generators: bounded losses, exact mean, correct grid truth."""
import _runner  # noqa: F401
import numpy as np

from pwm.synthetic import TabulatedCurve, generate, grid_truth, make_curve


def test_curve_structure():
    for K in (1, 2, 3, 4, 6):
        c = make_curve(K, amplitude=0.03, level=0.35)
        x = np.linspace(0, 1, 200)
        t = grid_truth(c, x)
        assert t["K_grid"] == K and t["knots_exact"]
        assert np.allclose(c.amplitudes, 0.03)
        assert abs(0.5 * (t["R"].max() + t["R"].min()) - 0.35) < 1e-3
        if K > 1:
            assert t["types"][0] == -1  # starts decreasing -> first turning point is a minimum
    # a short piece between two grid points still shows up as a jump on the grid ...
    c = make_curve(3, amplitude=0.02, short_frac=0.01)
    assert grid_truth(c, np.linspace(0, 1, 24))["K_grid"] == 3
    # ... it vanishes only if the neighbours fall more than its rise within one grid step
    c = make_curve(3, amplitudes=[0.2, 0.005, 0.2], short_frac=0.01)
    assert grid_truth(c, np.linspace(0, 1, 800))["K_grid"] == 3
    assert grid_truth(c, np.linspace(0, 1, 24))["K_grid"] < 3


def test_generators_bounded_and_unbiased():
    rng = np.random.default_rng(0)
    x = np.linspace(0, 1, 120)
    curves = [make_curve(4, amplitude=0.05, level=0.4), make_curve(3, amplitude=0.04, shape="cosine"),
              TabulatedCurve(0.4 + 0.05 * np.cos(np.linspace(0, 6, 50)))]
    for c in curves:
        R = c(x)
        for kind, kw in (("copula", {"rho": 0.6, "ell": 0.05}), ("copula", {"rho": 1.0, "ell": np.inf}),
                         ("step", {"J": 3, "M": 4, "s": 0.05})):
            L = generate(kind, c, 40000, x, rng, **kw)
            assert L.min() >= -1e-12 and L.max() <= 1 + 1e-12, kind
            se = L.std(axis=0).max() / np.sqrt(len(L))
            assert np.max(np.abs(L.mean(0) - R)) < 5 * se + 2e-4, (kind, np.max(np.abs(L.mean(0) - R)), se)


if __name__ == "__main__":
    _runner.run(globals())
