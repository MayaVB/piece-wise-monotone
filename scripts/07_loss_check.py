"""E7: is the COCO risk curve piecewise monotone (with small K), and under which loss?

Uses only the saved per-image loss components (miss = 1 - recall, size = |C|), so any
loss L = (1-gamma) miss + gamma * min((size-K0)_+/tau, 1) is a recombination.

A. Component checks: miss_i(lambda) non-increasing and size_i(lambda) non-decreasing for
   every image (exact, by prefix-stable greedy matching / thresholding).
B. Paper loss (gamma=.35, K0=3, tau=5): number of monotone pieces of each image's own loss
   curve, and a band-free sample-split test of non-monotonicity: half A locates the
   turning point and the arm ends, half B tests both arms with paired one-sided t-tests
   on per-image differences (repeated over random splits).
C. Loss sweep over (gamma, K0, tau) on the full pool: K by the osc selector (one shared
   bootstrap draw, common random numbers across losses), directions, turning point,
   smallest prominence Delta and the signal-to-band ratio Delta/h at N=4952.

Writes results/E7_loss_check/{summary.json, sweep.csv} and figures/E7/*.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pwm.coco.store import load_losses  # noqa: E402
from pwm.io import resolve, write_json  # noqa: E402
from pwm.plotting import BLUE_RAMP, INK, INK2, SERIES, apply_style, save  # noqa: E402
from pwm.segmentation import MonotonePath, min_pieces_in_band  # noqa: E402

SEED = 20261202
OUT, FIG = resolve("results/E7_loss_check"), resolve("figures/E7")
PAPER = {"gamma": 0.35, "K0": 3, "tau": 5}
GAMMAS = np.round(np.arange(0, 1.0001, 0.05), 2)
K0S = [0, 1, 2, 3, 5, 8, 12]
TAUS = [1, 2, 3, 5, 10, 20]
B, BETA = 1000, 0.1


def phi_of(size, K0, tau):
    return np.minimum(np.maximum(size - K0, 0) / tau, 1.0)


def component_checks(d):
    dm = np.diff(d.miss, axis=1)
    ds = np.diff(d.size, axis=1)
    return {"miss_largest_increase": float(dm.max()), "images_with_miss_increase": int((dm > 1e-12).any(1).sum()),
            "size_smallest_increment": int(ds.min()), "images_with_size_decrease": int((ds < 0).any(1).sum()),
            "N": int(d.N)}


def per_image_K(L):
    K = np.array([min_pieces_in_band(l, l)[0] for l in L])
    v, c = np.unique(np.minimum(K, 10), return_counts=True)
    return {"median": float(np.median(K)), "mean": float(K.mean()), "share_K1": float(np.mean(K == 1)),
            "dist_capped10": {int(a): float(b / len(K)) for a, b in zip(v, c)}}


def split_test(L, n_splits, rng):
    """Paired one-sided tests of both arms around the turning point, on the held-out half."""
    N = len(L)
    rows = []
    for _ in range(n_splits):
        perm = rng.permutation(N)
        A, Bh = perm[: N // 2], perm[N // 2:]
        RA = L[A].mean(0)
        seg = MonotonePath(RA, K_max=2).segmentation(2)
        j = int(round(seg.turning_idx[0]))
        sgn = 1 if seg.turning_type[0] == -1 else -1  # min: arms must be higher; max: lower
        left = int(np.argmax(sgn * RA[: j + 1])) if j > 0 else 0
        right = j + int(np.argmax(sgn * RA[j:]))
        out = {"j": j}
        for arm, k in (("left", left), ("right", right)):
            dlt = sgn * (L[Bh][:, k] - L[Bh][:, j])
            t = dlt.mean() / (dlt.std(ddof=1) / np.sqrt(len(dlt)))
            out[f"{arm}_effect"] = float(sgn * dlt.mean())
            out[f"{arm}_p"] = float(stats.t.sf(t, len(dlt) - 1)) if np.isfinite(t) else 1.0
        rows.append(out)
    df = pd.DataFrame(rows)
    p_max = np.maximum(df.left_p, df.right_p)
    return {"n_splits": n_splits, "p_both_arms_median": float(np.median(p_max)),
            "p_both_arms_90pct": float(np.quantile(p_max, 0.9)),
            "share_splits_p_lt_0.01": float(np.mean(p_max < 0.01)),
            "right_effect_median": float(df.right_effect.median()), "left_effect_median": float(df.left_effect.median()),
            "turning_idx_median": float(df.j.median())}


def sweep(d, rng):
    N = d.N
    W = rng.multinomial(N, np.full(N, 1.0 / N), size=B).astype(np.float64)
    mm = d.miss.mean(0)
    dev_m = W @ d.miss / N - mm
    step = float(d.grid[1] - d.grid[0])
    rows = []
    for K0 in K0S:
        for tau in TAUS:
            ph = phi_of(d.size, K0, tau)
            pm = ph.mean(0)
            dev_p = W @ ph / N - pm
            for g in GAMMAS:
                R = (1 - g) * mm + g * pm
                dev = (1 - g) * dev_m + g * dev_p
                h = float(np.quantile(dev.max(1) - dev.min(1), 1 - BETA)) / 2
                K = min_pieces_in_band(R - h, R + h)[0]
                seg = MonotonePath(R, K_max=8).segmentation(min(K, 8), grid=d.grid)
                prom = float(seg.prominences.min()) if K > 1 else np.nan
                rows.append({"K0": K0, "tau": tau, "gamma": float(g), "K_osc": int(K), "h_osc": h,
                             "directions": "".join("↓" if x < 0 else "↑" for x in seg.directions),
                             "turning_lambda": ";".join(f"{x:.3f}" for x in seg.turning_lambda),
                             "amplitudes": ";".join(f"{a:.4f}" for a in seg.segment_amplitudes),
                             "prominence": prom, "signal_to_band": prom / h if K > 1 else np.nan,
                             "R_range": float(R.max() - R.min()), "grid_step": step})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- figure
def figure(d_by_grid, sw):
    cmap = ListedColormap(["#f7f7f5", BLUE_RAMP[4], BLUE_RAMP[8], BLUE_RAMP[12]])
    fig, axes = plt.subplots(2, 3, figsize=(8.0, 7.4), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    for r, g in enumerate(("paper", "full")):
        d = d_by_grid[g]
        ax = axes[r, 0]
        phi = phi_of(d.size, PAPER["K0"], PAPER["tau"]).mean(0)
        gs = [0.0, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0]
        cols = [BLUE_RAMP[i] for i in np.linspace(3, 12, len(gs)).round().astype(int)]
        for gm, col in zip(gs, cols):
            R = (1 - gm) * d.miss.mean(0) + gm * phi
            row = sw[(sw.grid == g) & (sw.K0 == 3) & (sw.tau == 5) & np.isclose(sw.gamma, gm)].iloc[0]
            paper = np.isclose(gm, 0.35)
            ax.plot(d.grid, R, color=INK if paper else col, lw=2.0 if paper else 1.3, zorder=3 if paper else 2,
                    label=f"γ={gm:g}: K={row.K_osc} {row.directions}" + ("  (paper)" if paper else ""))
        ax.set_xlabel("λ")
        ax.set_ylabel("reference risk (N=4952)")
        ax.set_title(f"({'ad'[r]}) {g} grid, K0=3, τ=5", fontsize=9)
        ax.legend(fontsize=6.2, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
        for c, (yname, yvals, fixed) in enumerate((("K0", K0S, ("tau", 5)), ("tau", TAUS, ("K0", 3)))):
            ax = axes[r, c + 1]
            s = sw[(sw.grid == g) & (sw[fixed[0]] == fixed[1])]
            Kp = s.pivot_table(index=yname, columns="gamma", values="K_osc").reindex(yvals)
            Sp = s.pivot_table(index=yname, columns="gamma", values="signal_to_band", dropna=False).reindex(
                index=yvals, columns=Kp.columns)
            ax.imshow(np.minimum(Kp.values, 4) - 1, cmap=cmap, vmin=0, vmax=3, aspect="auto", origin="lower")
            for (a, b), k in np.ndenumerate(Kp.values):
                sb = Sp.values[a, b]
                every_other = round(Kp.columns[b] * 100) % 10 == 0  # label gamma = 0, 0.1, 0.2, ... only
                txt = f"{sb:.0f}" if k > 1 and np.isfinite(sb) and every_other else ""
                ax.text(b, a, txt, ha="center", va="center", fontsize=5.2, color="white" if k >= 3 else INK)
            xt = [i for i, gm in enumerate(Kp.columns) if np.isclose(gm * 10, round(gm * 10)) and round(gm * 10) % 2 == 0]
            ax.set_xticks(xt)
            ax.set_xticklabels([f"{Kp.columns[i]:g}" for i in xt], fontsize=7)
            ax.set_yticks(range(len(yvals)))
            ax.set_yticklabels([str(v) for v in yvals], fontsize=7)
            ax.set_xlabel("γ (weight of the size penalty)")
            ax.set_ylabel(yname)
            ax.grid(False)
            pi = list(Kp.columns).index(0.35)
            pj = yvals.index(PAPER[yname])
            ax.add_patch(plt.Rectangle((pi - 0.5, pj - 0.5), 1, 1, fill=False, ec=SERIES[1], lw=1.6))
            ax.set_title(f"({'bcef'[2 * r + c]}) {g}: K by osc, {fixed[0]}={fixed[1]}", fontsize=9)
    for k, col in zip(range(1, 5), cmap.colors):
        axes[0, 2].bar([0], [0], color=col, label=f"K={k}" if k < 4 else "K≥4")
    axes[0, 2].legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(1.01, 1.0), title="K (osc)", title_fontsize=7)
    fig.text(0.01, 0.005, "Heatmap numbers (every 0.1 in γ): smallest prominence / osc half-width (Δ/h) at N=4952; "
             "recovery needs Δ/h ≳ 2–4, and h ∝ 1/√n. Orange box: the paper's loss (γ=0.35, K0=3, τ=5).",
             fontsize=6.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, FIG / "loss_sweep")


def main():
    apply_style()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    summary, sweeps, data = {"seed": SEED, "B": B, "beta": BETA, "paper_loss": PAPER}, [], {}
    for g in ("paper", "full"):
        for match in ("class_aware", "class_agnostic"):
            d = load_losses(g, match, "full")
            L = (1 - PAPER["gamma"]) * d.miss + PAPER["gamma"] * phi_of(d.size, PAPER["K0"], PAPER["tau"])
            key = f"{g}/{match}"
            summary[key] = {"components": component_checks(d), "per_image_K_paper_loss": per_image_K(L),
                            "split_test_paper_loss": split_test(L, 200, np.random.default_rng(SEED))}
            print(key, summary[key], flush=True)
            if match == "class_aware":
                data[g] = d
                s = sweep(d, np.random.default_rng(SEED))
                s.insert(0, "grid", g)
                sweeps.append(s)
    sw = pd.concat(sweeps, ignore_index=True)
    sw.to_csv(OUT / "sweep.csv", index=False)
    for g in ("paper", "full"):
        s = sw[sw.grid == g]
        summary[f"sweep_{g}"] = {
            "K_counts": {int(k): int(v) for k, v in s.K_osc.value_counts().sort_index().items()},
            "gamma0_K": sorted(set(s[s.gamma == 0].K_osc)), "gamma1_K": sorted(set(s[s.gamma == 1].K_osc)),
            "share_K2_at_paper_K0_tau": float((s[(s.K0 == 3) & (s.tau == 5)].K_osc == 2).mean()),
            "configs_K_ge3": s[s.K_osc >= 3][["K0", "tau", "gamma", "K_osc", "directions", "turning_lambda",
                                              "amplitudes", "signal_to_band"]].to_dict("records"),
        }
    write_json(OUT / "summary.json", summary)
    figure(data, sw)
    print("done", flush=True)


if __name__ == "__main__":
    main()
