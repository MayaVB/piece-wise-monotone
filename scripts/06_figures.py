"""E6: final figures (spec section 10 + identifiability analysis) and summary tables.

Reads only saved results (E2 reference, E3 subsampling cells, E5 synthetic):
figures/final/fig01..fig13 (.pdf + .png), results/E6_summary/{summary_tables.md, summary.json}.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pwm.io import load_arrays, read_json, resolve, write_json  # noqa: E402
from pwm.metrics import excess_risk  # noqa: E402
from pwm.plotting import BLUE_RAMP, INK, INK2, MUTED, SERIES, apply_style, save  # noqa: E402
from pwm.segmentation import MonotonePath, min_pieces_in_band, straightened_curve  # noqa: E402

E2, E3, E5 = resolve("results/E2_reference"), resolve("results/E3_subsample"), resolve("results/E5_synthetic")
FIG, OUT = resolve("figures/final"), resolve("results/E6_summary")
SEL = [("osc_b0.1", "osc (oscillation band)", SERIES[0]), ("band_b0.1", "band (studentized sup)", SERIES[1]),
       ("cv10_1se", "10-fold CV, 1-SE", SERIES[2]), ("bic", "naive BIC", SERIES[3]),
       ("hoeff_b0.1", "Hoeffding band", SERIES[4]), ("sign", "sign changes", SERIES[5])]
SC = {k: c for k, _, c in SEL}
SL = {k: lab for k, lab, _ in SEL}
GL = {"paper": "paper grid, λ∈[0.02, 0.75]", "full": "full grid, λ∈[0, 1]"}
NS = [100, 200, 500, 1000, 2000]
CMAP = ListedColormap(["#f7f7f5"] + BLUE_RAMP)


def ramp(k, lo=3):
    idx = np.linspace(lo, len(BLUE_RAMP) - 1, k).round().astype(int)
    return [BLUE_RAMP[i] for i in idx]


def cell(kind, grid, n):
    p = E3 / "cells" / f"{kind}_{grid}_n{n}.npz"
    a = load_arrays(p)
    a["meta"] = read_json(str(p) + ".json")["meta"]
    return a


def wilson(p, n, z=1.96):
    p, n = np.asarray(p, float), np.asarray(n, float)
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def logn_axis(ax, ns, fs=7.5):
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns], fontsize=fs)
    ax.minorticks_off()
    ax.set_xlabel("calibration size n")


def crossing(ns, ps, thr):
    """Smallest n (log-linear interpolation) at which P first reaches thr."""
    ns, ps = np.asarray(ns, float), np.asarray(ps, float)
    if ps[0] >= thr:
        return f"≤{int(ns[0])}"
    for i in range(1, len(ns)):
        if ps[i] >= thr:
            t = (thr - ps[i - 1]) / max(ps[i] - ps[i - 1], 1e-12)
            return f"{int(round(np.exp(np.log(ns[i - 1]) + t * (np.log(ns[i]) - np.log(ns[i - 1])))))}"
    return f">{int(ns[-1])}"


# ============================================================================ COCO
def fig01_reference():
    for g in ("paper", "full"):
        src = resolve("figures/E2") / f"fig1_reference_{g}_class_aware"
        for ext in ("pdf", "png"):
            shutil.copy(src.with_suffix("." + ext), FIG / f"fig01_reference_{g}.{ext}")


def fig02_examples():
    ns = [100, 500, 2000]
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.8))
    for r, g in enumerate(("paper", "full")):
        lims = []
        for c, n in enumerate(ns):
            ax = axes[r, c]
            C = cell("main", g, n)
            grid, meta = C["grid"], C["meta"]
            j = meta["settings"].index("osc_b0.1")
            for i in range(3):
                y = C["curves"][i].astype(float)
                K = int(C["K"][i, j])
                f = MonotonePath(y, K_max=15).fit(min(K, 15))[1]
                ax.plot(grid, y, "o", ms=1.3, mew=0, color=SERIES[i], alpha=0.85, zorder=2)
                ax.plot(grid, f, color=SERIES[i], lw=1.2, label=f"subsample {i + 1}:  K̂={K}", zorder=3)
                lims += [y.min(), y.max()]
            ax.plot(grid, C["fit_ref"], color=INK, lw=1.4, ls=(0, (4, 2)), label=f"reference fit (K_ref={meta['K_ref']})",
                    zorder=4)
            ax.set_title(f"({'abcdef'[3 * r + c]}) {g} grid, n={n}", fontsize=9)
            ax.legend(fontsize=6.3, loc="upper right", handlelength=1.4)
            if c == 0:
                ax.set_ylabel("empirical risk $\\hat R_n(\\lambda)$")
            if r == 1:
                ax.set_xlabel("λ")
        pad = 0.05 * (max(lims) - min(lims))
        for ax in axes[r]:
            ax.set_ylim(min(lims) - pad, max(lims) + 4 * pad)
    fig.suptitle("Random COCO subsamples with their osc piecewise-monotone fits (first 3 repetitions per n)",
                 x=0.01, ha="left", fontsize=9.5, color=INK)
    fig.tight_layout()
    save(fig, FIG / "fig02_subsample_examples")


def fig03_recovery(M):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
    for ax, g in zip(axes, ("paper", "full")):
        for k, lab, col in SEL:
            p = np.array([M["main"][g][str(n)]["K"][k]["p_exact"] for n in NS])
            reps = M["main"][g]["100"]["K"][k]["reps"]
            lo, hi = wilson(p, reps)
            ax.fill_between(NS, lo, hi, color=col, alpha=0.12, lw=0)
            ax.plot(NS, p, "o-", color=col, ms=3.5, lw=1.6, label=lab)
        logn_axis(ax, NS)
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(f"({'ab'[g == 'full']}) {GL[g]}")
        zero = "band, Hoeffding, sign changes" if g == "paper" else "Hoeffding, sign changes"
        ax.text(105, 0.035, f"{zero}: 0 at every n", fontsize=6.8, color=INK2, va="bottom")
    axes[0].set_ylabel("$P(\\hat K = K_{ref})$   ($K_{ref}=2$)")
    axes[1].legend(loc="center right", fontsize=7)
    fig.tight_layout()
    save(fig, FIG / "fig03_P_exact_vs_n")


def fig04_kerror(M):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
    for ax, g in zip(axes, ("paper", "full")):
        for k, lab, col in SEL:
            e = np.array([M["main"][g][str(n)]["K"][k]["abs_err_mean"] for n in NS])
            sd = np.array([M["main"][g][str(n)]["K"][k]["abs_err_sd"] for n in NS])
            ax.errorbar(NS, e, yerr=sd / np.sqrt(500), fmt="o-", color=col, ms=3.5, lw=1.6, capsize=0, label=lab)
        logn_axis(ax, NS)
        ax.set_yscale("symlog", linthresh=0.1)
        ax.set_yticks([0, 0.1, 0.3, 1, 3, 10, 30, 100])
        ax.set_yticklabels(["0", "0.1", "0.3", "1", "3", "10", "30", "100"])
        ax.set_title(f"({'ab'[g == 'full']}) {GL[g]}")
    axes[0].set_ylabel("mean $|\\hat K - K_{ref}|$")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    save(fig, FIG / "fig04_abs_K_error_vs_n")

    # distribution of K_hat (structural stability) and |K_hat - K_ref| histogram
    cats = [("$\\hat K < K_{ref}$ (merged)", SERIES[1]), ("$\\hat K = K_{ref}$", SERIES[0]),
            ("$K_{ref}+1 \\leq \\hat K \\leq K_{ref}+2$", SERIES[3]), ("$\\hat K > K_{ref}+2$", SERIES[7])]
    sels = ["osc_b0.1", "band_b0.1", "cv10_1se", "bic"]
    fig, axes = plt.subplots(2, 4, figsize=(7.6, 4.4), sharey=True)
    for r, g in enumerate(("paper", "full")):
        for c, k in enumerate(sels):
            ax = axes[r, c]
            x = np.arange(len(NS))
            bottom = np.zeros(len(NS))
            for q, (lab, col) in enumerate(cats):
                v = []
                for n in NS:
                    d = {int(a): b for a, b in M["main"][g][str(n)]["K"][k]["dist"].items()}
                    Kr = 2
                    v.append(sum(p for kk, p in d.items() if
                                 [kk < Kr, kk == Kr, Kr < kk <= Kr + 2, kk > Kr + 2][q]))
                ax.bar(x, v, bottom=bottom, color=col, width=0.78, edgecolor="white", lw=0.8,
                       label=lab if (r == 0 and c == 0) else None)
                bottom += np.array(v)
            ax.set_xticks(x)
            ax.set_xticklabels([str(n) for n in NS], fontsize=7)
            ax.grid(axis="x", visible=False)
            ax.set_title(f"{SL[k].split(' (')[0]} — {g}", fontsize=8.5)
            if r == 1:
                ax.set_xlabel("n")
        axes[r, 0].set_ylabel("share of repetitions")
    fig.legend(loc="lower center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, FIG / "fig04b_K_distribution")


def _tp_arrays(g, n):
    C = cell("main", g, n)
    meta = C["meta"]
    grid = C["grid"]
    step = float(grid[1] - grid[0])
    j, t = meta["settings"].index("osc_b0.1"), meta["tp_settings"].index("osc_b0.1")
    tp_ref, k = np.array(meta["tp_ref"]), meta["K_ref"] - 1
    ok = (C["K"][:, j] == meta["K_ref"]) & (C["d0"][:, t] == meta["d0_ref"])
    tp = C["tp"][ok, t, :k].astype(float)
    return {"sel": np.abs(tp - tp_ref).ravel() * step,
            "oracle": np.abs(C["tp_oracle"].astype(float) - tp_ref).ravel() * step,
            "disjoint": np.abs(tp - C["tp_comp"][ok]).ravel() * step,
            "excess": excess_risk(tp, C["fit_ref"], tp_ref, np.array(meta["ref_types"])).ravel(),
            "excess_oracle": excess_risk(C["tp_oracle"].astype(float), C["fit_ref"], tp_ref,
                                         np.array(meta["ref_types"])).ravel(),
            "step": step, "n_ok": int(ok.sum())}


def fig05_tp(M):
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.3))
    series = [("sel", "osc, given $\\hat K=K_{ref}$", SERIES[0], -0.06),
              ("oracle", "fit at $K_{ref}$ (oracle K)", SERIES[2], 0.0),
              ("disjoint", "osc vs disjoint-half reference", SERIES[1], 0.06)]
    summ = {}
    for ax, g in zip(axes[:2], ("paper", "full")):
        for key, lab, col, off in series:
            med, q1, q3 = [], [], []
            for n in NS:
                a = _tp_arrays(g, n)
                v = a[key]
                med.append(np.median(v) if v.size else np.nan)
                q1.append(np.quantile(v, 0.25) if v.size else np.nan)
                q3.append(np.quantile(v, 0.75) if v.size else np.nan)
                summ.setdefault(g, {}).setdefault(key, {})[n] = (float(med[-1]), float(np.quantile(v, 0.9)) if v.size else np.nan)
            x = np.array(NS) * np.exp(off)
            ax.errorbar(x, med, yerr=[np.array(med) - q1, np.array(q3) - med], fmt="o-", color=col, ms=3.5,
                        lw=1.4, capsize=0, elinewidth=0.9, label=lab)
        step = _tp_arrays(g, 100)["step"]
        logn_axis(ax, NS)
        ax.set_ylim(bottom=0)
        ax.set_title(f"({'ab'[g == 'full']}) {GL[g].split(',')[0]}")
        sec = ax.secondary_yaxis("right", functions=(lambda y, s=step: y / s, lambda i, s=step: i * s))
        sec.set_ylabel("grid steps", color=INK2, fontsize=8)
    axes[0].set_ylabel("$|\\hat\\tau - \\tau_{ref}|$  (λ units; median, IQR)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.36, -0.01))
    ax = axes[2]
    for g, col, mk in (("paper", SERIES[0], "o"), ("full", SERIES[6], "s")):
        med = [np.median(_tp_arrays(g, n)["excess"]) for n in NS]
        q90 = [np.quantile(_tp_arrays(g, n)["excess"], 0.9) for n in NS]
        ax.plot(NS, med, mk + "-", color=col, ms=3.5, lw=1.5, label=f"{g}: median")
        ax.plot(NS, q90, mk + ":", color=col, ms=3, lw=1.2, label=f"{g}: 90th pct")
    logn_axis(ax, NS)
    ax.set_yscale("log")
    ax.set_title("(c) excess reference risk at $\\hat\\tau$", fontsize=9)
    ax.set_ylabel("excess risk (reference fit)")
    ax.legend(fontsize=6.5, loc="lower left")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    save(fig, FIG / "fig05_turning_point_error_vs_n")
    return summ


def fig07_sensitivity(M, syn):
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 6.0))
    e = M["main"]["paper"]["100"]["meta"]["spec"]["eta"]
    etas = np.logspace(e["log10_lo"], e["log10_hi"], e["num"])
    for ax, g in zip(axes[0], ("paper", "full")):
        for n, col in zip(NS, ramp(len(NS))):
            ax.plot(etas, M["main"][g][str(n)]["K_eta_p_exact"], color=col, lw=1.6, label=f"n={n}")
        ax.set_xscale("log")
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("fixed penalty η  (on normalized S(K))")
        ax.set_title(f"({'ab'[g == 'full']}) COCO {g} grid: $P(\\hat K(\\eta) = K_{{ref}})$")
    axes[0, 0].set_ylabel("$P(\\hat K(\\eta) = K_{ref})$")
    axes[0, 1].legend(fontsize=7, loc="center right")

    # (c) eta windows: interval of eta with P >= 0.8, for COCO and synthetic settings
    ax = axes[1, 0]
    rows = []
    for g in ("paper", "full"):
        for n in (500, 1000, 2000):
            rows.append((f"COCO {g}, n={n}", np.array(M["main"][g][str(n)]["K_eta_p_exact"]), SERIES[1]))
    raw, cells_meta, eta_syn = syn["raw"]["phase"], syn["cells"], np.array(syn["raw_meta"]["phase"]["etas"])
    for K in (1, 2, 3, 4, 6):
        for amp, n in ((0.02, 1000), (0.02, 5000), (0.04, 1000)):
            ii = [i for i, cid in enumerate(raw["cell_id"]) if cells_meta[cid]["K"] == K and
                  cells_meta[cid]["amplitude"] == amp and cells_meta[cid]["n"] == n]
            if ii:
                i = ii[0]
                rows.append((f"synthetic K={K}, Δ={amp}, n={n}", (raw["K_eta"][i] == raw["K_grid"][i]).mean(0),
                             SERIES[0]))
    for r, (lab, p, col) in enumerate(rows):
        good = p >= 0.8
        if good.any():
            idx = np.where(good)[0]
            # contiguous runs
            runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
            for run in runs:
                ax.plot([eta_syn[run[0]] if col == SERIES[0] else etas[run[0]],
                         eta_syn[run[-1]] if col == SERIES[0] else etas[run[-1]]], [r, r], color=col, lw=4,
                        solid_capstyle="butt")
        else:
            ax.text(1.5e-9, r, "none ≥ 0.8", va="center", fontsize=6, color=MUTED)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=6.2)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(etas[0], etas[-1])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("η")
    ax.set_title("(c) η-windows with $P(\\hat K(\\eta)=K) \\geq 0.8$")

    # (d) band level beta for osc (COCO)
    ax = axes[1, 1]
    betas = M["main"]["paper"]["100"]["meta"]["spec"]["betas"]
    for g, ls in (("paper", "-"), ("full", "--")):
        for n, col in zip((200, 500, 1000, 2000), ramp(4, 5)):
            p = [M["main"][g][str(n)]["K"][f"osc_b{b:g}"]["p_exact"] for b in betas]
            ax.plot(betas, p, ls, color=col, lw=1.5, marker="o", ms=3,
                    label=f"n={n}" if g == "paper" else None)
    ax.plot([], [], "-", color=INK2, label="paper grid")
    ax.plot([], [], "--", color=INK2, label="full grid")
    ax.set_xscale("log")
    ax.set_xticks(betas)
    ax.set_xticklabels([f"{b:g}" for b in betas])
    ax.minorticks_off()
    ax.set_xlabel("band level β  (nominal false-split prob.)")
    ax.set_ylabel("$P(\\hat K_{osc} = K_{ref})$")
    ax.set_ylim(-0.03, 1.03)
    ax.set_title("(d) osc selector vs β (COCO)")
    ax.legend(fontsize=6.5, loc="lower right", ncol=2)
    fig.tight_layout()
    save(fig, FIG / "fig07_penalty_sensitivity")


def fig08_indistinguishable(M, df):
    fig = plt.figure(figsize=(7.6, 6.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05])
    for c, n in enumerate((500, 2000)):
        ax = fig.add_subplot(gs[0, c])
        C = cell("main", "paper", n)
        meta, grid = C["meta"], C["grid"]
        j = meta["settings"].index("osc_b0.1")
        bi = meta["spec"]["betas"].index(0.1)
        want = 1 if n == 500 else 2
        i = next((i for i in range(len(C["curves"])) if C["K"][i, j] == want), 0)
        y = C["curves"][i].astype(float)
        h = float(C["hw_osc"][i, bi])
        lo, up = y - h, y + h
        K, segs = min_pieces_in_band(lo, up)
        g = straightened_curve(y, lo, up, segs)
        ax.fill_between(grid, lo, up, color=SERIES[0], alpha=0.18, lw=0, label=f"90% oscillation band (±{h:.4f})")
        ax.plot(grid, y, "o", ms=1.4, mew=0, color=INK2, label=f"subsample curve, n={n}")
        ax.plot(grid, g, color=SERIES[2], lw=1.6, label=f"fewest-pieces curve inside band: K̂={K}")
        ax.plot(grid, C["R_ref"], color=INK, lw=1.0, ls=(0, (3, 2)), label="reference curve (N=4952)")
        ax.set_title(f"({'ab'[c]}) n={n}: " + ("turning point merged" if K == 1 else "turning point resolved")
                     + f"\n     observed rise {y[-1] - y.min():.4f} vs 2h = {2 * h:.4f}", fontsize=8.5)
        ax.set_xlabel("λ")
        ax.legend(fontsize=6.3, loc="upper right")
        if c == 0:
            ax.set_ylabel("risk")
        yl = (min(lo.min(), C["R_ref"].min()), max(up.max(), C["R_ref"].max()))
        ax.set_ylim(yl[0] - 0.005, yl[1] + 0.03)

    for c, (k, hwcol, title) in enumerate((("osc_b0.1", "hw_osc", "osc"), ("band_b0.1", "hw_band", "studentized band"))):
        ax = fig.add_subplot(gs[1, c])
        d = df[(df.setting == k) & df.prominence.notna() & (df.K_grid >= 2)].copy()
        d["x"] = d.prominence / d[hwcol]
        for Kg, col in zip((2, 3, 4, 6), SERIES[:4]):
            for gen, mk in (("copula", "o"), ("step", "^")):
                s = d[(d.K_grid == Kg) & (d.generator == gen)]
                ax.scatter(s.x, s.p_exact, s=9, marker=mk, color=col, alpha=0.55, lw=0,
                           label=f"synthetic K={Kg}" if gen == "copula" else None)
        # real COCO
        for g in ("paper", "full"):
            prom = read_json(E2 / "reference_structure.json")[f"{g}/class_aware"]["prominences"][0]
            bi = M["main"][g]["100"]["meta"]["spec"]["betas"].index(0.1)
            xs = [prom / M["main"][g][str(n)][f"{hwcol}_median"][bi] for n in NS]
            ps = [M["main"][g][str(n)]["K"][k]["p_exact"] for n in NS]
            ax.plot(xs, ps, "D-", color=INK, ms=4, lw=0.8, mfc="white" if g == "full" else INK,
                    label=f"COCO {g} grid (n=100…2000)")
        ax.axvline(2, color=INK2, lw=0.8, ls=(0, (3, 2)))
        ax.axvline(4, color=INK2, lw=0.8)
        ax.text(2, 1.06, "Δ=2h", ha="center", fontsize=7, color=INK2)
        ax.text(4, 1.06, "Δ=4h", ha="center", fontsize=7, color=INK2)
        ax.set_xscale("log")
        ax.set_xlim(0.1, 60)
        ax.set_ylim(-0.03, 1.12)
        ax.set_xlabel("prominence / band half-width   Δ / h")
        ax.set_title(f"({'cd'[c]}) {title}: recovery vs signal-to-band ratio", fontsize=8.5)
        if c == 0:
            ax.set_ylabel("$P(\\hat K = K)$")
            ax.legend(fontsize=6.3, loc="lower right", markerscale=1.3)
    fig.text(0.01, 0.005, "(c,d): every synthetic cell (copula ●, step ▲; all studies) and the real COCO subsampling "
             "results. Δ = smallest turning-point prominence;\nh = median band half-width at n. "
             "Δ > 4h: detection guaranteed when the band covers the risk; Δ < 2h: typically merged.",
             fontsize=6.3, color=INK2, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, FIG / "fig08_indistinguishability")


def fig10_grid_m(M, df):
    ab = M.get("ablation", {})
    grids = ["paper_m25", "paper_m50", "paper_m100", "paper", "paper_m400", "paper_m800", "paper_m1600"]
    ms = [25, 50, 100, 200, 400, 800, 1600]
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.9))
    for ax, n in zip(axes[:2], (500, 2000)):
        for k in ("osc_b0.1", "band_b0.1", "cv10_1se", "bic"):
            p = [ab[g][str(n)]["K"][k]["p_exact"] for g in grids]
            ax.plot(ms, p, "o-", color=SC[k], ms=3.5, lw=1.6, label=SL[k])
        ax.set_xscale("log")
        ax.set_xticks(ms)
        ax.set_xticklabels([str(m) for m in ms], fontsize=7)
        ax.minorticks_off()
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("grid size m (paper range)")
        ax.set_title(f"({'ab'[n == 2000]}) COCO, n={n}")
    axes[0].set_ylabel("$P(\\hat K = K_{ref}(m))$")
    axes[0].legend(fontsize=6.5, loc="upper right")
    ax = axes[2]
    s = df[(df.study == "short") & (df.setting == "osc_b0.1") & (df.amplitude == 0.02)]
    P = s.pivot_table(index="short_frac", columns="m", values="p_exact")
    im = ax.imshow(P.values, cmap=CMAP, vmin=0, vmax=1, aspect="auto", origin="lower")
    for (a, b), v in np.ndenumerate(P.values):
        ax.text(b, a, f"{v:.2f}", ha="center", va="center", fontsize=6, color="white" if v > 0.6 else INK)
    ax.set_xticks(range(P.shape[1]))
    ax.set_xticklabels([str(int(m)) for m in P.columns], fontsize=7)
    ax.set_yticks(range(P.shape[0]))
    ax.set_yticklabels([f"{f:g}" for f in P.index], fontsize=7)
    ax.set_xlabel("grid size m")
    ax.set_ylabel("middle-piece length (fraction)")
    ax.set_title("(c) synthetic K=3, Δ=0.02, n=1000: P(K̂=3)", fontsize=8.5)
    ax.grid(False)
    fig.tight_layout()
    save(fig, FIG / "fig10_grid_size_and_short_pieces")


# ============================================================================ synthetic
def load_syn():
    cells = read_json(E5 / "cells.json")["cells"]
    raw, raw_meta = {}, {}
    for p in sorted(E5.glob("raw_*.npz")):
        st = p.stem[4:]
        raw[st] = load_arrays(p)
        raw_meta[st] = read_json(str(p) + ".json")["meta"]
    df = pd.read_csv(E5 / "metrics.csv")
    return {"cells": cells, "raw": raw, "raw_meta": raw_meta, "df": df,
            "calib": read_json(E5 / "calibration.json")}


def fig06_confusion(syn):
    raw, cells = syn["raw"]["phase"], syn["cells"]
    settings = syn["raw_meta"]["phase"]["settings"]
    Ks = [1, 2, 3, 4, 6]
    cols = list(range(1, 9))
    fig, axes = plt.subplots(3, 3, figsize=(7.4, 7.0))
    for r, k in enumerate(("osc_b0.1", "cv10_1se", "bic")):
        j = settings.index(k)
        for c, n in enumerate((200, 1000, 5000)):
            ax = axes[r, c]
            Mx = np.zeros((len(Ks), len(cols)))
            for a, K in enumerate(Ks):
                i = [i for i, cid in enumerate(raw["cell_id"]) if cells[cid]["K"] == K and cells[cid]["n"] == n
                     and cells[cid]["amplitude"] == 0.02][0]
                Kh = np.minimum(raw["K"][i, :, j], cols[-1])
                Mx[a] = [(Kh == b).mean() for b in cols]
            ax.imshow(Mx, cmap=CMAP, vmin=0, vmax=1, aspect="auto")
            for (a, b), v in np.ndenumerate(Mx):
                if v >= 0.03:
                    ax.text(b, a, f"{v:.2f}".lstrip("0") if v < 1 else "1", ha="center", va="center", fontsize=6.3,
                            color="white" if v > 0.6 else INK)
            for a, K in enumerate(Ks):
                if K in cols:
                    ax.add_patch(plt.Rectangle((cols.index(K) - 0.5, a - 0.5), 1, 1, fill=False, ec=INK, lw=0.9))
            ax.set_xticks(range(len(cols)))
            ax.set_xticklabels([str(b) for b in cols[:-1]] + [f"≥{cols[-1]}"], fontsize=7)
            ax.set_yticks(range(len(Ks)))
            ax.set_yticklabels([str(K) for K in Ks], fontsize=7)
            ax.grid(False)
            if r == 0:
                ax.set_title(f"n={n}", fontsize=9)
            if c == 0:
                ax.set_ylabel(f"{SL[k].split(' (')[0]}\ntrue K", fontsize=8.5)
            if r == 2:
                ax.set_xlabel("estimated K̂")
    fig.suptitle("Synthetic (COCO-calibrated copula noise, m=200, every prominence Δ=0.02): "
                 "share of repetitions with K̂ given true K (diagonal boxed)", x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    save(fig, FIG / "fig06_confusion_true_vs_estimated_K")


def fig09_phase(syn):
    df = syn["df"]
    Ks = [1, 2, 3, 4, 6]
    fig, axes = plt.subplots(2, 5, figsize=(7.8, 3.9), sharey=True)
    for r, k in enumerate(("osc_b0.1", "band_b0.1")):
        for c, K in enumerate(Ks):
            ax = axes[r, c]
            s = df[(df.study == "phase") & (df.setting == k) & (df.K == K)]
            P = s.pivot_table(index="amplitude", columns="n", values="p_exact")
            ax.imshow(P.values, cmap=CMAP, vmin=0, vmax=1, aspect="auto", origin="lower")
            for (a, b), v in np.ndenumerate(P.values):
                ax.text(b, a, f"{v:.2f}".lstrip("0") if v < 1 else "1", ha="center", va="center", fontsize=5.6,
                        color="white" if v > 0.6 else INK)
            ax.set_xticks(range(P.shape[1]))
            ax.set_xticklabels([str(int(n)) for n in P.columns], fontsize=6, rotation=90)
            ax.set_yticks(range(P.shape[0]))
            ax.set_yticklabels([f"{a:g}" for a in P.index], fontsize=7)
            ax.grid(False)
            if r == 0:
                ax.set_title(f"K={K}" + (" (false splits)" if K == 1 else ""), fontsize=8.5)
            if c == 0:
                ax.set_ylabel(f"{'osc' if r == 0 else 'band'}\nprominence Δ", fontsize=8)
            if r == 1:
                ax.set_xlabel("n", fontsize=8)
    fig.suptitle("Synthetic phase diagrams: P(K̂ = K) over (Δ, n); for K=1, Δ is the total drop and "
                 "P(K̂=1) = 1 − false-split rate", x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    save(fig, FIG / "fig09_phase_diagrams")


def fig11_corr(syn):
    df, cal = syn["df"], syn["calib"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
    s = df[df.study == "corr"].copy()
    s["ellp"] = s.ell.replace(np.inf, 1e3)
    ax = axes[0]
    for (K, n), ls in zip(((2, 500), (4, 2000)), ("-", "--")):
        for k in ("osc_b0.1", "band_b0.1", "cv10_1se"):
            t = s[(s.K == K) & (s.n == n) & (s.setting == k)].sort_values("ellp")
            ax.plot(t.ellp, t.p_exact, ls, color=SC[k], marker="o", ms=3, lw=1.4,
                    label=f"{SL[k].split(' (')[0]}" if ls == "-" else None)
    ax.plot([], [], "-", color=INK2, label="K=2, n=500")
    ax.plot([], [], "--", color=INK2, label="K=4, n=2000")
    ax.axvline(cal["copula"]["ell"], color=INK2, lw=0.8)
    ax.text(cal["copula"]["ell"], 1.05, "COCO-calibrated ℓ", ha="center", fontsize=6.5, color=INK2)
    ax.set_xscale("log")
    ax.set_xticks([1e-3, 1e-2, 1e-1, 1, 10, 100, 1e3])
    ax.set_xticklabels(["0.001", "0.01", "0.1", "1", "10", "100", "∞"])
    ax.minorticks_off()
    ax.set_ylim(-0.03, 1.1)
    ax.set_xlabel("noise correlation length ℓ (fraction of λ range)")
    ax.set_ylabel("$P(\\hat K = K)$")
    ax.set_title("(a) recovery vs grid correlation of the noise", fontsize=8.5)
    ax.legend(fontsize=6.3, loc="upper center", bbox_to_anchor=(0.36, 1.0))
    ax = axes[1]
    t = s[(s.setting == "osc_b0.1")].groupby("ellp")[["hw_osc", "hw_band"]].median()
    tt = s[(s.setting == "osc_b0.1") & (s.n == 2000) & (s.K == 4)].sort_values("ellp")
    ax.plot(tt.ellp, tt.hw_band / tt.hw_osc, "o-", color=SERIES[0], ms=3.5, lw=1.5)
    ax.axvline(cal["copula"]["ell"], color=INK2, lw=0.8)
    ax.axhline(1, color=MUTED, lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks([1e-3, 1e-2, 1e-1, 1, 10, 100, 1e3])
    ax.set_xticklabels(["0.001", "0.01", "0.1", "1", "10", "100", "∞"])
    ax.minorticks_off()
    ax.set_xlabel("noise correlation length ℓ")
    ax.set_ylabel("half-width ratio  band / osc")
    ax.set_title("(b) why osc wins: common level shifts are free", fontsize=8.5)
    fig.tight_layout()
    save(fig, FIG / "fig11_noise_correlation")


def fig12_tp_synthetic(syn):
    df = syn["df"]
    ns = [100, 200, 500, 1000, 2000, 5000]
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.9))
    ax = axes[0]
    for K, col in zip((2, 4, 6), SERIES[:3]):
        for k, ls in (("osc_b0.1", "-"), ("oracle_K", "--")):
            t = df[(df.study == "phase") & (df.K == K) & (df.amplitude == 0.04) & (df.setting == k)].sort_values("n")
            ax.plot(t.n, t.tp_med_lambda, ls, color=col, marker="o", ms=3, lw=1.4,
                    label=f"K={K}" if k == "osc_b0.1" else None)
    ax.plot([], [], "-", color=INK2, label="osc, given K̂=K")
    ax.plot([], [], "--", color=INK2, label="oracle K")
    logn_axis(ax, ns)
    ax.set_yscale("log")
    ax.set_ylabel("median $|\\hat\\tau-\\tau|$ (λ units)")
    ax.set_title("(a) location error, Δ=0.04 (linear)", fontsize=8.5)
    ax.legend(fontsize=6.3)
    ax = axes[1]
    t = df[(df.study == "shape") & (df.setting == "oracle_K")]
    labels, vals, cols = [], [], []
    for K in (2, 4):
        for n in (500, 2000):
            for shp, col in (("linear", SERIES[0]), ("cosine", SERIES[1])):
                v = t[(t.K == K) & (t.n == n) & (t["shape"] == shp)].tp_med_lambda
                labels.append(f"K={K}\nn={n}")
                vals.append(float(v.iloc[0]) if len(v) else np.nan)
                cols.append(col)
    x = np.arange(len(vals)) // 2 * 2.6 + np.tile([0, 1], len(vals) // 2)
    ax.bar(x, vals, color=cols, width=0.9)
    ax.set_xticks(x[::2] + 0.5)
    ax.set_xticklabels(labels[::2], fontsize=7)
    ax.bar([0], [0], color=SERIES[0], label="linear (kink)")
    ax.bar([0], [0], color=SERIES[1], label="cosine (flat turn)")
    ax.legend(fontsize=6.5)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("median $|\\hat\\tau-\\tau|$ (λ, oracle K)")
    ax.set_title("(b) flat turns are hard to locate", fontsize=8.5)
    ax = axes[2]
    for K, col in zip((2, 4, 6), SERIES[:3]):
        t = df[(df.study == "phase") & (df.K == K) & (df.amplitude == 0.04) & (df.setting == "osc_b0.1")].sort_values("n")
        ax.plot(t.n, t.excess_med / 0.04, "o-", color=col, ms=3, lw=1.4, label=f"K={K}")
        ax.plot(t.n, t.excess_q95 / 0.04, "o:", color=col, ms=2.5, lw=1.1)
    ax.plot([], [], "-", color=INK2, label="median")
    ax.plot([], [], ":", color=INK2, label="95th pct")
    logn_axis(ax, ns)
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("excess risk / Δ")
    ax.set_title("(c) true excess risk at $\\hat\\tau$ (Δ=0.04)", fontsize=8.5)
    ax.legend(fontsize=6.3, ncol=2)
    fig.tight_layout()
    save(fig, FIG / "fig12_turning_point_error_synthetic")


def fig13_validation(M, syn):
    df = syn["df"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    ns = [100, 200, 500, 1000, 2000, 5000]
    for ax, k in zip(axes, ("osc_b0.1", "band_b0.1")):
        p = [M["main"]["paper"][str(n)]["K"][k]["p_exact"] for n in NS]
        ax.plot(NS, p, "D-", color=INK, ms=4, lw=1.6, label="real COCO subsamples (500 reps)")
        for gen, col in (("copula", SERIES[0]), ("step", SERIES[1])):
            t = df[(df.study == "coco_like") & (df.generator == gen) & (df.setting == k)].sort_values("n")
            ax.plot(t.n, t.p_exact, "o--", color=col, ms=3.5, lw=1.4, label=f"synthetic {gen} on COCO reference fit")
        logn_axis(ax, ns)
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(f"({'ab'[k != 'osc_b0.1']}) {SL[k]}", fontsize=8.5)
    axes[0].set_ylabel("$P(\\hat K = 2)$, paper grid")
    axes[0].legend(fontsize=6.5, loc="upper left")
    fig.tight_layout()
    save(fig, FIG / "fig13_synthetic_vs_coco_validation")


# ============================================================================ tables
def tables(M, syn, tp_summ):
    L = ["# Stage 1 summary tables", "", "Generated by scripts/06_figures.py from saved results.", ""]
    L += ["## T1. COCO: P(K̂ = K_ref) and mean |K̂ − K_ref| (500 subsamples per cell, K_ref = 2)", ""]
    sels = [s for s, _, _ in SEL]
    for g in ("paper", "full"):
        L += [f"**{GL[g]}**", "", "| n | " + " | ".join(SL[s] for s in sels) + " |", "|---|" + "---|" * len(sels)]
        for n in NS:
            K = M["main"][g][str(n)]["K"]
            L.append(f"| {n} | " + " | ".join(f"{K[s]['p_exact']:.2f} ({K[s]['abs_err_mean']:.2f})" for s in sels) + " |")
        L.append("")
    L += ["## T2. COCO turning-point error (osc; λ units, median / 90th pct) and excess reference risk", "",
          "| grid | n | osc, K̂=K_ref | oracle K | vs disjoint-half ref | excess risk median / 90th |",
          "|---|---|---|---|---|---|"]
    for g in ("paper", "full"):
        for n in NS:
            a = _tp_arrays(g, n)
            f = lambda v: f"{np.median(v):.3f} / {np.quantile(v, .9):.3f}" if v.size else "–"  # noqa: E731
            L.append(f"| {g} | {n} | {f(a['sel'])} (n={a['n_ok']}) | {f(a['oracle'])} | {f(a['disjoint'])} | "
                     f"{np.median(a['excess']):.5f} / {np.quantile(a['excess'], .9):.5f} |")
    L.append("")
    L += ["## T3. Sensitivity (COCO): band level β and CV folds/rule — P(K̂ = K_ref)", ""]
    betas = M["main"]["paper"]["100"]["meta"]["spec"]["betas"]
    for g in ("paper", "full"):
        L += [f"**{g}**", "", "| n | " + " | ".join(f"osc β={b:g}" for b in betas) + " | " +
              " | ".join(f"band β={b:g}" for b in betas) + " | cv5 1se | cv10 1se | cv20 1se | cv10 min |",
              "|---|" + "---|" * (2 * len(betas) + 4)]
        for n in NS:
            K = M["main"][g][str(n)]["K"]
            L.append(f"| {n} | " + " | ".join(f"{K[f'osc_b{b:g}']['p_exact']:.2f}" for b in betas) + " | " +
                     " | ".join(f"{K[f'band_b{b:g}']['p_exact']:.2f}" for b in betas) + " | " +
                     " | ".join(f"{K[s]['p_exact']:.2f}" for s in ("cv5_1se", "cv10_1se", "cv20_1se", "cv10_min")) + " |")
        L.append("")
    L += ["## T4. COCO m-ablation (paper range): P(K̂ = K_ref(m)), 200 subsamples", ""]
    ab = M.get("ablation", {})
    grids = ["paper_m25", "paper_m50", "paper_m100", "paper", "paper_m400", "paper_m800", "paper_m1600"]
    L += ["| n | selector | " + " | ".join(f"m={ab[g]['200']['meta']['m']}" for g in grids) + " |",
          "|---|---|" + "---|" * len(grids)]
    for n in (500, 1000, 2000):
        for s in ("osc_b0.1", "band_b0.1", "cv10_1se", "bic"):
            L.append(f"| {n} | {SL[s]} | " + " | ".join(f"{ab[g][str(n)]['K'][s]['p_exact']:.2f}" for g in grids) + " |")
    L += ["", "K_ref(m) per grid: " + ", ".join(f"m={ab[g]['200']['meta']['m']}: {ab[g]['200']['meta']['K_ref']}"
                                                for g in grids), ""]
    # synthetic n50 / n90
    df = syn["df"]
    L += ["## T5. Synthetic (COCO-calibrated copula, m=200): smallest n with P(K̂=K) ≥ 0.5 / ≥ 0.9", ""]
    L += ["| K | Δ | osc | band | 10-fold CV | naive BIC |", "|---|---|---|---|---|---|"]
    ns = [100, 200, 500, 1000, 2000, 5000]
    for K in (2, 3, 4, 6):
        for amp in (0.005, 0.01, 0.02, 0.04, 0.08):
            cells_ = []
            for s in ("osc_b0.1", "band_b0.1", "cv10_1se", "bic"):
                t = df[(df.study == "phase") & (df.K == K) & (df.amplitude == amp) & (df.setting == s)].sort_values("n")
                cells_.append(f"{crossing(t.n, t.p_exact, 0.5)} / {crossing(t.n, t.p_exact, 0.9)}")
            L.append(f"| {K} | {amp} | " + " | ".join(cells_) + " |")
    L.append("")
    L += ["## T6. Over-segmentation: worst-case P(K̂ > K) over all synthetic cells, per selector", ""]
    L += ["| selector | max P(K̂>K) | mean P(K̂>K) | cells |", "|---|---|---|---|"]
    for s, lab, _ in SEL:
        t = df[df.setting == s]
        L.append(f"| {lab} | {t.p_over.max():.3f} | {t.p_over.mean():.3f} | {len(t)} |")
    L.append("")
    cal = syn["calib"]
    L += ["## T7. Noise constants (half-width × √n at β = 0.1) and generator calibration", "",
          "| source | c_osc | c_stud | c_sup | mean sd | acf @ 27% of range |", "|---|---|---|---|---|---|"]
    for name, d in (("COCO paper grid", cal["target_coco"]), (f"copula (ρ={cal['copula']['rho']:.3f}, "
                    f"ℓ={cal['copula']['ell']:.3g})", cal["copula"]["achieved"]),
                    (f"step (J={cal['step']['J']}, M={cal['step']['M']}, s={cal['step']['s']:.3f})",
                     cal["step"]["achieved"])):
        L.append(f"| {name} | {d['c_osc']:.3f} | {d['c_stud']:.3f} | {d['c_sup']:.3f} | {d['sd_mean']:.3f} | "
                 f"{d['acf'].get('0.27', float('nan')):.3f} |")
    L.append("")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary_tables.md").write_text("\n".join(L))


def main():
    apply_style()
    FIG.mkdir(parents=True, exist_ok=True)
    M = read_json(E3 / "metrics.json")
    syn = load_syn()
    fig01_reference()
    fig02_examples()
    fig03_recovery(M)
    fig04_kerror(M)
    tp_summ = fig05_tp(M)
    fig06_confusion(syn)
    fig07_sensitivity(M, syn)
    fig08_indistinguishable(M, syn["df"])
    fig09_phase(syn)
    fig10_grid_m(M, syn["df"])
    fig11_corr(syn)
    fig12_tp_synthetic(syn)
    fig13_validation(M, syn)
    tables(M, syn, tp_summ)
    write_json(OUT / "tp_summary.json", tp_summ)
    print("figures ->", FIG)


if __name__ == "__main__":
    main()
