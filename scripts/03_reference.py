"""E2: reference risk curve, reference structure (K_ref, turning points), and its stability.

    python3 scripts/03_reference.py --config configs/reference.yaml

Writes results/E2_reference/{summary.json, reference_structure.json, stability.npz, noise_*.npz}
and figures/E2/*.{pdf,png}.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from pwm.coco.store import load_losses  # noqa: E402
from pwm.io import load_config, resolve, save_arrays, write_json  # noqa: E402
from pwm.plotting import (INK, INK2, MUTED, SERIES, apply_style, plot_curve_fit, save,  # noqa: E402
                          shade_segments)
from pwm.segmentation import MonotonePath, segment  # noqa: E402


def eta_grid(cfg):
    g = cfg["eta_grid"]
    return np.logspace(g["log10_lo"], g["log10_hi"], g["num"])


def analyze(data, cfg, rng, keep_band=True):
    R = data.L.mean(axis=0)
    path = MonotonePath(R, K_max=cfg["K_max"])
    segs = segment(data.L, selectors=cfg["selectors"], grid=data.grid, params=cfg["params"], path=path,
                   rng=rng, keep_band=keep_band)
    rec = {"N": data.N, "m": data.m, "grid": [float(data.grid[0]), float(data.grid[-1])],
           "R_min": float(R.min()), "R_argmin_lambda": float(data.grid[R.argmin()]),
           "S_path": path.S.tolist(), "selectors": {}}
    for name, s in segs.items():
        d = s.summary()
        for k in ("band_c", "band_mean_halfwidth", "band_halfwidth", "osc_delta", "cv_K_min", "sigma_mad"):
            if k in s.info:
                d[k] = s.info[k]
        if "cv_mean" in s.info:
            d["cv_mean"] = s.info["cv_mean"].tolist()
            d["cv_se_paired"] = s.info["cv_se_paired"].tolist()
        rec["selectors"][name] = d
    etas = eta_grid(cfg)
    rec["eta"] = etas.tolist()
    rec["K_of_eta"] = path.K_for_eta(etas).tolist()
    return rec, segs, path


def noise_structure(L, max_lag):
    s = L.std(axis=0, ddof=1)
    Lc = L - L.mean(axis=0)
    cov = Lc.T @ Lc / (len(L) - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        C = cov / np.outer(s, s)
    m = L.shape[1]
    lags = np.arange(0, min(max_lag, m - 1) + 1)
    acf = np.array([np.nanmean(np.diag(C, k)) for k in lags])
    return s, C, lags, acf


# ----------------------------------------------------------------------------
def _stability_rep(L, seed, K_ref, sel, params, K_max):
    with threadpool_limits(1):
        rng = np.random.default_rng(seed)
        n = L.shape[0]
        Lb = L[rng.integers(0, n, n)]
        path = MonotonePath(Lb.mean(axis=0), K_max=K_max)
        segs = segment(Lb, selectors=sel, params=params, path=path, rng=rng)
        Ks = [segs[s].K for s in sel]
        tp = path.segmentation(K_ref).turning_idx if K_ref > 1 else np.zeros(0)
        return np.array(Ks), tp


def stability(data, K_ref, cfg, seed):
    sc = cfg["stability"]
    params = {**cfg["params"], **sc.get("params", {})}
    seeds = np.random.SeedSequence(seed).generate_state(sc["B_outer"])
    res = Parallel(n_jobs=sc["n_jobs"])(
        delayed(_stability_rep)(data.L, int(s), K_ref, sc["selectors"], params, cfg["K_max"]) for s in seeds)
    K = np.stack([r[0] for r in res])
    TP = np.stack([r[1] for r in res]) if K_ref > 1 else np.zeros((len(res), 0))
    return K, TP


# ----------------------------------------------------------------------------
def fig_reference(data, segs, out, title, primary="band"):
    sb = segs[primary]
    band = segs["band"].info.get("band")
    extra = []
    if "osc" in segs:
        ob = segs["osc"].info["band"]
        band_lab = f"{band.level:.0%} sup-norm band (studentized)"
        extra = []
    R = data.L.mean(axis=0)
    lp = data.loss_params
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 6.0), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    ax = axes[0]
    plot_curve_fit(ax, data.grid, R, sb, band=band, raw_label="reference risk $R_{ref}(\\lambda)$",
                   band_label=band_lab if "osc" in segs else None, extra_bands=extra)
    if "osc" in segs:
        ax.fill_between(data.grid, ob.lower, ob.upper, color=SERIES[0], alpha=0.35, lw=0,
                        label=f"{ob.level:.0%} oscillation band")
    lo = min(R.min(), band.lower.min())
    hi = max(R.max(), band.upper.max())
    pad = 0.08 * (hi - lo)
    ax.set_ylim(lo - pad, hi + 2.2 * pad)
    ax.set_ylabel("risk")
    Ks = ", ".join(f"{k}={segs[k].K}" for k in ("band", "osc", "cv") if k in segs)
    ax.set_title(f"(a) {title}\n     N={data.N}, m={data.m};  K: {Ks};  piece amplitudes "
                 + ", ".join(f"{a:.3f}" for a in sb.segment_amplitudes), fontsize=9)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.90), fontsize=7.5)
    ax = axes[1]
    shade_segments(ax, data.grid, sb, labels=False)
    miss_t = (1 - lp["gamma"]) * data.miss.mean(axis=0)
    size_t = lp["gamma"] * data.phi.mean(axis=0)
    ax.plot(data.grid, R, color=INK, lw=1.6, label="total risk")
    ax.plot(data.grid, miss_t, color=SERIES[0], lw=1.6, label=f"miss term  $(1-\\gamma)(1-n_{{match}}/n_{{gt}})$")
    ax.plot(data.grid, size_t, color=SERIES[1], lw=1.6, label="size term  $\\gamma\\,\\phi(|C|)$")
    for y, lab, c in ((R[-1], "total", INK), (miss_t[-1], "miss", SERIES[0]), (size_t[-1], "size", SERIES[1])):
        ax.annotate(lab, (data.grid[-1], y), xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=7.5, color=INK2)
    ax.set_ylabel("mean loss component")
    ax.set_xlabel("$\\lambda$  (score threshold $t = 1-\\lambda$)")
    ax.set_title("(b) decomposition of the reference risk")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3, fontsize=7.5)
    secax = axes[0].secondary_xaxis("top", functions=(lambda x: 1 - x, lambda t: 1 - t))
    secax.set_xlabel("score threshold t", color=INK2)
    save(fig, out)


def fig_selection(rec, out, title):
    S = np.array(rec["S_path"])
    K = np.arange(1, len(S) + 1)
    sel = rec["selectors"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    ax = axes[0]
    ax.semilogy(K, np.maximum(S, 1e-16), "o-", color=SERIES[0], ms=3.5, lw=1.4)
    ax.set_xlabel("K (number of monotone pieces)")
    ax.set_ylabel("S(K)  (mean sq. residual)")
    ax.set_title("(a) exact K-piece fit path")
    ax = axes[1]
    if "cv" in sel:
        cm, cs = np.array(sel["cv"]["cv_mean"]), np.array(sel["cv"]["cv_se_paired"])
        base = cm.min()
        ax.errorbar(K, cm - base, yerr=cs, fmt="o-", color=SERIES[0], ms=3.5, lw=1.4, capsize=2,
                    ecolor=MUTED, elinewidth=0.8)
        ax.axvline(sel["cv"]["K"], color=INK2, lw=0.8)
        ax.annotate(f"1-SE choice K={sel['cv']['K']}", (sel["cv"]["K"], ax.get_ylim()[1]), xytext=(3, -10),
                    textcoords="offset points", fontsize=7.5, color=INK)
        ax.set_yscale("symlog", linthresh=max(cs.max(), 1e-12))
    ax.set_xlabel("K")
    ax.set_ylabel("held-out error − min")
    ax.set_title("(b) image-level 10-fold CV")
    ax = axes[2]
    ax.semilogx(rec["eta"], rec["K_of_eta"], color=SERIES[0], lw=1.6, drawstyle="steps-post")
    groups = {}
    for name in ("band", "osc", "cv"):
        if name in sel:
            groups.setdefault(sel[name]["K"], []).append(name)
    for Kv, names in groups.items():
        ax.axhline(Kv, color=MUTED, lw=0.9, zorder=0)
        ax.annotate(f"{'/'.join(names)}: K={Kv}", (rec["eta"][-1], Kv), xytext=(-2, 3),
                    textcoords="offset points", fontsize=7.5, color=INK2, ha="right")
    ax.set_yticks(range(1, int(max(rec["K_of_eta"] + list(groups))) + 1))
    ax.set_xlabel("penalty $\\eta$")
    ax.set_ylabel("$\\hat K(\\eta)$")
    ax.set_title("(c) penalised solution vs $\\eta$")
    fig.suptitle(title, x=0.01, ha="left", fontsize=9, color=INK2)
    fig.tight_layout()
    save(fig, out)


def fig_stability(stab, out):
    nv = len(stab)
    fig, axes = plt.subplots(nv, 2, figsize=(7.2, 2.3 * nv), squeeze=False)
    for r, (name, d) in enumerate(stab.items()):
        K, TP, sel, K_ref, grid = d["K"], d["TP"], d["selectors"], d["K_ref"], d["grid"]
        ax = axes[r, 0]
        kmax = int(min(K.max(), 15))
        width = 0.8 / len(sel)
        for j, s in enumerate(sel):
            vals = np.clip(K[:, j], 1, kmax)
            p = np.bincount(vals, minlength=kmax + 1)[1:] / len(vals)
            ax.bar(np.arange(1, kmax + 1) + (j - (len(sel) - 1) / 2) * width, p, width=width * 0.9,
                   color=SERIES[j], label=s)
        ax.set_xlabel("$\\hat K$ on bootstrap resample of the full pool")
        ax.set_ylabel("frequency")
        ax.set_title(f"({'ab'[0]}{r + 1}) {name}: $K_{{ref}}$={K_ref}")
        ax.set_xticks(range(1, kmax + 1))
        if K.max() > kmax:
            ax.set_xticklabels([str(k) for k in range(1, kmax)] + [f"≥{kmax}"])
        ax.legend(ncol=2, fontsize=7)
        ax = axes[r, 1]
        if TP.shape[1]:
            lam = np.interp(TP, np.arange(len(grid)), grid)
            for k in range(lam.shape[1]):
                ax.hist(lam[:, k], bins=40, color=SERIES[k % 8], alpha=0.85, label=f"turning point {k + 1}")
            ax.set_xlabel("turning-point location $\\lambda$ (fit at $K_{ref}$)")
            ax.set_ylabel("count")
            ax.legend(fontsize=7)
        ax.set_title(f"(b{r + 1}) bootstrap spread of turning points")
    fig.tight_layout()
    save(fig, out)


def fig_noise(noise, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4))
    for j, (name, d) in enumerate(noise.items()):
        axes[0].plot(d["grid"], d["s"], color=SERIES[j], lw=1.4, label=name)
        dl = d["grid"][1] - d["grid"][0]
        axes[1].plot(d["lags"] * dl, d["acf"], color=SERIES[j], lw=1.4, label=name)
    axes[0].set_xlabel("$\\lambda$")
    axes[0].set_ylabel("sd of per-image loss")
    axes[0].set_title("(a) per-image loss standard deviation")
    axes[1].set_xlabel("lag in $\\lambda$")
    axes[1].set_ylabel("mean correlation")
    axes[1].set_title("(b) cross-grid correlation of per-image losses")
    axes[1].set_ylim(0, 1.02)
    for ax in axes:
        ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, out)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/reference.yaml")
    ap.add_argument("--skip-stability", action="store_true")
    args = ap.parse_args()
    cfg = load_config(resolve(args.config))
    apply_style()
    out, figd = resolve(cfg["out"]), resolve(cfg["figures"])
    out.mkdir(parents=True, exist_ok=True)
    ss = np.random.SeedSequence(cfg["seed"])

    summary, ref_struct, noise = {"config": cfg, "runs": {}}, {}, {}
    for v in cfg["variants"]:
        for pool in cfg["pools"]:
            data = load_losses(v["grid"], v["match"], pool, cfg["losses_dir"])
            key = f"{v['grid']}/{v['match']}/{pool}"
            rng = np.random.default_rng(ss.spawn(1)[0])
            rec, segs, path = analyze(data, cfg, rng)
            summary["runs"][key] = rec
            Ks = {k: s["K"] for k, s in rec["selectors"].items()}
            sp = rec["selectors"][cfg["primary_selector"]]
            tl = [round(x, 3) for x in sp.get("turning_lambda", [])]
            amp = [round(x, 4) for x in sp["segment_amplitudes"]]
            print(f"{key:34s} N={data.N} m={data.m} K: {Ks}  TPs(lambda)={tl}  amplitudes={amp}  "
                  f"hw band={rec['selectors']['band']['band_mean_halfwidth']:.4f} "
                  f"osc={rec['selectors']['osc']['band_mean_halfwidth']:.4f}")
            if pool == "full":
                sb = segs[cfg["primary_selector"]]
                ref_struct[f"{v['grid']}/{v['match']}"] = {**sb.summary(), "N": data.N, "m": data.m,
                                                          "grid_lo": float(data.grid[0]),
                                                          "grid_hi": float(data.grid[-1])}
                band = sb.info["band"]
                save_arrays(out / f"reference_{v['grid']}_{v['match']}.npz",
                            meta={"key": key, "selector": cfg["primary_selector"], "K_ref": sb.K},
                            grid=data.grid, R_ref=data.L.mean(0), fit=sb.fit, band_lower=band.lower,
                            band_upper=band.upper, straightened=sb.info["straightened"],
                            miss_mean=data.miss.mean(0), phi_mean=data.phi.mean(0),
                            size_mean=data.size.mean(0), S_path=path.S)
                title = f"COCO val2017, λ∈[{data.grid[0]:.2f},{data.grid[-1]:.2f}], {v['match'].replace('_', '-')}"
                fig_reference(data, segs, figd / f"fig1_reference_{v['grid']}_{v['match']}", title,
                              primary=cfg["primary_selector"])
                fig_selection(rec, figd / f"selection_{v['grid']}_{v['match']}", title)
                if v["match"] == "class_aware":
                    s, C, lags, acf = noise_structure(data.L, cfg["noise"]["max_lag"])
                    noise[f"{v['grid']}"] = {"grid": data.grid, "s": s, "lags": lags, "acf": acf}
                    save_arrays(out / f"noise_{v['grid']}_{v['match']}.npz", meta={"key": key},
                                grid=data.grid, s=s, corr=C, lags=lags, acf=acf)
    write_json(out / "summary.json", summary)
    write_json(out / "reference_structure.json", ref_struct)
    fig_noise(noise, figd / "noise_structure")

    if not args.skip_stability:
        stab = {}
        for v in cfg["stability"]["variants"]:
            name = f"{v['grid']}/{v['match']}"
            data = load_losses(v["grid"], v["match"], "full", cfg["losses_dir"])
            K_ref = ref_struct[name]["K"]
            K, TP = stability(data, K_ref, cfg, int(ss.spawn(1)[0].generate_state(1)[0]))
            sel = cfg["stability"]["selectors"]
            stab[name] = {"K": K, "TP": TP, "selectors": sel, "K_ref": K_ref, "grid": data.grid}
            freq = {s: {int(k): float(np.mean(K[:, j] == k)) for k in np.unique(K[:, j])} for j, s in enumerate(sel)}
            print(f"stability {name}: K_ref={K_ref}  P(K_hat=k) per selector: {freq}")
            save_arrays(out / f"stability_{v['grid']}_{v['match']}.npz",
                        meta={"selectors": sel, "K_ref": K_ref, "B_outer": cfg["stability"]["B_outer"],
                              "freq": freq}, K=K, TP=TP, grid=data.grid)
        fig_stability(stab, figd / "reference_stability")


if __name__ == "__main__":
    main()
