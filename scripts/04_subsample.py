"""E3/E4: recover the COCO reference structure from random subsamples of n images.

For every (grid, n) cell and repetition r, a subsample of n images is drawn
without replacement (seed = SeedSequence([seed, crc32(grid), n]) -> r-th state),
and every selector / sensitivity setting is evaluated on it (pwm.evaluate).
A disjoint-split reference (from the complementary N - n images) is computed
in the same repetition. An m-ablation repeats this for the paper range at
m in {25, ..., 1600} with K_ref(m) recomputed per grid.

Writes results/E3_subsample/cells/<grid>_n<n>.npz (+ .json meta) and
results/E3_subsample/metrics.json, metrics.csv.
"""
from __future__ import annotations

import argparse
import sys
import time
import zlib
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pwm.coco.store import load_losses  # noqa: E402
from pwm.evaluate import PRIMARY, EvalSpec, evaluate_sample, stack_results  # noqa: E402
from pwm.io import load_arrays, load_config, read_json, resolve, save_arrays, write_json  # noqa: E402
from pwm.metrics import k_summary, tp_summary  # noqa: E402
from pwm.segmentation import MonotonePath, bootstrap_deviations, min_pieces_in_band, segment  # noqa: E402


def _rep(L, n, seed, spec, K_ref, disjoint, store_curve):
    with threadpool_limits(1):
        rng = np.random.default_rng(seed)
        N = L.shape[0]
        idx = rng.choice(N, n, replace=False)
        r = evaluate_sample(L[idx], spec, rng, K_oracle=K_ref, store_curve=store_curve)
        if disjoint:
            mask = np.ones(N, bool)
            mask[idx] = False
            Lc = L[mask]
            Rc, dev = bootstrap_deviations(Lc, B=disjoint["B"], rng=rng)
            d = float(np.quantile(dev.max(1) - dev.min(1), 1 - disjoint["beta"])) / 2
            r["K_comp"] = np.int16(min_pieces_in_band(Rc - d, Rc + d)[0])
            seg = MonotonePath(Rc, K_max=spec.K_max).segmentation(K_ref)
            r["tp_comp"] = seg.turning_idx.astype(np.float32)
            r["fit_comp"] = seg.fit.astype(np.float32)
        return r


def run_cell(L, grid_name, n, reps, seed, spec, K_ref, disjoint, store_curves, n_jobs):
    seeds = np.random.SeedSequence([seed, zlib.crc32(grid_name.encode()), n]).generate_state(reps)
    res = Parallel(n_jobs=n_jobs, batch_size=4)(
        delayed(_rep)(L, n, int(s), spec, K_ref, disjoint, r < store_curves) for r, s in enumerate(seeds))
    cell = stack_results(res)
    if store_curves:
        cell["curves"] = np.stack([r["curve"] for r in res[:store_curves]])
    cell.pop("curve", None)
    cell["seeds"] = seeds
    return cell


def reference_for(grid, match, cfg, data=None, ref_override=None):
    """(K_ref, tp_ref, d0_ref, types, fit_ref, R_ref) from E2 (main grids) or recomputed (ablation)."""
    if ref_override is None:
        rs = read_json(resolve(cfg["reference_dir"]) / "reference_structure.json")[f"{grid}/{match}"]
        arr = load_arrays(resolve(cfg["reference_dir"]) / f"reference_{grid}_{match}.npz")
        assert rs["selector"] == "osc", rs["selector"]
        return {"K_ref": rs["K"], "tp_ref": np.array(rs["turning_idx"], float), "d0_ref": rs["directions"][0],
                "types": np.array(rs["turning_type"]), "fit_ref": arr["fit"], "R_ref": arr["R_ref"],
                "selector": rs["selector"]}
    p = {"B": ref_override["B"], "beta": ref_override["beta"]}
    seg = segment(data.L, selectors=("osc",), grid=data.grid, params={"osc": p}, rng=ref_override["seed"])["osc"]
    return {"K_ref": seg.K, "tp_ref": seg.turning_idx.astype(float), "d0_ref": int(seg.directions[0]),
            "types": seg.turning_type, "fit_ref": seg.fit, "R_ref": data.L.mean(0), "selector": "osc"}


def summarize(cell, spec, ref, grid):
    step = float(grid[1] - grid[0])
    out = {"K": {}, "tp": {}}
    for j, s in enumerate(spec.settings):
        out["K"][s] = k_summary(cell["K"][:, j], ref["K_ref"])
    out["K_eta_p_exact"] = (cell["K_eta"] == ref["K_ref"]).mean(axis=0).tolist()
    for t, s in enumerate(spec.tp_settings):
        j = spec.settings.index(s)
        out["tp"][s] = tp_summary(cell["tp"][:, t], cell["K"][:, j], cell["d0"][:, t], ref["tp_ref"], ref["d0_ref"],
                                  step, ref["fit_ref"], ref["types"])
    if "tp_oracle" in cell and len(ref["tp_ref"]):
        K_or = np.full(len(cell["tp_oracle"]), ref["K_ref"])
        out["tp"]["oracle_K"] = tp_summary(cell["tp_oracle"], K_or, cell["d0_oracle"], ref["tp_ref"],
                                           ref["d0_ref"], step, ref["fit_ref"], ref["types"])
    if "K_comp" in cell:
        out["disjoint"] = {"K_comp": k_summary(cell["K_comp"], ref["K_ref"])}
        # osc turning points vs the complement's reference turning points (per repetition)
        t = spec.tp_settings.index(PRIMARY["osc"])
        j = spec.settings.index(PRIMARY["osc"])
        ok = (cell["K"][:, j] == ref["K_ref"]) & (cell["d0"][:, t] == ref["d0_ref"])
        k = ref["K_ref"] - 1
        if k > 0 and ok.any():
            e = np.abs(cell["tp"][ok, t, :k] - cell["tp_comp"][ok])
            x = np.arange(len(grid))
            f_hat = np.array([np.interp(cell["tp"][i, t, :k], x, cell["fit_comp"][i]) for i in np.where(ok)[0]])
            f_ref = np.array([np.interp(cell["tp_comp"][i], x, cell["fit_comp"][i]) for i in np.where(ok)[0]])
            from pwm.metrics import describe
            out["disjoint"]["osc_abs_err_idx"] = describe(e)
            out["disjoint"]["osc_abs_err_lambda"] = describe(e * step)
            out["disjoint"]["osc_excess_risk"] = describe(-ref["types"][None, :] * (f_hat - f_ref))
            eo = np.abs(cell["tp_oracle"] - cell["tp_comp"])
            out["disjoint"]["oracle_abs_err_idx"] = describe(eo)
    out["hw_osc_median"] = np.median(cell["hw_osc"], axis=0).tolist()
    out["hw_band_median"] = np.median(cell["hw_band"], axis=0).tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/subsample.yaml")
    ap.add_argument("--reps", type=int, default=None, help="override (debug)")
    ap.add_argument("--skip-main", action="store_true")
    ap.add_argument("--skip-ablation", action="store_true")
    args = ap.parse_args()
    cfg = load_config(resolve(args.config))
    out = resolve(cfg["out"])
    (out / "cells").mkdir(parents=True, exist_ok=True)
    match = cfg["match"]
    metrics_path = out / "metrics.json"
    metrics = read_json(metrics_path) if metrics_path.exists() else {}
    metrics["config"] = cfg

    jobs = []
    if not args.skip_main:
        spec = EvalSpec.from_dict(cfg["eval"])
        for g in cfg["grids"]:
            jobs += [("main", g, n, args.reps or cfg["reps"], spec, None, cfg["disjoint"]) for n in cfg["n_values"]]
    if not args.skip_ablation:
        ab = cfg["ablation_m"]
        spec_ab = EvalSpec.from_dict({**cfg["eval"], **ab["eval"]})
        for g in ab["grids"]:
            jobs += [("ablation", g, n, args.reps or ab["reps"], spec_ab, ab["ref"], None) for n in ab["n_values"]]

    data_cache, ref_cache = {}, {}
    for kind, g, n, reps, spec, ref_over, disjoint in jobs:
        spec.check()
        if g not in data_cache:
            data_cache.clear()
            data_cache[g] = load_losses(g, match, "full", cfg["losses_dir"])
        data = data_cache[g]
        rkey = (kind, g)
        if rkey not in ref_cache:
            ro = None if ref_over is None else {**ref_over, "seed": cfg["seed"]}
            ref_cache[rkey] = reference_for(g, match, cfg, data, ro)
        ref = ref_cache[rkey]
        if n > data.N:
            continue
        t0 = time.time()
        cell = run_cell(data.L, g, n, reps, cfg["seed"], spec, ref["K_ref"], disjoint,
                        cfg["store_curves"] if kind == "main" else 0, cfg["n_jobs"])
        name = f"{kind}_{g}_n{n}"
        meta = {"kind": kind, "grid_name": g, "match": match, "n": n, "reps": reps, "N": data.N, "m": data.m,
                "seed": cfg["seed"], "spec": spec.to_dict(), "settings": spec.settings,
                "tp_settings": list(spec.tp_settings), "K_ref": ref["K_ref"], "tp_ref": ref["tp_ref"].tolist(),
                "d0_ref": ref["d0_ref"], "ref_types": np.asarray(ref["types"]).tolist(),
                "reference_selector": ref["selector"], "disjoint": disjoint}
        save_arrays(out / "cells" / f"{name}.npz", meta=meta, grid=data.grid, fit_ref=ref["fit_ref"],
                    R_ref=ref["R_ref"], **cell)
        summ = summarize(cell, spec, ref, data.grid)
        metrics.setdefault(kind, {}).setdefault(g, {})[str(n)] = {"meta": meta, **summ}
        Ks = summ["K"]
        line = "  ".join(f"{k}={Ks[PRIMARY[k]]['p_exact']:.2f}" for k in ("osc", "band", "cv", "bic")
                         if PRIMARY[k] in Ks)
        tpo = summ["tp"].get("osc_b0.1", {}).get("abs_err_lambda", {}).get("median", np.nan)
        dj = summ.get("disjoint", {}).get("K_comp", {}).get("p_exact", np.nan)
        print(f"[{kind}] {g:12s} m={data.m:4d} n={n:5d} K_ref={ref['K_ref']}  P(K=K_ref): {line}  "
              f"osc TP |err| median={tpo:.3f}  K_comp=K_ref: {dj:.2f}  ({time.time() - t0:.0f}s)", flush=True)
        write_json(metrics_path, metrics)


if __name__ == "__main__":
    main()
