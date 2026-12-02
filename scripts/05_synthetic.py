"""E5: synthetic experiment with known K (same evaluator as the COCO experiment).

1. Calibrate the threshold-copula (rho, ell) and step (s) generators to COCO's
   measured noise constants (paper grid, full pool).
2. Expand the studies in configs/synthetic.yaml into cells, simulate bounded
   per-example losses, run every selector (pwm.evaluate.evaluate_sample).
3. Write results/E5_synthetic/{calibration.json, cells.json, raw_<study>.npz,
   metrics.csv, k_eta_<study>.npz}.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pwm.coco.store import load_losses  # noqa: E402
from pwm.evaluate import EvalSpec, evaluate_sample, stack_results  # noqa: E402
from pwm.io import load_arrays, load_config, resolve, save_arrays, write_json  # noqa: E402
from pwm.metrics import k_summary, tp_summary  # noqa: E402
from pwm.synthetic import (TabulatedCurve, calibrate_copula, calibrate_step, generate, grid_truth,  # noqa: E402
                           make_curve, noise_constants)
from pwm.synthetic.generators import jordan  # noqa: E402


# ----------------------------------------------------------------------------
def calibrate(cfg):
    cc = cfg["calibration"]
    data = load_losses(cc["coco"]["grid"], cc["coco"]["match"], "full", cc["coco"]["losses_dir"])
    target = noise_constants(data.L, beta=cc["beta"], rng=cfg["seed"])
    fit = load_arrays(resolve(cc["coco"]["reference_dir"]) / f"reference_{cc['coco']['grid']}_{cc['coco']['match']}.npz")[
        "fit"]
    coco_curve = TabulatedCurve(np.asarray(fit, float), name="coco_like")
    x = np.linspace(0, 1, data.m)
    cg = cc["copula"]
    ells = np.logspace(cg["ell_log10_lo"], cg["ell_log10_hi"], cg["num"])
    if cg.get("include_inf"):
        ells = np.append(ells, np.inf)
    cop = calibrate_copula(coco_curve, x, target, n_sim=cc["n_sim"], ell_grid=ells, rng=cfg["seed"], beta=cc["beta"])
    sg = cc["step"]
    stp = calibrate_step(coco_curve, x, target, n_sim=cc["n_sim"], J=sg["J"], M=sg["M"],
                         s_grid=np.linspace(0, sg["s_max"], sg["num"]), rng=cfg["seed"], beta=cc["beta"])
    return {"target_coco": target, "copula": cop, "step": stp, "coco_fit": np.asarray(fit, float).tolist()}


def build_curve(cell, calib):
    if cell["curve"] == "coco_like":
        return TabulatedCurve(np.asarray(calib["coco_fit"]), name="coco_like")
    return make_curve(cell["K"], amplitude=cell["amplitude"], short_frac=cell["short_frac"], start=cell["start"],
                      level=cell["level"], shape=cell["shape"])


def gen_kwargs(cell, calib):
    if cell["generator"] == "copula":
        return {"rho": cell["rho"] if cell["rho"] is not None else calib["copula"]["rho"],
                "ell": cell["ell"] if cell["ell"] is not None else calib["copula"]["ell"]}
    return {"J": calib["step"]["J"], "M": calib["step"]["M"], "s": calib["step"]["s"]}


def expand(cfg):
    cells = []
    for study, grid in cfg["studies"].items():
        keys = list(grid)
        for combo in itertools.product(*[grid[k] for k in keys]):
            c = {**cfg["base"], **dict(zip(keys, combo)), "study": study}
            if c["curve"] == "coco_like":
                c.update(K=None, amplitude=None, short_frac=None, shape=None, level=None, start=None)
            c["key"] = json.dumps({k: c[k] for k in sorted(c) if k != "key"}, sort_keys=True, default=str)
            cells.append(c)
    return cells


def _chunk(cell, calib, spec, seeds):
    with threadpool_limits(1):
        curve = build_curve(cell, calib)
        x = np.linspace(0, 1, cell["m"])
        truth = grid_truth(curve, x, spec.K_max)
        kw = gen_kwargs(cell, calib)
        if cell["generator"] == "step":
            kw["jordan_cache"] = jordan(curve)
        out = []
        for s in seeds:
            rng = np.random.default_rng(int(s))
            L = generate(cell["generator"], curve, cell["n"], x, rng, **kw)
            out.append(evaluate_sample(L, spec, rng, K_oracle=truth["K_grid"]))
        return out


def prominence(truth):
    """Smallest prominence (min of the two adjacent piece amplitudes) of the grid truth."""
    f, tp = truth["R"], truth["tp_idx"]
    if truth["K_grid"] < 2:
        return np.nan
    segs_end = np.concatenate([[0], np.round(tp).astype(int), [len(f) - 1]])
    amps = np.abs(np.diff(f[segs_end]))
    return float(np.min(np.minimum(amps[:-1], amps[1:])))


def summarize(cell, truth, res, spec):
    rows = []
    step = 1.0 / (cell["m"] - 1)
    j_osc = spec.settings.index("osc_b0.1")
    base = {k: cell[k] for k in ("study", "curve", "K", "amplitude", "short_frac", "shape", "m", "n", "generator")}
    base.update(rho=cell["_rho"], ell=cell["_ell"], K_grid=truth["K_grid"], prominence=prominence(truth),
                hw_osc=float(np.median(res["hw_osc"][:, spec.betas.index(0.1)])),
                hw_band=float(np.median(res["hw_band"][:, spec.betas.index(0.1)])),
                cell_id=cell["cell_id"])
    for j, s in enumerate(spec.settings):
        ks = k_summary(res["K"][:, j], truth["K_grid"])
        row = {**base, "setting": s, **{k: v for k, v in ks.items() if k != "dist"},
               "dist": json.dumps(ks["dist"])}
        if s in spec.tp_settings:
            t = spec.tp_settings.index(s)
            ts = tp_summary(res["tp"][:, t], res["K"][:, j], res["d0"][:, t], truth["tp_idx"], truth["d0"], step,
                            truth["R"], truth["types"])
            row.update(tp_n=ts["n_matched"], tp_med_idx=ts["abs_err_idx"].get("median", np.nan),
                       tp_q90_idx=np.nan, tp_med_lambda=ts["abs_err_lambda"].get("median", np.nan),
                       tp_mean_lambda=ts["abs_err_lambda"].get("mean", np.nan),
                       hausdorff_med_idx=ts.get("hausdorff_idx_all", {}).get("median", np.nan),
                       excess_med=ts.get("excess_risk", {}).get("median", np.nan),
                       excess_q95=ts.get("excess_risk", {}).get("q95", np.nan))
        rows.append(row)
    if "tp_oracle" in res and truth["K_grid"] > 1:
        ts = tp_summary(res["tp_oracle"], np.full(len(res["tp_oracle"]), truth["K_grid"]), res["d0_oracle"],
                        truth["tp_idx"], truth["d0"], step, truth["R"], truth["types"])
        rows.append({**base, "setting": "oracle_K", "tp_n": ts["n_matched"],
                     "tp_med_idx": ts["abs_err_idx"].get("median", np.nan),
                     "tp_med_lambda": ts["abs_err_lambda"].get("median", np.nan),
                     "tp_mean_lambda": ts["abs_err_lambda"].get("mean", np.nan),
                     "excess_med": ts.get("excess_risk", {}).get("median", np.nan),
                     "excess_q95": ts.get("excess_risk", {}).get("q95", np.nan)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/synthetic.yaml")
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--studies", nargs="*", default=None)
    args = ap.parse_args()
    cfg = load_config(resolve(args.config))
    out = resolve(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    spec = EvalSpec.from_dict(cfg["eval"])
    spec.check()
    reps = args.reps or cfg["reps"]

    cal_path = out / "calibration.json"
    if cal_path.exists():
        calib = json.load(open(cal_path))
    else:
        t0 = time.time()
        calib = calibrate(cfg)
        write_json(cal_path, calib)
        print(f"calibration ({time.time() - t0:.0f}s): target={calib['target_coco']}")
    print(f"copula rho={calib['copula']['rho']:.3f} ell={calib['copula']['ell']:.4g} "
          f"achieved c_osc={calib['copula']['achieved']['c_osc']:.3f} c_stud={calib['copula']['achieved']['c_stud']:.3f}"
          f" | step s={calib['step']['s']:.3f} achieved c_osc={calib['step']['achieved']['c_osc']:.3f} "
          f"c_stud={calib['step']['achieved']['c_stud']:.3f} | COCO c_osc={calib['target_coco']['c_osc']:.3f} "
          f"c_stud={calib['target_coco']['c_stud']:.3f}", flush=True)

    cells = [c for c in expand(cfg) if args.studies is None or c["study"] in args.studies]
    for i, c in enumerate(cells):
        c["cell_id"] = i
        kw = gen_kwargs(c, calib)
        c["_rho"], c["_ell"] = kw.get("rho", np.nan), kw.get("ell", np.nan)
    tasks = []
    for c in cells:
        seeds = np.random.SeedSequence([cfg["seed"], zlib.crc32(c["key"].encode())]).generate_state(reps)
        c["_seeds"] = seeds
        for a in range(0, reps, cfg["chunk"]):
            tasks.append((c["cell_id"], seeds[a:a + cfg["chunk"]]))
    print(f"{len(cells)} cells, {len(tasks)} tasks, {reps} reps per cell", flush=True)
    t0 = time.time()
    res = Parallel(n_jobs=cfg["n_jobs"], verbose=0)(
        delayed(_chunk)(cells[i], calib, spec, s) for i, s in tasks)
    print(f"simulation done in {time.time() - t0:.0f}s", flush=True)
    per_cell = {}
    for (i, _), r in zip(tasks, res):
        per_cell.setdefault(i, []).extend(r)

    rows, cell_meta = [], []
    by_study = {}
    for c in cells:
        stk = stack_results(per_cell[c["cell_id"]])
        truth = grid_truth(build_curve(c, calib), np.linspace(0, 1, c["m"]), spec.K_max)
        rows += summarize(c, truth, stk, spec)
        by_study.setdefault(c["study"], []).append((c, stk, truth))
        cell_meta.append({k: v for k, v in c.items() if k not in ("_seeds",)} |
                         {"K_grid": truth["K_grid"], "tp_idx": truth["tp_idx"].tolist(), "d0": truth["d0"],
                          "knots_exact": truth["knots_exact"]})
    for study, items in by_study.items():
        arr = {"K": np.stack([s["K"] for _, s, _ in items]), "hw_osc": np.stack([s["hw_osc"] for _, s, _ in items]),
               "hw_band": np.stack([s["hw_band"] for _, s, _ in items]),
               "K_eta": np.stack([s["K_eta"] for _, s, _ in items]),
               "K_grid": np.array([t["K_grid"] for _, _, t in items]),
               "cell_id": np.array([c["cell_id"] for c, _, _ in items])}
        # turning points: ragged across cells (different m) -> keep per-cell arrays padded to K_max-1
        arr["tp"] = np.stack([s["tp"] for _, s, _ in items])
        arr["d0"] = np.stack([s["d0"] for _, s, _ in items])
        save_arrays(out / f"raw_{study}.npz", meta={"study": study, "settings": spec.settings,
                                                     "tp_settings": list(spec.tp_settings), "etas": spec.etas.tolist(),
                                                     "betas": list(spec.betas), "reps": reps}, **arr)
    df = pd.DataFrame(rows)
    df.to_csv(out / "metrics.csv", index=False)
    write_json(out / "cells.json", {"config": cfg, "spec": spec.to_dict(), "cells": cell_meta})
    print(f"wrote {len(df)} metric rows", flush=True)


if __name__ == "__main__":
    main()
