"""E1: build per-image loss matrices for every grid / matching variant from saved detections.

    python3 scripts/02_build_losses.py --config configs/coco.yaml

Outputs (in cfg.out_dir):
    pool.npz                       image pool, paper-faithful subset indices, GT counts
    matched_<match>.npz            score-sorted detections + match flags (grid-free; reusable)
    losses_<grid>_<match>.npz      L, miss, phi, size, grid, image_ids, n_gt
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from pycocotools.coco import COCO  # noqa: E402

from pwm.coco.losses import load_gt, loss_matrix, make_grid, match_all  # noqa: E402
from pwm.io import load_arrays, load_config, resolve, save_arrays  # noqa: E402


def grid_specs(cfg):
    g = cfg["grids"]
    specs = {"paper": g["paper"], "full": g["full"]}
    for m in g.get("ablation_m", []):
        specs[f"paper_m{m}"] = {"lo": g["paper"]["lo"], "hi": g["paper"]["hi"], "m": int(m)}
    return specs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/coco.yaml")
    args = ap.parse_args()
    cfg = load_config(resolve(args.config))
    out_dir = resolve(cfg["out_dir"])
    preds = load_arrays(resolve(cfg["detector"]["out"]))
    coco = COCO(str(Path(cfg["data"]["coco_root"]) / cfg["data"]["ann_file"]))

    # ---- image pool --------------------------------------------------------
    all_ids = np.sort(preds["image_ids"])
    gt = load_gt(coco, all_ids, exclude_crowd=cfg["pool"]["exclude_crowd"])
    n_gt_all = np.array([len(gt[int(i)][1]) for i in all_ids])
    n_crowd_all = np.array([gt[int(i)][2] for i in all_ids])
    keep = n_gt_all > 0 if cfg["pool"]["require_gt"] else np.ones(len(all_ids), bool)
    pool_ids = all_ids[keep]
    rng = np.random.default_rng(cfg["pool"]["seed"])
    subset = np.sort(rng.choice(len(pool_ids), size=cfg["pool"]["paper_subset_size"], replace=False))
    save_arrays(out_dir / "pool.npz",
                meta={"pool": cfg["pool"], "n_all": len(all_ids), "n_pool": int(keep.sum()),
                      "n_excluded_no_gt": int((~keep).sum()),
                      "n_images_with_crowd": int((n_crowd_all[keep] > 0).sum())},
                image_ids=pool_ids, n_gt=n_gt_all[keep], n_crowd=n_crowd_all[keep],
                paper_subset_idx=subset, excluded_ids=all_ids[~keep])
    print(f"pool: {keep.sum()} / {len(all_ids)} images (excluded {(~keep).sum()} without non-crowd GT)")

    specs = grid_specs(cfg)
    lp = cfg["loss"]
    for match in cfg["matching"]:
        t0 = time.time()
        mi = match_all(preds, gt, pool_ids, iou_thresh=lp["iou_thresh"], class_aware=(match == "class_aware"))
        cnt = np.array([len(s) for s in mi.scores])
        save_arrays(out_dir / f"matched_{match}.npz", meta={"loss": lp, "match": match},
                    image_ids=mi.image_ids, n_gt=mi.n_gt, offsets=np.concatenate([[0], np.cumsum(cnt)]),
                    scores=np.concatenate(mi.scores), matched=np.concatenate(mi.matched))
        print(f"[{match}] matched in {time.time() - t0:.1f}s")
        for gname, gs in specs.items():
            grid = make_grid(gs["lo"], gs["hi"], gs["m"])
            out = loss_matrix(mi, grid, gamma=lp["gamma"], K0=lp["K0"], tau=lp["tau"])
            arrays = dict(L=out["L"], miss=out["miss"].astype(np.float32), size=out["size"].astype(np.int16),
                          grid=grid, image_ids=mi.image_ids, n_gt=mi.n_gt)
            save_arrays(out_dir / f"losses_{gname}_{match}.npz",
                        meta={"grid": gs, "grid_name": gname, "match": match, "loss": lp,
                              "detector": cfg["detector"], "pool": cfg["pool"],
                              "note": "threshold t = 1 - lambda; C = detections with score >= t"},
                        **arrays)
            R = out["L"].mean(0)
            print(f"  {gname:14s} m={gs['m']:5d}  R in [{R.min():.4f}, {R.max():.4f}]  "
                  f"argmin lambda={grid[R.argmin()]:.3f}")


if __name__ == "__main__":
    main()
