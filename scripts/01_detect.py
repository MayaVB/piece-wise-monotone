"""E0: run the pretrained detector once on every COCO val2017 image and save raw detections.

    python3 scripts/01_detect.py --config configs/coco.yaml
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pycocotools.coco import COCO  # noqa: E402

from pwm.coco.detect import run_detector  # noqa: E402
from pwm.io import load_config, resolve, save_arrays  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/coco.yaml")
    ap.add_argument("--limit", type=int, default=None, help="debug: only the first N images")
    args = ap.parse_args()
    cfg = load_config(resolve(args.config))
    root = Path(cfg["data"]["coco_root"])
    coco = COCO(str(root / cfg["data"]["ann_file"]))
    ids = sorted(coco.getImgIds())
    if args.limit:
        ids = ids[: args.limit]
    files = [coco.loadImgs(i)[0]["file_name"] for i in ids]
    dc = cfg["detector"]
    print(f"running {dc['arch']}/{dc['weights']} on {len(ids)} images")
    res = run_detector(root / cfg["data"]["image_dir"], ids, files, arch=dc["arch"], weights=dc["weights"],
                       box_score_thresh=dc["box_score_thresh"],
                       box_detections_per_img=dc["box_detections_per_img"], batch_size=dc["batch_size"],
                       num_workers=dc["num_workers"], device=dc["device"])
    out = resolve(dc["out"]) if not args.limit else resolve(dc["out"]).with_name(f"predictions_debug{args.limit}.npz")
    meta = {"config": cfg, "seconds": res.pop("seconds"), "weights_url": res.pop("weights_url"),
            "n_images": len(ids), "n_detections": int(len(res["scores"]))}
    save_arrays(out, meta=meta, **res)
    print(f"saved {out}  ({meta['n_detections']} detections, {meta['seconds']:.0f}s)")


if __name__ == "__main__":
    main()
