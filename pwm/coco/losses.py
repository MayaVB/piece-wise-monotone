"""Per-image COCO losses on an arbitrary lambda grid from saved raw detections.

L(X, Y; lambda) = (1 - gamma) * (1 - n_matched / n_gt) + gamma * phi(|C(X; lambda)|),
phi(s) = min((s - K0)_+ / tau, 1),   C(X; lambda) = {detections with score >= 1 - lambda}.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .matching import greedy_match


def make_grid(lo: float, hi: float, m: int) -> np.ndarray:
    return np.linspace(lo, hi, m)


def load_gt(coco, image_ids, exclude_crowd=True):
    """Ground truth per image: dict id -> (boxes xyxy (G,4), labels (G,), n_crowd)."""
    gt = {}
    for iid in image_ids:
        anns = coco.loadAnns(coco.getAnnIds(imgIds=[int(iid)], iscrowd=None))
        keep = [a for a in anns if not (exclude_crowd and a.get("iscrowd", 0))]
        b = np.array([a["bbox"] for a in keep], dtype=np.float64).reshape(-1, 4)
        b[:, 2:] += b[:, :2]  # xywh -> xyxy
        lab = np.array([a["category_id"] for a in keep], dtype=np.int64)
        gt[int(iid)] = (b, lab, len(anns) - len(keep))
    return gt


@dataclass
class MatchedImages:
    """Score-sorted detections with match flags, one entry per image."""
    image_ids: np.ndarray
    n_gt: np.ndarray
    scores: list
    matched: list


def match_all(preds: dict, gt: dict, image_ids, iou_thresh=0.3, class_aware=True) -> MatchedImages:
    pos = {int(i): k for k, i in enumerate(preds["image_ids"])}
    off = preds["offsets"]
    scores, matched, n_gt = [], [], []
    for iid in image_ids:
        k = pos[int(iid)]
        sl = slice(off[k], off[k + 1])
        gb, gl, _ = gt[int(iid)]
        s, mflag = greedy_match(preds["boxes"][sl], preds["scores"][sl], preds["labels"][sl], gb, gl,
                                iou_thresh=iou_thresh, class_aware=class_aware)
        scores.append(s)
        matched.append(mflag)
        n_gt.append(len(gb))
    return MatchedImages(np.asarray(image_ids, dtype=np.int64), np.asarray(n_gt), scores, matched)


def loss_matrix(mi: MatchedImages, grid: np.ndarray, gamma=0.35, K0=3, tau=5):
    """Returns dict with L (N, m), miss (N, m) = 1 - recall, size (N, m) = |C|."""
    grid = np.asarray(grid, dtype=np.float64)
    t = 1.0 - grid
    N, m = len(mi.image_ids), len(grid)
    size = np.empty((N, m), dtype=np.int32)
    nmat = np.empty((N, m), dtype=np.int32)
    for k in range(N):
        s, mflag = mi.scores[k], mi.matched[k]
        # number of detections with score >= t: s is sorted descending
        cnt = np.searchsorted(-s, -t, side="right")
        cum = np.concatenate([[0], np.cumsum(mflag)])
        size[k] = cnt
        nmat[k] = cum[cnt]
    if np.any(mi.n_gt == 0):
        raise ValueError("images with n_gt = 0 must be filtered out before computing losses")
    miss = 1.0 - nmat / mi.n_gt[:, None]
    phi = np.minimum(np.maximum(size - K0, 0) / tau, 1.0)
    L = (1.0 - gamma) * miss + gamma * phi
    return {"L": L, "miss": miss, "phi": phi, "size": size, "n_matched": nmat}
