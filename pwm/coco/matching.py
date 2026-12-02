"""Greedy score-ordered IoU matching of detections to ground truth.

Detections are processed in descending score order; each detection is matched
to the still-unmatched GT box (of the same class if ``class_aware``) with the
highest IoU, provided IoU >= ``iou_thresh``.

Because a detection's match depends only on higher-scored detections, the
matches are prefix-stable: lowering the score threshold only ever adds matches,
so n_matched(t) is non-decreasing as t decreases (lambda increases) for every
image. The per-image recall term is therefore exactly monotone in lambda.
"""
from __future__ import annotations

import numpy as np


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between xyxy boxes a (P, 4) and b (G, 4)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    area_a = (a[:, 2] - a[:, 0]).clip(0) * (a[:, 3] - a[:, 1]).clip(0)
    area_b = (b[:, 2] - b[:, 0]).clip(0) * (b[:, 3] - b[:, 1]).clip(0)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clip(0)
    inter = wh[..., 0] * wh[..., 1]
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def greedy_match(det_boxes, det_scores, det_labels, gt_boxes, gt_labels, iou_thresh=0.3,
                 class_aware=True):
    """Returns (scores_desc, matched_desc): scores sorted descending and a bool
    flag per detection (in that order) saying whether it matched a GT box."""
    order = np.argsort(-det_scores, kind="stable")
    scores = det_scores[order].astype(np.float64)
    matched = np.zeros(len(order), dtype=bool)
    if len(gt_boxes) == 0 or len(order) == 0:
        return scores, matched
    iou = box_iou(det_boxes[order], gt_boxes)
    if class_aware:
        iou = np.where(det_labels[order][:, None] == gt_labels[None, :], iou, -1.0)
    gt_taken = np.zeros(len(gt_boxes), dtype=bool)
    for k in range(len(order)):
        row = np.where(gt_taken, -1.0, iou[k])
        g = int(np.argmax(row))
        if row[g] >= iou_thresh:
            gt_taken[g] = True
            matched[k] = True
    return scores, matched
