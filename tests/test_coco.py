"""Tests for matching and loss construction (no detector or COCO files needed)."""
import _runner  # noqa: F401
import numpy as np

from pwm.coco.losses import MatchedImages, loss_matrix
from pwm.coco.matching import box_iou, greedy_match


def test_box_iou_simple():
    a = np.array([[0, 0, 2, 2]], float)
    b = np.array([[1, 1, 3, 3], [0, 0, 2, 2], [5, 5, 6, 6]], float)
    assert np.allclose(box_iou(a, b), [[1 / 7, 1.0, 0.0]])


def test_greedy_hand_case():
    gt = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], float)
    gl = np.array([1, 2])
    det = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30], [20, 20, 30, 30]], float)
    sc = np.array([0.9, 0.95, 0.5, 0.8])
    lab = np.array([1, 1, 3, 2])
    s, m = greedy_match(det, sc, lab, gt, gl, iou_thresh=0.3, class_aware=True)
    # order: .95 (takes gt0), .9 (gt0 taken -> no), .8 (label 2 -> gt1), .5 (label 3 -> no)
    assert s.tolist() == [0.95, 0.9, 0.8, 0.5]
    assert m.tolist() == [True, False, True, False]
    s, m = greedy_match(det, sc, lab, gt, gl, iou_thresh=0.3, class_aware=False)
    assert m.tolist() == [True, False, True, False]


def test_prefix_stability_random():
    """Matches of the top-k detections never change when lower-scored ones are added."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        G, P = rng.integers(1, 6), rng.integers(0, 15)
        xy = rng.uniform(0, 50, size=(G, 2))
        gt = np.hstack([xy, xy + rng.uniform(5, 20, size=(G, 2))])
        gl = rng.integers(1, 3, size=G)
        jitter = gt[rng.integers(0, G, size=P)] + rng.normal(0, 4, size=(P, 4))
        det = np.hstack([np.minimum(jitter[:, :2], jitter[:, 2:]), np.maximum(jitter[:, :2], jitter[:, 2:])])
        sc = rng.uniform(size=P)
        lab = rng.integers(1, 3, size=P)
        s_full, m_full = greedy_match(det, sc, lab, gt, gl)
        order = np.argsort(-sc, kind="stable")
        for k in range(P + 1):
            idx = order[:k]
            _, m_k = greedy_match(det[idx], sc[idx], lab[idx], gt, gl)
            assert np.array_equal(m_k, m_full[:k])


def test_loss_matrix_values_and_monotone_terms():
    mi = MatchedImages(
        image_ids=np.array([1, 2]),
        n_gt=np.array([2, 4]),
        scores=[np.array([0.9, 0.6, 0.3]), np.array([0.99, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])],
        matched=[np.array([True, False, True]), np.array([True, True, False, True, False, False, False, False, False, True])],
    )
    grid = np.linspace(0, 1, 101)
    out = loss_matrix(mi, grid, gamma=0.35, K0=3, tau=5)
    L, miss, size = out["L"], out["miss"], out["size"]
    assert np.all((L >= 0) & (L <= 1))
    assert np.all(np.diff(miss, axis=1) <= 0) and np.all(np.diff(size, axis=1) >= 0)
    j = np.argmin(np.abs(grid - 0.5))  # t = 0.5 -> image 2 keeps 7 boxes, 3 matched
    assert size[1, j] == 7 and abs(miss[1, j] - 0.25) < 1e-12
    assert abs(L[1, j] - (0.65 * 0.25 + 0.35 * min(4 / 5, 1))) < 1e-12
    j = np.argmin(np.abs(grid - 0.35))  # t = 0.65 -> image 1 keeps 1 box (0.9), 1 matched
    assert size[0, j] == 1 and abs(L[0, j] - 0.65 * 0.5) < 1e-12


if __name__ == "__main__":
    _runner.run(globals())
