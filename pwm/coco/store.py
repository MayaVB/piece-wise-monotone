"""Load saved COCO loss matrices (no detector needed)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..io import load_arrays, read_json, resolve


@dataclass
class LossData:
    L: np.ndarray        # (N, m) per-image losses
    miss: np.ndarray     # (N, m) 1 - recall
    phi: np.ndarray      # (N, m) size penalty in [0, 1]
    size: np.ndarray     # (N, m) |C(X; lambda)|
    grid: np.ndarray     # (m,)
    image_ids: np.ndarray
    n_gt: np.ndarray
    loss_params: dict
    name: str

    @property
    def N(self):
        return self.L.shape[0]

    @property
    def m(self):
        return self.L.shape[1]


def load_losses(grid: str = "paper", match: str = "class_aware", pool: str = "full",
                losses_dir="data/coco/losses") -> LossData:
    d = resolve(losses_dir)
    arr = load_arrays(d / f"losses_{grid}_{match}.npz")
    meta = read_json(d / f"losses_{grid}_{match}.npz.json")["meta"]
    lp = meta["loss"]
    sel = slice(None)
    if pool == "paper_subset":
        sel = load_arrays(d / "pool.npz")["paper_subset_idx"]
    elif pool != "full":
        raise ValueError(pool)
    size = arr["size"][sel].astype(np.int32)
    phi = np.minimum(np.maximum(size - lp["K0"], 0) / lp["tau"], 1.0)
    return LossData(L=arr["L"][sel], miss=arr["miss"][sel].astype(np.float64), phi=phi, size=size,
                    grid=arr["grid"], image_ids=arr["image_ids"][sel], n_gt=arr["n_gt"][sel], loss_params=lp,
                    name=f"{grid}/{match}/{pool}")
