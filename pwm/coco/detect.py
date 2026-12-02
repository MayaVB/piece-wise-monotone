"""Run a pretrained torchvision Faster R-CNN on COCO val2017 and store raw detections."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.io import ImageReadMode, decode_image, read_file
from torchvision.models import detection as D


class _ImageDataset(Dataset):
    def __init__(self, image_dir: Path, image_ids, file_names):
        self.image_dir = Path(image_dir)
        self.ids = list(image_ids)
        self.files = list(file_names)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, k):
        img = decode_image(read_file(str(self.image_dir / self.files[k])), mode=ImageReadMode.RGB)
        return self.ids[k], img


def _collate(batch):
    return [b[0] for b in batch], [b[1] for b in batch]


def build_model(arch: str, weights: str, box_score_thresh: float, box_detections_per_img: int):
    builder = getattr(D, arch)
    weights_enum = D.__dict__[{
        "fasterrcnn_resnet50_fpn": "FasterRCNN_ResNet50_FPN_Weights",
        "fasterrcnn_resnet50_fpn_v2": "FasterRCNN_ResNet50_FPN_V2_Weights",
    }[arch]]
    w = getattr(weights_enum, weights)
    model = builder(weights=w, box_score_thresh=box_score_thresh,
                    box_detections_per_img=box_detections_per_img)
    return model.eval(), w


@torch.inference_mode()
def run_detector(image_dir, image_ids, file_names, arch="fasterrcnn_resnet50_fpn", weights="COCO_V1",
                 box_score_thresh=0.01, box_detections_per_img=300, batch_size=4, num_workers=8,
                 device="cuda:0", log_every=500):
    """Returns dict of concatenated arrays + per-image offsets.

    boxes: (D, 4) float32 xyxy in original image pixels; scores: (D,) float32;
    labels: (D,) int64 COCO category ids; offsets: (N+1,) int64 so that the
    detections of image k are rows offsets[k]:offsets[k+1].
    """
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model, w = build_model(arch, weights, box_score_thresh, box_detections_per_img)
    model.to(device)
    tfm = w.transforms()
    loader = DataLoader(_ImageDataset(image_dir, image_ids, file_names), batch_size=batch_size,
                        num_workers=num_workers, collate_fn=_collate, shuffle=False)
    out_ids, boxes, scores, labels, counts = [], [], [], [], []
    t0, done = time.time(), 0
    for ids, imgs in loader:
        imgs = [tfm(im).to(device, non_blocking=True) for im in imgs]
        preds = model(imgs)
        for i, p in zip(ids, preds):
            out_ids.append(i)
            boxes.append(p["boxes"].float().cpu().numpy())
            scores.append(p["scores"].float().cpu().numpy())
            labels.append(p["labels"].cpu().numpy().astype(np.int64))
            counts.append(len(p["scores"]))
        done += len(ids)
        if log_every and done % log_every < batch_size:
            el = time.time() - t0
            print(f"  {done}/{len(image_ids)} images  {done / el:.1f} img/s", flush=True)
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    return {
        "image_ids": np.asarray(out_ids, dtype=np.int64),
        "boxes": np.concatenate(boxes).astype(np.float32),
        "scores": np.concatenate(scores).astype(np.float32),
        "labels": np.concatenate(labels),
        "offsets": offsets,
        "seconds": time.time() - t0,
        "weights_url": w.url,
    }
