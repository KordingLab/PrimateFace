#!/usr/bin/env python3
"""Evaluate a Lightning Pose 2.0 HeatmapTracker checkpoint on COCO 68-keypoint annotations.

Computes visible-landmark box-normalized NME (% of sqrt(bbox_w * bbox_h)) with
2D quadratic subpixel heatmap decoding and optional horizontal-flip TTA.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
from lightning_pose.models import HeatmapTracker

COCO68_FLIP = np.arange(68, dtype=np.int64)
for _a, _b in [
    (0, 16), (1, 15), (2, 14), (3, 13), (4, 12), (5, 11), (6, 10), (7, 9),
    (17, 26), (18, 25), (19, 24), (20, 23), (21, 22),
    (31, 35), (32, 34),
    (36, 45), (37, 44), (38, 43), (39, 42), (40, 47), (41, 46),
    (48, 54), (49, 53), (50, 52), (55, 59), (56, 58),
    (60, 64), (61, 63), (65, 67),
]:
    COCO68_FLIP[_a], COCO68_FLIP[_b] = _b, _a

MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)


def decode_heatmaps_subpixel(hm: torch.Tensor, stride: float = 4.0) -> np.ndarray:
    """Subpixel 2D quadratic peak decoder on (B, K, H, W) heatmaps."""
    B, K, H, W = hm.shape
    flat = hm.view(B, K, -1)
    idx = flat.argmax(dim=-1)
    px_np = (idx % W).cpu().numpy()
    py_np = (idx // W).cpu().numpy()
    h_np = hm.float().cpu().numpy()
    coords = np.zeros((B, K, 2), dtype=np.float64)
    for b in range(B):
        for k in range(K):
            x, y = int(px_np[b, k]), int(py_np[b, k])
            dx = dy = 0.0
            if 0 < x < W - 1:
                l, c, r = h_np[b, k, y, x - 1], h_np[b, k, y, x], h_np[b, k, y, x + 1]
                denom = 2.0 * (l - 2.0 * c + r)
                if abs(denom) > 1e-12:
                    dx = float(np.clip((l - r) / denom, -0.5, 0.5))
            if 0 < y < H - 1:
                u, c, d = h_np[b, k, y - 1, x], h_np[b, k, y, x], h_np[b, k, y + 1, x]
                denom = 2.0 * (u - 2.0 * c + d)
                if abs(denom) > 1e-12:
                    dy = float(np.clip((u - d) / denom, -0.5, 0.5))
            coords[b, k, 0] = (x + dx) * stride
            coords[b, k, 1] = (y + dy) * stride
    return coords


def load_coco(path: Path) -> dict:
    if str(path).endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(path.read_text())


def crop_square_context(img_rgb: np.ndarray, bbox: List[float], scale: float = 1.25) -> Tuple[np.ndarray, float, float, float]:
    """Extract square padded crop around [x, y, w, h] returning (crop_256, x0, y0, side)."""
    x, y, w, h = bbox
    cx, cy = x + w * 0.5, y + h * 0.5
    side = max(w, h) * scale
    x0, y0 = cx - side * 0.5, cy - side * 0.5
    H, W = img_rgb.shape[:2]
    src = np.array([[x0, y0], [x0 + side, y0], [x0, y0 + side]], dtype=np.float32)
    dst = np.array([[0.0, 0.0], [256.0, 0.0], [0.0, 256.0]], dtype=np.float32)
    M = cv2.getAffineTransform(src, dst)
    crop = cv2.warpAffine(img_rgb, M, (256, 256), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    return crop, x0, y0, side


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate Lightning Pose 2.0 checkpoint on COCO 68-kpt JSON")
    ap.add_argument("--ckpt", type=Path, required=True, help="Path to lp2_resnet18_v1.0.0.ckpt")
    ap.add_argument("--backbone", default="resnet18")
    ap.add_argument("--coco-json", type=Path, required=True, help="COCO 68-point JSON or .json.gz")
    ap.add_argument("--image-dir", type=Path, required=True, help="Root directory for COCO image file_name paths")
    ap.add_argument("--out-json", type=Path, required=True, help="Output metrics JSON path")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--no-tta", action="store_true", help="Disable horizontal-flip TTA")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    model = HeatmapTracker(num_keypoints=68, backbone=args.backbone, downsample_factor=2, pretrained=False)
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict(sd, strict=False)
    model = model.to(device).eval()

    coco = load_coco(args.coco_json)
    id_to_im = {im["id"]: im for im in coco["images"]}
    mean, std = MEAN.to(device), STD.to(device)

    crops, metas, gts, vis_masks, box_sizes = [], [], [], [], []
    for ann in coco["annotations"]:
        kpts = np.asarray(ann.get("keypoints", []), dtype=np.float64)
        if kpts.size < 68 * 3:
            continue
        kpts = kpts[: 68 * 3].reshape(68, 3)
        vis = kpts[:, 2] == 2
        if not vis.any():
            continue
        im_path = args.image_dir / id_to_im[ann["image_id"]]["file_name"]
        bgr = cv2.imread(str(im_path))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        crop, x0, y0, side = crop_square_context(rgb, ann["bbox"])
        crops.append(crop)
        metas.append((x0, y0, side))
        gts.append(kpts[:, :2])
        vis_masks.append(vis)
        box_sizes.append(float(np.sqrt(max(ann["bbox"][2] * ann["bbox"][3], 1.0))))

    nmes = []
    for s in range(0, len(crops), args.batch_size):
        batch = np.stack(crops[s : s + args.batch_size])
        x = torch.from_numpy(batch).permute(0, 3, 1, 2).float().to(device) / 255.0
        x = (x - mean) / std
        hm_r = model.forward(x)
        kr = decode_heatmaps_subpixel(hm_r, stride=4.0)
        if not args.no_tta:
            hm_f = model.forward(torch.flip(x, dims=[-1]))
            kf = decode_heatmaps_subpixel(hm_f, stride=4.0)
            kf[:, :, 0] = 255.0 - kf[:, :, 0]
            kf = kf[:, COCO68_FLIP, :]
            k256 = 0.5 * (kr + kf)
        else:
            k256 = kr

        for j in range(len(batch)):
            idx = s + j
            x0, y0, side = metas[idx]
            pred_xy = np.column_stack([x0 + k256[j, :, 0] * (side / 256.0), y0 + k256[j, :, 1] * (side / 256.0)])
            vis = vis_masks[idx]
            err = np.linalg.norm(pred_xy[vis] - gts[idx][vis], axis=-1).mean()
            nmes.append(err / box_sizes[idx])

    arr = np.asarray(nmes, dtype=np.float64)
    summary = {
        "framework": "lightning_pose_2.0",
        "backbone": args.backbone,
        "checkpoint": str(args.ckpt),
        "tta": not args.no_tta,
        "n_faces": int(len(arr)),
        "median_nme": float(np.median(arr)),
        "mean_nme": float(np.mean(arr)),
        "iqr_nme": [float(np.percentile(arr, 25)), float(np.percentile(arr, 75))],
        "p95_nme": float(np.percentile(arr, 95)),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
