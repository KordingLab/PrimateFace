#!/usr/bin/env python3
"""Convert 68-keypoint COCO annotations to 48-keypoint schema using PrimateFace v1.0.0 Procrustes RBF converter."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from procrustes_krr_converter import ProcrustesRBFConverter


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert COCO 68-kpt JSON to 48-kpt JSON (PrimateFace v1.0.0)")
    ap.add_argument("--model-path", type=Path, required=True, help="Path to primateface_68to48_procrustes_krr_v1.0.0.npz")
    ap.add_argument("--coco-json", type=Path, required=True, help="Input 68-point COCO annotations JSON")
    ap.add_argument("--image-dir", type=Path, required=True, help="Directory containing source images")
    ap.add_argument("--output-dir", type=Path, required=True, help="Directory for converted JSON and optional overlays")
    ap.add_argument("--output-coco-json", type=str, default="annotations_48kpts.json")
    ap.add_argument("--save-png", action="store_true", help="Save visual comparison overlays")
    ap.add_argument("--max-viz", type=int, default=12, help="Maximum overlays to save when --save-png is set")
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    conv = ProcrustesRBFConverter.load(args.model_path)
    coco = json.loads(args.coco_json.read_text())

    id_to_img = {im["id"]: im for im in coco.get("images", [])}
    new_anns = []
    viz_saved = 0

    for ann in coco.get("annotations", []):
        kpts = ann.get("keypoints", [])
        if len(kpts) < 68 * 3:
            continue
        arr = np.asarray(kpts[: 68 * 3], dtype=np.float64).reshape(68, 3)
        k68_xy = arr[:, :2]
        k48_xy = conv.predict(k68_xy)
        k48_flat = []
        for x, y in k48_xy:
            k48_flat.extend([round(float(x), 2), round(float(y), 2), 2])
        new_ann = dict(ann)
        new_ann["keypoints"] = k48_flat
        new_ann["num_keypoints"] = 48
        new_anns.append(new_ann)

        if args.save_png and viz_saved < args.max_viz:
            im_info = id_to_img.get(ann["image_id"])
            if im_info:
                img_path = args.image_dir / Path(im_info["file_name"]).name
                if img_path.is_file():
                    im = Image.open(img_path).convert("RGB")
                    fig, ax = plt.subplots(figsize=(6, 6), dpi=120)
                    ax.imshow(im)
                    ax.scatter(k68_xy[:, 0], k68_xy[:, 1], s=10, c="#00E5FF", label="68-pt input", alpha=0.75)
                    ax.scatter(k48_xy[:, 0], k48_xy[:, 1], s=16, c="#FF4081", marker="x", label="48-pt converted")
                    ax.axis("off")
                    ax.legend(loc="lower left", fontsize=8)
                    plt.tight_layout(pad=0.2)
                    fig.savefig(args.output_dir / f"{img_path.stem}_48kpts.png", bbox_inches="tight")
                    plt.close(fig)
                    viz_saved += 1

    out_coco = dict(coco)
    out_coco["annotations"] = new_anns
    for cat in out_coco.get("categories", []):
        cat["keypoints"] = [f"kpt_{i:02d}" for i in range(48)]
        cat["skeleton"] = []

    out_path = args.output_dir / args.output_coco_json
    out_path.write_text(json.dumps(out_coco, indent=2) + "\n")
    print(f"Converted {len(new_anns)} annotations (68->48) -> {out_path} ({viz_saved} overlays saved)")


if __name__ == "__main__":
    main()
