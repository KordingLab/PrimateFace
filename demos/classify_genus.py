#!/usr/bin/env python3
"""Native PrimateFace v1.0.0 69-Genus Classifier (ConvNeXt-Small, BSD-3-Clause).

Replaces legacy VLM prompting (SmolVLM / InternVL2-2B) with the calibrated
PrimateFace v1.0.0 ConvNeXt-Small classifier trained on watermark-scrubbed
real primate faces (96.0% Top-1 across 11,149 held-out faces, 98.8% Top-5,
97.6% independent-ID Top-1, 0.946 Macro-F1 across 55 well-sampled genera,
ECE = 0.014 after temperature scaling).

Usage:
    # Single face crop or image
    python classify_genus.py image.jpg --checkpoint primateface_genus_convnext_s_v1.0.0.pth

    # Directory -> COCO-formatted JSON with calibrated confidence & abstention
    python classify_genus.py ./crops/ output.json \
        --checkpoint primateface_genus_convnext_s_v1.0.0.pth --min-conf 0.85
"""
from __future__ import annotations

import argparse
import json
import pathlib
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models as tvm

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


class PrimateGenusClassifier:
    """Calibrated ConvNeXt-Small 69-genus primate face classifier (BSD-3-Clause)."""

    def __init__(
        self,
        checkpoint_path: Union[str, pathlib.Path],
        device: Optional[str] = None,
    ) -> None:
        self.checkpoint_path = pathlib.Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)

        self.arch: str = str(ckpt.get("arch", "convnext_small"))
        self.genera: List[str] = list(ckpt["genera"])
        self.temperature: float = float(ckpt.get("temperature", 1.0))
        self.input_size: int = int(ckpt.get("input_size", 224))

        if self.arch == "convnext_small":
            model = tvm.convnext_small(weights=None)
        elif self.arch == "convnext_tiny":
            model = tvm.convnext_tiny(weights=None)
        else:
            raise ValueError(f"Unsupported architecture in checkpoint: {self.arch}")

        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(in_features, len(self.genera))
        model.load_state_dict(ckpt["state_dict"], strict=True)
        self.model = model.to(self.device).eval()

    def _preprocess(self, image: Image.Image) -> torch.Tensor:
        rgb = image.convert("RGB").resize(
            (self.input_size, self.input_size), Image.Resampling.BILINEAR
        )
        arr = np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(arr).unsqueeze(0)

    @torch.inference_mode()
    def predict(
        self,
        image: Image.Image,
        top_k: int = 5,
        min_conf: float = 0.0,
    ) -> Dict[str, Any]:
        """Predict genus with temperature-calibrated probabilities."""
        x = self._preprocess(image).to(self.device)
        logits = self.model(x)
        probs = F.softmax(logits / max(self.temperature, 1e-6), dim=1)[0].cpu().numpy()

        k = min(top_k, len(self.genera))
        order = np.argsort(-probs)[:k]
        top_preds = [
            {"genus": self.genera[int(i)], "confidence": round(float(probs[int(i)]), 4)}
            for i in order
        ]
        best_genus = top_preds[0]["genus"]
        best_conf = top_preds[0]["confidence"]
        abstained = best_conf < min_conf
        return {
            "genus": "Uncertain" if abstained else best_genus,
            "top1_genus": best_genus,
            "confidence": best_conf,
            "abstained": abstained,
            "top_k": top_preds,
        }

    def classify_image(
        self,
        image_path: Union[str, pathlib.Path],
        top_k: int = 5,
        min_conf: float = 0.0,
    ) -> Dict[str, Any]:
        img_path = pathlib.Path(image_path)
        if not img_path.exists():
            return {"error": f"Image not found: {img_path}", "genus": "Unknown", "confidence": 0.0}
        with Image.open(img_path) as im:
            return self.predict(im, top_k=top_k, min_conf=min_conf)

    def process_directory(
        self,
        directory_path: Union[str, pathlib.Path],
        top_k: int = 5,
        min_conf: float = 0.0,
    ) -> Dict[str, Dict[str, Any]]:
        dir_path = pathlib.Path(directory_path)
        if not dir_path.is_dir():
            raise FileNotFoundError(f"Directory not found: {directory_path}")

        image_files = sorted(
            f for f in dir_path.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
        )
        results: Dict[str, Dict[str, Any]] = {}
        for img_file in image_files:
            res = self.classify_image(img_file, top_k=top_k, min_conf=min_conf)
            results[img_file.name] = res
            print(f"{img_file.name}: {res['genus']} (conf={res['confidence']:.3f})")
        return results


def create_coco_output(
    classifications: Dict[str, Dict[str, Any]],
    image_dir: pathlib.Path,
    genera: List[str],
) -> Dict[str, Any]:
    """Create COCO-formatted output from calibrated genus predictions."""
    genus_to_id = {g: i for i, g in enumerate(genera, 1)}
    coco_output: Dict[str, Any] = {
        "info": {
            "description": "PrimateFace v1.0.0 Native ConvNeXt-Small 69-Genus Classification Results",
            "version": "1.0.0",
            "year": datetime.now().year,
            "date_created": datetime.now().isoformat(),
        },
        "images": [],
        "annotations": [],
        "categories": [
            {"id": i, "name": g, "supercategory": "primate"}
            for i, g in enumerate(genera, 1)
        ],
    }

    for img_id, (img_name, res) in enumerate(classifications.items(), 1):
        img_path = image_dir / img_name
        if img_path.exists():
            with Image.open(img_path) as im:
                width, height = im.size
        else:
            width, height = 0, 0
        coco_output["images"].append(
            {"id": img_id, "file_name": img_name, "width": width, "height": height}
        )
        genus = res.get("genus", "Unknown")
        coco_output["annotations"].append(
            {
                "id": img_id,
                "image_id": img_id,
                "category_id": genus_to_id.get(genus, 0),
                "genus": genus,
                "top1_genus": res.get("top1_genus", genus),
                "score": float(res.get("confidence", 0.0)),
                "abstained": bool(res.get("abstained", False)),
                "top_k": res.get("top_k", []),
            }
        )
    return coco_output


def main() -> int:
    parser = argparse.ArgumentParser(
        description="PrimateFace v1.0.0 Native 69-Genus Classifier (ConvNeXt-Small, BSD-3-Clause)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("input", help="Path to face crop image file or directory")
    parser.add_argument("output", nargs="?", help="Optional output JSON file")
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to primateface_genus_convnext_s_v1.0.0.pth checkpoint",
    )
    parser.add_argument(
        "--min-conf",
        type=float,
        default=0.0,
        help="Abstain as 'Uncertain' below this calibrated confidence (e.g. 0.85)",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Number of top predictions to return")
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device (default: auto-detect)",
    )
    args = parser.parse_args()

    clf = PrimateGenusClassifier(args.checkpoint, device=args.device)
    input_path = pathlib.Path(args.input)

    if input_path.is_file():
        res = clf.classify_image(input_path, top_k=args.top_k, min_conf=args.min_conf)
        print(f"Image: {input_path.name} -> {res['genus']} (conf={res['confidence']:.4f})")
        for item in res.get("top_k", [])[:3]:
            print(f"  - {item['genus']}: {item['confidence']:.4f}")
        if args.output:
            pathlib.Path(args.output).write_text(
                json.dumps({"image": str(input_path), **res}, indent=2) + "\n"
            )
    elif input_path.is_dir():
        results = clf.process_directory(input_path, top_k=args.top_k, min_conf=args.min_conf)
        if args.output:
            coco = create_coco_output(results, input_path, clf.genera)
            pathlib.Path(args.output).write_text(json.dumps(coco, indent=2) + "\n")
            print(f"Saved COCO output to {args.output}")
    else:
        raise FileNotFoundError(f"Input path does not exist: {input_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
