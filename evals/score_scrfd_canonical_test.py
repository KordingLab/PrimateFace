#!/usr/bin/env python3
"""Evaluate an off-the-shelf human face detector (e.g., InsightFace SCRFD-10G) on PrimateFace det_test.

Computes COCO bbox AP/AP50/AP75 plus greedy-matched recall and precision across
confidence (0.30, 0.50) and IoU (0.50, 0.30, 0.10) operating points, stratified
by primate superfamily.

Usage:
    python evals/score_scrfd_canonical_test.py \
        --preds-parquet scrfd_preds.parquet \
        --gt-json det_test.json.gz \
        --out-json scrfd_test_metrics.json
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import gzip
import io
import json
from pathlib import Path

import pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def greedy_match(gts, preds, iou_thr: float) -> tuple[int, int]:
    """Score-ordered greedy matching; each GT matched to its highest-IoU unused prediction."""
    preds = sorted(preds, key=lambda p: -p[4])
    used, tp = set(), 0
    for g in gts:
        best, best_iou = None, iou_thr
        for j, p in enumerate(preds):
            if j in used:
                continue
            val = box_iou(g, p[:4])
            if val >= best_iou:
                best, best_iou = j, val
        if best is not None:
            used.add(best)
            tp += 1
    return tp, len(preds) - len(used)


def load_json(path: Path) -> dict:
    if str(path).endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(path.read_text())


def main() -> None:
    ap = argparse.ArgumentParser(description="Score human face detector predictions on PrimateFace det_test")
    ap.add_argument("--preds-parquet", type=Path, required=True, help="Parquet with image_key, k, hx1..hy2, hscore")
    ap.add_argument("--gt-json", type=Path, required=True, help="Canonical det_test.json or det_test.json.gz")
    ap.add_argument("--out-json", type=Path, required=True, help="Output metrics JSON path")
    ap.add_argument("--detector-name", default="InsightFace SCRFD-10G (det_10g)")
    args = ap.parse_args()

    det = pd.read_parquet(args.preds_parquet)
    seen = set(det["image_key"])
    det = det[det["k"] >= 0]
    gt = load_json(args.gt_json)

    images = [im for im in gt["images"] if im["image_key"] in seen]
    keep_ids = {im["id"] for im in images}
    skipped = [im["image_key"] for im in gt["images"] if im["image_key"] not in seen]
    anns = [a for a in gt["annotations"] if a["image_id"] in keep_ids]

    preds_by_key = collections.defaultdict(list)
    for r in det.itertuples():
        preds_by_key[r.image_key].append((r.hx1, r.hy1, r.hx2 - r.hx1, r.hy2 - r.hy1, float(r.hscore)))
    gt_by_id = collections.defaultdict(list)
    for a in anns:
        gt_by_id[a["image_id"]].append(a["bbox"])

    op = {}
    for conf in (0.30, 0.50):
        for iou_thr in (0.50, 0.30, 0.10):
            tp = fp = n = 0
            sf_tp, sf_n = collections.Counter(), collections.Counter()
            for im in images:
                g = gt_by_id[im["id"]]
                p = [x for x in preds_by_key[im["image_key"]] if x[4] >= conf]
                t, f = greedy_match(g, p, iou_thr)
                tp, fp, n = tp + t, fp + f, n + len(g)
                sf = im.get("superfamily", "unknown")
                sf_tp[sf] += t
                sf_n[sf] += len(g)
            op[f"conf{conf:.2f}_iou{iou_thr:.2f}"] = {
                "recall": tp / max(n, 1),
                "precision": tp / max(tp + fp, 1),
                "tp": tp,
                "fp": fp,
                "n_gt": n,
                "recall_by_superfamily": {k: sf_tp[k] / sf_n[k] for k in sorted(sf_n)},
                "n_gt_by_superfamily": dict(sorted(sf_n.items())),
            }

    coco_gt = {
        "images": [{k: im[k] for k in ("id", "width", "height")} for im in images],
        "annotations": [dict(a, iscrowd=a.get("iscrowd", 0), area=a["bbox"][2] * a["bbox"][3]) for a in anns],
        "categories": gt["categories"],
    }
    key_to_id = {im["image_key"]: im["id"] for im in images}
    dts = [
        {"image_id": key_to_id[k], "category_id": gt["categories"][0]["id"], "bbox": list(p[:4]), "score": p[4]}
        for k, ps in preds_by_key.items()
        if k in key_to_id
        for p in ps
    ]
    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO()
        cg.dataset = coco_gt
        cg.createIndex()
        cd = cg.loadRes(dts)
        ev = COCOeval(cg, cd, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    coco = {"AP": float(ev.stats[0]), "AP50": float(ev.stats[1]), "AP75": float(ev.stats[2])}

    out = {
        "detector": args.detector_name,
        "n_test_images_total": len(gt["images"]),
        "n_images_scored": len(images),
        "n_faces_scored": len(anns),
        "n_images_not_processed": len(skipped),
        "coco_from_dets_ge_0.30": coco,
        "operating_points": op,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"coco": coco, "r50": op["conf0.50_iou0.50"]["recall"], "r50_iou0.10": op["conf0.50_iou0.10"]["recall"]}, indent=2))


if __name__ == "__main__":
    main()
