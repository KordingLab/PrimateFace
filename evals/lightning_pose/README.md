# Lightning Pose 2.0 Training & Evaluation

Train and evaluate [Lightning Pose 2.0](https://github.com/paninski-lab/lightning-pose) 68-keypoint primate face models on PrimateFace face crops with exact group-disjoint train/validation splits and anatomically symmetric COCO-68 horizontal-flip augmentation.

## Pretrained v1.0.0 Checkpoint

The released PrimateFace `v1.0.0` Lightning Pose 2.0 ResNet-18 checkpoint (`lp2_resnet18_v1.0.0.ckpt`, MIT License; `0.85%` median NME on `pose_test.json.gz`, *n* = 15,814 held-out faces) is available on:
- **Hugging Face Models:** [`fparodi/primateface-models`](https://huggingface.co/fparodi/primateface-models) (`v1.0.0/cross_platform/lp2_resnet18_v1.0.0.ckpt`)

Download via:
```bash
python demos/download_models.py --include-cross-platform ./models
```

## Quick Start

```bash
# Install Lightning Pose 2.0 in an isolated environment
uv pip install "lightning-pose>=2.0.0"

# Train a ResNet-18 68-keypoint model on PrimateFace crops
python evals/lightning_pose/train_lpose_with_coco.py \
    --crops-root /path/to/face_crops \
    --train-csv /path/to/lp_train.csv \
    --val-csv /path/to/lp_val.csv \
    --backbone resnet18 \
    --epochs 25 \
    --out-dir ./lp2_runs/resnet18

# Evaluate a trained checkpoint on a COCO 68-keypoint test JSON (with Flip-TTA)
python evals/lightning_pose/evaluate_lpose_nme.py \
    --ckpt ./models/lp2_resnet18_v1.0.0.ckpt \
    --backbone resnet18 \
    --coco-json /path/to/pose_test.json \
    --image-dir /path/to/images \
    --out-json ./lp2_eval_metrics.json
```

## Notes
- `SymmetricFlipWrapper` performs 50% horizontal flip with exact 68-keypoint left/right channel swapping and sub-cell (`+0.75` stride) heatmap alignment to eliminate horizontal-flip bias.
- `evaluate_lpose_nme.py` decodes 64×64 heatmaps with 2D quadratic subpixel refinement and reports visible-landmark box-normalized NME (`%` of `sqrt(bbox_w * bbox_h)`).
