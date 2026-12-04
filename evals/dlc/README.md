# DeepLabCut 3.0.2 Training & Evaluation

Train and evaluate [DeepLabCut](https://mlabofai.org/deeplabcut) (PyTorch backend) 68-keypoint primate face models directly from COCO-formatted annotations.

## Pretrained v1.0.0 Checkpoint

The released PrimateFace `v1.0.0` DeepLabCut 3.0.2 RTMPose-M checkpoint (`dlc3_rtmpose_m_v1.0.0.pt`, Apache-2.0 weights / LGPL-3.0 DeepLabCut; `0.62%` median NME on `pose_test.json.gz`, *n* = 15,814 held-out faces) is available on:
- **Hugging Face Models:** [`fparodi/primateface-models`](https://huggingface.co/fparodi/primateface-models) (`v1.0.0/cross_platform/dlc3_rtmpose_m_v1.0.0.pt`)

Download via:
```bash
python demos/download_models.py --include-cross-platform ./models
```

## Quick Start

```bash
# Install DeepLabCut 3.0.2 (PyTorch backend) in an isolated environment
uv pip install "deeplabcut>=3.0.2"

# Train RTMPose-M from a single COCO JSON (auto-splits train/val/test)
python evals/dlc/train_with_coco.py \
    --model_type rtmpose_m \
    --coco_json /path/to/annotations.json \
    --image_dir /path/to/images \
    --output_dir ./dlc_runs/rtmpose_m

# Evaluate a trained run directory on a COCO 68-keypoint test JSON
python evals/dlc/evaluate_nme.py \
    --model_dir ./dlc_runs/rtmpose_m \
    --test_json /path/to/pose_test.json \
    --output_dir ./dlc_eval_metrics
```

## Notes
- For pre-split datasets, pass `--train_json`, `--val_json`, and `--test_json` instead of `--coco_json`. Resume training with `--resume ./dlc_runs/rtmpose_m/snapshot.pt`.
- Supported backbones include `rtmpose_s`/`m`/`x`, `hrnet_w18`/`w32`/`w48`, and `resnet_50`/`101`/`152`; `train_with_coco.py` prints all available backbones at startup.
- `evaluate_nme.py` loads the latest `pose_cfg*.yaml` and `.pt` snapshot in `--model_dir` and reports interocular NME (default `--norm_indices 36 45`).
