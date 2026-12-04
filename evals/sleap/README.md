# SLEAP / SLEAP-NN Training & Evaluation

Train and evaluate [SLEAP](https://sleap.ai/) 68-keypoint primate face models from COCO-formatted annotations.

## Pretrained v1.0.0 Checkpoint

The released PrimateFace `v1.0.0` SLEAP-NN (PyTorch) ConvNeXt-Tiny checkpoint (`sleap_convnext_tiny_v1.0.0.ckpt`, BSD-3-Clause; `1.09%` median NME on `pose_test.json.gz`, *n* = 15,814 held-out faces) is available on:
- **Hugging Face Models:** [`fparodi/primateface-models`](https://huggingface.co/fparodi/primateface-models) (`v1.0.0/cross_platform/sleap_convnext_tiny_v1.0.0.ckpt`)

Download via:
```bash
python demos/download_models.py --include-cross-platform ./models
```

## Quick Start (Legacy SLEAP 1.x TensorFlow Helpers)

`train_sleap_with_coco.py` and `evaluate_sleap_nme.py` are legacy SLEAP 1.x (TensorFlow/Keras `.h5`) helper scripts preserved for reproducibility. Set `TRAIN_JSON_PATH`, `VAL_JSON_PATH`, `TEST_JSON_PATH`, and `IMAGE_DIR` at the top of the script before running:

```bash
# Install legacy SLEAP 1.x in an isolated environment (see https://sleap.ai/installation.html)

# List built-in SLEAP 1.x training profiles (running without --profile prints all profiles and exits)
python evals/sleap/train_sleap_with_coco.py

# Convert COCO -> .slp and train with a built-in profile
python evals/sleap/train_sleap_with_coco.py \
    --profile baseline_large_rf.topdown.json \
    --output_dir ./sleap_model \
    --epochs 50 \
    --input-scale 0.5

# Evaluate a trained SLEAP 1.x model directory (positional model_dir; uses TEST_JSON_PATH in script)
python evals/sleap/evaluate_sleap_nme.py ./sleap_model
```

## Notes
- For the `v1.0.0` PyTorch checkpoint (`sleap_convnext_tiny_v1.0.0.ckpt`), use [SLEAP-NN](https://github.com/talmolab/sleap-nn) (`uv pip install sleap-nn`).
- Legacy `train_sleap_with_coco.py` caches filtered RGB COCO JSONs (`*.filtered.json`) alongside the input files; pass `--force-filter` to rebuild, `--preload` to cache in RAM, or `--limit-images N` for smoke tests.
- Built-in SLEAP 1.x profiles combine receptive field (`small_rf`, `medium_rf`, `large_rf`) and head type (`topdown`, `bottomup`, `single`, `centroid`).
