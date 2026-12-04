# PrimateFace Evaluation

Evaluation utilities and cross-framework training recipes for primate face detection (COCO AP@0.50:0.95, AP@0.50, AP@0.75) and 68-point facial landmark estimation (visible-landmark NME, % of face size).

## Canonical `v1.0.0` Model Zoo Benchmarks

Pretrained `v1.0.0` models are hosted on [Hugging Face (`fparodi/primateface-models`)](https://huggingface.co/fparodi/primateface-models) (download via `python demos/download_models.py`; add `--include-vitpose` or `--include-cross-platform` as needed):

| Model (`v1.0.0`) | Framework | Split | Metric |
|---|---|---|---|
| `primateface_rfdetr_m_v1.0.0.pth` | RF-DETR | `det_test` (*n* = 23,897) | AP 0.670 / AP@0.50 0.961 |
| `primateface_vitpose_l_v1.0.0.pth` | MMPose | `pose_test` (*n* = 15,814) | 0.58% median NME |
| `dlc3_rtmpose_m_v1.0.0.pt` | DeepLabCut 3.0.2 | `pose_test` (*n* = 15,814) | 0.62% median NME |
| `primateface_rtmpose_m_v1.0.0.pth` | MMPose | `pose_test` (*n* = 15,814) | 0.71% median NME |
| `primateface_hrnet_w18_v1.0.0.pth` | MMPose | `pose_test` (*n* = 15,814) | 0.85% median NME |
| `lp2_resnet18_v1.0.0.ckpt` | Lightning Pose 2.0 | `pose_test` (*n* = 15,814) | 0.85% median NME |
| `sleap_convnext_tiny_v1.0.0.ckpt` | SLEAP-NN | `pose_test` (*n* = 15,814) | 1.09% median NME |

## Framework Guides & Layout

- **[DeepLabCut 3.0.2](dlc/README.md)** (`evals/dlc/`) · **[Lightning Pose 2.0](lightning_pose/README.md)** (`evals/lightning_pose/`) · **[SLEAP / SLEAP-NN](sleap/README.md)** (`evals/sleap/`) · **[Demos & MMPose/RF-DETR Setup](../demos/README.md)** (`configs/release_v1.0.0/`)
- Core utilities: `core/` (NME, PCK, OKS, model loaders, plotting), `constants.py`, `visualize_eval_results.py`

## Installation

```bash
uv pip install -e .
```

Install framework-specific extras in isolated environments as needed using the guides above.

## Usage

```bash
# Score off-the-shelf human detector predictions (e.g., SCRFD-10G) on canonical det_test
python evals/score_scrfd_canonical_test.py \
    --preds-parquet scrfd_preds.parquet \
    --gt-json det_test.json.gz \
    --out-json results/scrfd_test_metrics.json

# Qualitative detection comparison grid (Primate MMDet vs Human MMDet; add --model-type all for GroundingDINO)
python evals/compare_det_models.py \
    --coco path/to/test_annotations.json \
    --mmdet-primate-config path/to/primate_det_config.py \
    --mmdet-primate-checkpoint path/to/primate_det.pth \
    --mmdet-human-config path/to/human_det_config.py \
    --mmdet-human-checkpoint path/to/human_det.pth \
    --model-type mmdet \
    --output results/det_grid/

# Qualitative pose comparison grid (saves .svg or .pdf; pass --inputs video.mp4 for video mode)
python evals/compare_pose_models.py \
    --coco path/to/test_annotations.json \
    --det-config path/to/det_config.py \
    --det-checkpoint path/to/det_model.pth \
    --pose-config path/to/pose_config.py \
    --pose-checkpoint path/to/pose_model.pth \
    --output results/pose_comparison.svg

# Per-genus quantitative detection (mAP) & pose (NME) evaluation
python evals/eval_genera.py \
    --label-csv path/to/genera.csv \
    --coco-json path/to/test_annotations.json \
    --images-dir path/to/images/ \
    --det-config path/to/det_config.py \
    --det-checkpoint path/to/det_model.pth \
    --pose-config path/to/pose_config.py \
    --pose-checkpoint path/to/pose_model.pth \
    --output-dir results/genus_eval/

# Plot genus and superfamily sample distribution (SVG)
python evals/plot_genus_distribution.py \
    --count-csv evals/genus_count.csv \
    --label-csv path/to/genera.csv \
    --output results/genus_distribution.svg
```

Human benchmark comparators (WIDERFace detection and COCO-WholeBody-Face landmarks) are trained and evaluated via MMDetection and MMPose configs.

## Python Metrics API & Tests

```python
from evals import NMECalculator

calculator = NMECalculator(normalize_by="bbox")  # or "interocular"
nme = calculator.calculate(predictions, ground_truth, bboxes)
```

```bash
python -m pytest evals/test_evals.py -v
```
