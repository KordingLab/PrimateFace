# PrimateFace Evaluation

Comprehensive evaluation tools for pose estimation models across multiple frameworks.

To evaluate PrimateFace, we trained face detection models in RF-DETR and MMDetection, and 68-point facial landmark models across four open-source pose frameworks: MMPose, DeepLabCut 3.0.2, Lightning Pose 2.0, and SLEAP-NN.

We evaluated detection models using COCO average precision (AP@0.50:0.95, AP@0.50, AP@0.75) and landmark models using visible-landmark normalized mean error (NME, % of face size).

This directory contains evaluation scripts and training recipes for [DeepLabCut 3.0.2](dlc/README.md), [Lightning Pose 2.0](lightning_pose/README.md), and [SLEAP-NN](sleap/README.md) from COCO-formatted data, plus an off-the-shelf human-detector baseline scorer (`score_scrfd_canonical_test.py`).

## Overview

The `evals/` directory provides code for:
- Training 68-point pose models across DeepLabCut 3.0.2, Lightning Pose 2.0, and SLEAP-NN (MMPose configs live in `configs/release_v1.0.0/`)
- Evaluating detection and landmark performance with standard metrics (COCO AP, visible-landmark NME)

## Module Structure

```
evals/
├── core/                         # Core utilities (metrics, models, visualization)
├── constants.py                  # Configuration and defaults
├── dlc/                          # DeepLabCut 3.0.2 COCO training & NME evaluation
├── lightning_pose/               # Lightning Pose 2.0 training & subpixel NME evaluation
├── sleap/                        # SLEAP-NN COCO training & NME evaluation
├── compare_det_models.py         # Detection model comparison
├── compare_pose_models.py        # Pose model qualitative grid comparison
├── eval_genera.py                # Per-genus quantitative evaluation
├── score_scrfd_canonical_test.py # Off-the-shelf human face detector (SCRFD-10G) scorer
├── plot_genus_distribution.py    # Genus & superfamily distribution plots
└── visualize_eval_results.py     # Metric summary visualizations
```

## Quick Start

### Installation

```bash
# Core dependencies (already in environment.yml)
conda env create -f ../environment.yml
conda activate primateface

# Framework-specific (install as needed)
# - MMPose/MMDetection: See demos/README.md
# - DeepLabCut: https://github.com/DeepLabCut/DeepLabCut
# - SLEAP: https://sleap.ai/installation.html
```

### Basic Usage

```bash
# Qualitative Comparison
# Face detection evaluation
python compare_det_models.py \
    --coco path/to/test_annotations.json \
    --model-config path/to/config.py \
    --model-checkpoint path/to/model.pth \
    --output results/detection_eval.json

# Face pose estimation evaluation  
python compare_pose_models.py \
    --coco path/to/test_annotations.json \
    --det-config path/to/det_config.py \
    --det-checkpoint path/to/det_model.pth \
    --pose-config path/to/pose_config.py \
    --pose-checkpoint path/to/pose_model.pth \
    --output results/pose_eval.json

# Per-Genus Quantitative Evaluation
python eval_genera.py \
    --predictions path/to/predictions.json \
    --annotations path/to/annotations.json \
    --output results/genus_metrics.json

# Genus Distribution
python plot_genus_distribution.py \
    --annotations path/to/annotations.json \
    --output genus_distribution.png
```


### Human Dataset Benchmarks

We also benchmarked PrimateFace (non-human primates) models against human benchmarks, including WIDERFACE, a popular human face detection dataset, and COCO-WholeBody-Face, a whole-body dataset containing human facial landmark data.

For these benchmarks, we trained and evaluated all models in mmdetection (WIDERFace) and mmpose (COCO-WholeBody-Face).



## Evaluation Metrics

### Mean Average Precision (mAP) for face detection
For detection evaluation:

```python
from evals import MetricsCalculator

calculator = MetricsCalculator()
# Note: mAP calculation is performed via framework-specific scripts
```

### Normalized Mean Error (NME) for facial landmark estimation
Measures average keypoint localization error normalized by a reference distance.

```python
from evals import NMECalculator

calculator = NMECalculator(normalize_by='bbox')  # or 'interocular'
nme = calculator.calculate(predictions, ground_truth, bboxes)
```


<!-- ## Configuration

All models are configured via YAML/JSON files to avoid hardcoded paths:

```yaml
# model_config.yaml
name: pf_hrnet_68kpt
framework: mmpose
config_path: configs/hrnet_w32_primateface.py
checkpoint_path: checkpoints/pf_hrnet_best.pth
device: cuda:0
additional_params:
  bbox_thr: 0.3
  kpt_thr: 0.3
``` -->

## Canonical v1.0.0 Model Zoo Benchmarks

Pretrained `v1.0.0` models are hosted on [Hugging Face (`fparodi/primateface-models`)](https://huggingface.co/fparodi/primateface-models):

| Model (`v1.0.0`) | Framework | Split | Metric |
|---|---|---|---|
| `primateface_rfdetr_m_v1.0.0.pth` | RF-DETR | `det_test` (*n* = 23,897) | AP 0.670 / AP@0.50 0.961 |
| `primateface_vitpose_l_v1.0.0.pth` | MMPose | `pose_test` (*n* = 15,814) | 0.58% median NME |
| `dlc3_rtmpose_m_v1.0.0.pt` | DeepLabCut 3.0.2 | `pose_test` (*n* = 15,814) | 0.62% median NME |
| `primateface_rtmpose_m_v1.0.0.pth` | MMPose | `pose_test` (*n* = 15,814) | 0.71% median NME |
| `primateface_hrnet_w18_v1.0.0.pth` | MMPose | `pose_test` (*n* = 15,814) | 0.85% median NME |
| `lp2_resnet18_v1.0.0.ckpt` | Lightning Pose 2.0 | `pose_test` (*n* = 15,814) | 0.85% median NME |
| `sleap_convnext_tiny_v1.0.0.ckpt` | SLEAP-NN | `pose_test` (*n* = 15,814) | 1.09% median NME |

## Testing

Run the test suite:

```bash
python -m pytest evals/test_evals.py -v
```

## Best Practices

- Use configuration files instead of hardcoded paths
- Store model configs in YAML/JSON for reproducibility
<!-- - Use the unified `ModelConfig` and `ModelManager` classes -->
- Leverage batch processing for efficient evaluation