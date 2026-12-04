# PrimateFace Demo Scripts

CLI demos and utilities for v1.0.0 primate face detection (`RF-DETR-M`, Apache-2.0 default), 68-point facial landmarks (MMPose), 69-genus classification (`ConvNeXt-Small`), and COCO visualization.

![Demos](../docs/visuals/demos.png)

## Setup

```bash
# 1. Default RF-DETR-M face detection (in your activated uv venv with PyTorch installed)
uv pip install -e ".[rfdetr]"

# Optional: MMPose (68-point landmarks) & legacy MMDetection
uv pip install -U openmim "numpy<2.0"
mim install mmengine==0.10.3 --trusted-host download.openmmlab.com --trusted-host pypi.org
mim install "mmcv==2.1.0" --trusted-host download.openmmlab.com --trusted-host pypi.org
mim install "mmdet==3.2.0" --trusted-host download.openmmlab.com --trusted-host pypi.org
mim install "mmpose==1.3.2" --trusted-host download.openmmlab.com --trusted-host pypi.org

# 2. Download SHA-256-verified v1.0.0 weights from Hugging Face (fparodi/primateface-models)
cd demos
python download_models.py                          # Core stack (RF-DETR-M, HRNetV2-W18, RTMPose-M, ConvNeXt-Small, 68->48 RBF)
python download_models.py --include-vitpose        # + ViTPose-L (1.23 GB)
python download_models.py --include-cross-platform # + DLC 3.0.2, Lightning Pose 2.0, SLEAP-NN weights
python download_models.py --include-legacy         # + legacy v0.1.0 Cascade R-CNN comparator
python download_models.py --force                  # Re-download existing files (or --all for everything)
```

## CLI Quick Start

`primateface_demo.py process` defaults `--det-config` to `'rfdetr'`, so `--det-checkpoint primateface_rfdetr_m_v1.0.0.pth` works directly without a config file.

```bash
# Face detection only (RF-DETR-M default)
python primateface_demo.py process --input ateles_000003.jpeg --input-type image \
    --det-checkpoint primateface_rfdetr_m_v1.0.0.pth --output-dir test_output/ --save-viz

# Face detection + 68-point pose estimation (HRNetV2-W18-DARK)
python primateface_demo.py process --input ateles_000003.jpeg --input-type image \
    --det-checkpoint primateface_rfdetr_m_v1.0.0.pth \
    --pose-config mmpose_config.py --pose-checkpoint mmpose_checkpoint.pth \
    --output-dir test_output/ --save-viz --viz-pose

# Video with pose + temporal smoothing
python primateface_demo.py process --input video.mp4 --input-type video \
    --det-checkpoint primateface_rfdetr_m_v1.0.0.pth \
    --pose-config mmpose_config.py --pose-checkpoint mmpose_checkpoint.pth \
    --output-dir results/ --save-viz --viz-pose --smooth

# Batch image directory -> predictions JSON + visualizations
python primateface_demo.py process --input ./images/ --input-type images \
    --det-checkpoint primateface_rfdetr_m_v1.0.0.pth \
    --output-dir results/ --save-predictions --save-viz

# 69-genus classification (native ConvNeXt-Small; supports single crop or directory)
python primateface_demo.py classify --input ateles_000003.jpeg \
    --checkpoint primateface_genus_convnext_s_v1.0.0.pth --min-conf 0.85 --output genus.json

# Visualize COCO annotations
python primateface_demo.py visualize --coco annotations.json \
    --img-dir ./images --output-dir visualizations/ --num-samples 10
```

### Common `process` Options

| Option | Description | Default |
|--------|-------------|---------|
| `--det-config` | `'rfdetr'` for RF-DETR-M, or MMDetection config path | `rfdetr` |
| `--save-viz` / `--viz-pose` | Save visualizations / draw 68-point pose keypoints | `False` |
| `--save-predictions` | Save predictions JSON | `False` |
| `--smooth` | Median + Savitzky-Golay keypoint smoothing (video) | `False` |
| `--bbox-thr` / `--kpt-thr` / `--nms-thr` | Detection / keypoint / NMS thresholds | `0.5` / `0.7` / `0.3` |
| `--device` | CUDA device or `'cpu'` | `cuda:0` |

## Python API

```python
# Recommended high-level API (auto-downloads v1.0.0 models)
import primateface
pf = primateface.PrimateFace()
faces = pf.analyze("ateles_000003.jpeg")

# Low-level processor (explicit checkpoint paths)
from primateface._processor import PrimateFaceProcessor
processor = PrimateFaceProcessor(
    det_config="rfdetr",
    det_checkpoint="primateface_rfdetr_m_v1.0.0.pth",
    pose_config="mmpose_config.py",          # Optional
    pose_checkpoint="mmpose_checkpoint.pth", # Optional
)
results = processor.process_image_directory("ateles_000003.jpeg", save_viz=True)
video_results = processor.process_video("video.mp4", output_dir="results/", save_viz=True)
```

## Directory Overview & Testing

```
demos/
├── primateface_demo.py          # Unified CLI (process, classify, visualize)
├── download_models.py           # SHA-256-verified v1.0.0 model downloader
├── classify_genus.py            # ConvNeXt-Small 69-genus classifier (BSD-3-Clause)
├── train_attribute_heads.py     # Train & run six observable facial-attribute heads
├── visualize_coco_annotations.py # Render COCO bboxes, keypoints, and skeletons
├── model_registry.py            # Re-exports primateface._model_registry
├── ateles_000003.jpeg           # Sample Ateles test image
├── test_demos.py                # Unit tests (run: pytest test_demos.py)
└── notebooks/                   # 5 interactive tutorial notebooks
```

See the [API & CLI Reference](../docs/reference/api.md) and [Tutorial Notebooks](notebooks/) for full documentation.
