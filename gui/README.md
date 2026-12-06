# GUI Module — Pseudo-Labeling & COCO Generation

Generate COCO-format face and 68-point landmark annotations from images and videos using `RF-DETR-M` (Apache-2.0 default), legacy MMDetection, MMPose, optional SAM mask refinement, and multi-GPU video processing.

![GUI Annotation Interface](../docs/visuals/gui.png)

## Installation

Requires Python 3.10+ (`>=3.9`) with PyTorch installed (see root [README](../README.md)):

```bash
pip install "primateface[rfdetr,gui]"  # Default RF-DETR-M detector + GUI dependencies
pip install segment-anything           # Optional: SAM mask refinement (Apache-2.0)
```

For MMPose 68-point landmarks (or legacy MMDetection), follow the setup steps in [`demos/README.md`](../demos/README.md).

## Usage

### Python API

```python
from gui import Detector, PoseEstimator, ImageCOCOConverter, VideoCOCOConverter

detector = Detector("rfdetr", checkpoint_path="primateface_rfdetr_m_v1.0.0.pth")
pose = PoseEstimator("mmpose", config_path="mmpose_config.py", checkpoint_path="mmpose_checkpoint.pth")

# Images -> COCO JSON
img_converter = ImageCOCOConverter(detector, pose, output_dir="./output")
img_json = img_converter.process_directory("./images")

# Video -> COCO JSON (every 30th frame)
vid_converter = VideoCOCOConverter(detector, pose, output_dir="./output", frame_interval=30)
vid_json = vid_converter.process_video("./video.mp4")
```

### CLI (`python -m gui.pseudolabel`)

`--framework` defaults to `rfdetr`; MMPose requires both `--pose-config` and `--pose-checkpoint`.

```bash
# Images: RF-DETR-M detection + MMPose 68-point landmarks
python -m gui.pseudolabel generate \
    --input ./images --type image \
    --det-checkpoint primateface_rfdetr_m_v1.0.0.pth \
    --pose-config mmpose_config.py \
    --pose-checkpoint mmpose_checkpoint.pth \
    --output-dir ./output

# Videos: detection every 30 frames
python -m gui.pseudolabel generate \
    --input ./videos --type video \
    --det-checkpoint primateface_rfdetr_m_v1.0.0.pth \
    --frame-interval 30 \
    --output-dir ./output
```

### Advanced CLI Options

```bash
# Multi-GPU video processing
python -m gui.pseudolabel generate \
    --input ./videos --type video \
    --det-checkpoint primateface_rfdetr_m_v1.0.0.pth \
    --gpus 0 1 --jobs-per-gpu 2 --output-dir ./output

# SAM mask refinement
python -m gui.pseudolabel generate \
    --input ./images --type image \
    --det-checkpoint primateface_rfdetr_m_v1.0.0.pth \
    --sam-checkpoint sam_vit_h.pth --output-dir ./output

# Custom skeleton copied from an existing COCO file
python -m gui.pseudolabel generate \
    --input ./images --type image \
    --det-checkpoint primateface_rfdetr_m_v1.0.0.pth \
    --pose-config mmpose_config.py --pose-checkpoint mmpose_checkpoint.pth \
    --coco-template existing_annotations.json --output-dir ./output
```

## Reference

### Frameworks & Modes

| Mode | Description | Frameworks (`--framework` / `--pose-framework`) |
|------|-------------|------------------------------------------------|
| `generate` | Auto-annotate images or videos (det + optional pose/SAM) | Det: `rfdetr` (default), `mmdet` (legacy) |
| `detect` | Bounding-box detection only | Pose: `mmpose` (`ViTPose-L`, `RTMPose-M`, `HRNetV2-W18`) |
| `pose` | Add poses to an existing detection COCO JSON | |
| `refine` | Interactive annotation refinement **(WIP)** | *In progress — use `--save-viz`, CVAT, or Label Studio for manual edits.* |

### Common `generate` Options

| Option | Description | Default |
|--------|-------------|---------|
| `--device` | CUDA device or `'cpu'` | `cuda:0` |
| `--bbox-thr` / `--nms-thr` | Detection confidence / NMS IoU threshold | `0.3` / `0.9` |
| `--max-instances` | Max faces per image | `3` |
| `--kpt-thr` | Keypoint confidence threshold | `0.05` |
| `--frame-interval` | Video frame sampling interval | `30` |
| `--save-viz` | Save visualization images | `False` |

See the [Annotation & Selection Guide](../docs/guides/annotation-and-selection.md) and [API Reference](../docs/reference/api.md) for full workflows.
