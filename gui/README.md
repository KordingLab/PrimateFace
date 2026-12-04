# GUI Module - Interactive Pseudo-Labeling and Refinement

Generate and refine annotations for primate face analysis. Core functionality:
- Multi-framework detection (RF-DETR default Apache-2.0, MMDetection)
- Pose estimation with flexible skeletons
- SAM-based mask refinement
- Interactive annotation GUI
- Parallel GPU processing

![GUI Annotation Interface](../docs/visuals/gui.png)

## Installation

```bash
# Core dependencies
uv pip install -e ".[gui]"

# Optional: SAM support (permissively licensed; no AGPL packages required)
pip install segment-anything
```

## Core Usage

### 1. Generate Annotations

```python
from gui import Detector, PoseEstimator, ImageCOCOConverter

# Initialize models
detector = Detector("mmdet", config_path="det.py", checkpoint_path="det.pth")
pose = PoseEstimator("mmpose", config_path="pose.py", checkpoint_path="pose.pth")

# Process images
converter = ImageCOCOConverter(detector, pose, output_dir="./output")
json_path = converter.process_directory("./images")
```

Or via CLI:
```bash
python -m gui.pseudolabel generate \
    --input ./images --type image \
    --det-checkpoint det.pth \
    --pose-checkpoint pose.pth \
    --output-dir ./output
```

### 2. Process Videos

```python
from gui import VideoCOCOConverter

converter = VideoCOCOConverter(detector, pose, frame_interval=30)
json_path = converter.process_video("./video.mp4")
```

Or via CLI:
```bash
python -m gui.pseudolabel generate \
    --input ./videos --type video \
    --det-checkpoint det.pth \
    --frame-interval 30 \
    --output-dir ./output
```

### 3. Refine Annotations (Coming Soon)

**Note**: Interactive refinement GUI is currently under development.

For now, you can:
- Use the `generate` command with review options
- Edit COCO JSON files directly
- Use third-party annotation tools that support COCO format

## Framework Options

| Framework | Detection | Pose | Use Case |
|-----------|-----------|------|-------|
| `rfdetr` | ✓ | | **Default** (Apache-2.0, fast & accurate) |
| `mmdet` | ✓ | | Legacy MMDetection comparator |
| `mmpose` | | ✓ | **Default** (`ViTPose-L`, `HRNetV2-W18`, `RTMPose-M`) |

## Processing Modes

| Mode | Description | When to Use |
|------|-------------|-------------|
| `generate` | Auto-annotate with models | Initial labeling |
| `detect` | Detection only | Bounding boxes |
| `pose` | Add poses to detections | Keypoint refinement |
| `refine` | Interactive GUI | Manual correction |

## Common Options

| Option | Description | Default |
|--------|-------------|---------|
| `--device` | CUDA device or 'cpu' | cuda:0 |
| `--bbox-thr` | Detection confidence | 0.3 |
| `--nms-thr` | NMS IoU threshold | 0.9 |
| `--max-instances` | Max faces per image | 3 |
| `--kpt-thr` | Keypoint confidence | 0.05 |
| `--frame-interval` | Video frame sampling | 30 |
| `--save-viz` | Save visualizations | False |

## Advanced Features

### Parallel GPU Processing
```bash
python -m gui.pseudolabel generate \
    --input ./videos --type video \
    --det-checkpoint det.pth \
    --gpus 0 1 2 3 \
    --jobs-per-gpu 2
```

### SAM Mask Refinement
```bash
python -m gui.pseudolabel generate \
    --input ./images --type image \
    --det-checkpoint det.pth \
    --sam-checkpoint sam_vit_h.pth
```

### Custom Skeleton from COCO
```bash
python -m gui.pseudolabel generate \
    --input ./images --type image \
    --det-checkpoint det.pth \
    --pose-checkpoint pose.pth \
    --coco-template existing_annotations.json
```

## GUI Controls

### Detection Review
| Key | Action |
|-----|--------|
| `Space` | Accept and next |
| `Delete` | Remove bbox |
| `a` | Add new bbox |
| `r` | Reset |
| `s` | Save progress |
| `←/→` | Navigate |

### Pose Review
| Key | Action |
|-----|--------|
| `Space` | Accept and next |
| `v` | Toggle visibility |
| `1-9` | Set confidence |
| `h` | Toggle skeleton |
| `z/x` | Point size |

## Troubleshooting

### CUDA Out of Memory
- Reduce `--max-instances` (try 1)
- Use `--device cpu` for CPU processing
- Process in smaller batches

### Import Errors
- Verify installation: `pip install -e ".[gui]"`
- Install frameworks: `mim install mmdet mmpose`
- Check Python version (requires 3.8+)

### Detection Issues
- Lower `--bbox-thr` for more detections (try 0.1)
- Adjust `--nms-thr` for overlapping faces (try 0.5)
- Check model compatibility with your species

## Documentation

- **[Pseudo-Labeling & DINOv2 Guide](../docs/guides/annotation-and-selection.md)** - Complete workflow guide
- **[Python API & CLI Reference](../docs/reference/api.md)** - Core API documentation
- **[Main Documentation](https://kordinglab.com/PrimateFace/docs/)** - PrimateFace documentation