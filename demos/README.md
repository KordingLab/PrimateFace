# PrimateFace Demo Scripts

Quick-start demos for primate face detection, pose estimation, and analysis.

## Framework Requirements

**IMPORTANT**: These CLI demos use **MMDetection and MMPose** frameworks. For Apache-2.0 **RF-DETR-M** face detection, use the `primateface` Python API or GUI (`framework="rfdetr"`).

![Demos](../docs/visuals/demos.png)

## Quick Start with OpenMMLab

### 1. Install Dependencies

```bash
# After activating your uv virtual environment and installing torch:
uv pip install -U openmim "numpy<2.0"

# Install MMDetection/MMPose (SSL cert. workaround included)
mim install mmengine==0.10.3 --trusted-host download.openmmlab.com --trusted-host pypi.org
mim install "mmcv==2.1.0" --trusted-host download.openmmlab.com --trusted-host pypi.org
mim install "mmdet==3.2.0" --trusted-host download.openmmlab.com --trusted-host pypi.org
mim install "mmpose==1.3.2" --trusted-host download.openmmlab.com --trusted-host pypi.org
```

### 2. Download pretrained models

Models are hosted on [HuggingFace](https://huggingface.co/fparodi/primateface-models) and download automatically in notebooks. To download manually:

```bash
cd demos
python download_models.py  # Downloads to current directory
python download_models.py --force  # Re-download existing files
```

Or from Python:

```python
from demos.notebooks.notebook_utils import download_models_hf
from pathlib import Path
download_models_hf(Path("demos/"))
```

### 3. Run face detection and face landmark estimation examples

```bash
# Face Detection Only (no pose models provided)
python primateface_demo.py process --input ateles_000003.jpeg \
    --input-type image \
    --det-config mmdet_config.py \
    --det-checkpoint mmdet_checkpoint.pth \
    --output-dir test_output/ \
    --save-viz

# Face Detection + Pose Estimation  
python primateface_demo.py process --input ateles_000003.jpeg \
    --input-type image \
    --det-config mmdet_config.py \
    --det-checkpoint mmdet_checkpoint.pth \
    --pose-config mmpose_config.py \
    --pose-checkpoint mmpose_checkpoint.pth \
    --output-dir test_output/ \
    --save-viz

# Video Processing with Smoothing
python primateface_demo.py process --input video.mp4 \
    --input-type video \
    --det-config mmdet_config.py \
    --det-checkpoint mmdet_checkpoint.pth \
    --pose-config mmpose_config.py \
    --pose-checkpoint mmpose_checkpoint.pth \
    --output-dir results/ \
    --save-viz --smooth

# Batch Process Image Directory
python primateface_demo.py process --input ./images/ \
    --input-type images \
    --det-config mmdet_config.py \
    --det-checkpoint mmdet_checkpoint.pth \
    --output-dir results/ \
    --save-predictions --save-viz
```

## Key Features

- **Automatic mode detection**: Runs detection-only if no pose models provided
- **Temporal smoothing**: Stabilize keypoints in videos with `--smooth`
- **Batch processing**: Process entire directories efficiently
- **Multiple formats**: Outputs COCO JSON + visualizations
- **GPU acceleration**: CUDA support with CPU fallback

## Common Options

| Option | Description | Default |
|--------|-------------|---------|
| `--save-viz` | Save visualizations | False |
| `--save-predictions` | Save COCO JSON | False |
| `--smooth` | Apply temporal smoothing (video) | False |
| `--bbox-thr` | Detection threshold | 0.5 |
| `--kpt-thr` | Keypoint threshold | 0.7 |
| `--device` | CUDA device or 'cpu' | cuda:0 |

## Python API

```python
from demos import PrimateFaceProcessor

# Initialize processor
processor = PrimateFaceProcessor(
    det_config="mmdet_config.py",
    det_checkpoint="mmdet_checkpoint.pth",
    pose_config="mmpose_config.py",  # Optional
    pose_checkpoint="mmpose_checkpoint.pth"  # Optional
)

# Process image
results = processor.process_image("primate.jpg", save_viz=True)

# Process video
results = processor.process_video("video.mp4", output_dir="results/")
```

## Documentation

- **[Python API & CLI Reference](../docs/reference/api.md)** - Complete API documentation and CLI flags
- **[Interactive Tutorials](notebooks/)** - Jupyter notebooks with examples
- **[Main Documentation](https://kordinglab.com/PrimateFace/docs/)** - Complete PrimateFace documentation

## Troubleshooting

### CUDA Out of Memory
- Use `--device cpu` or reduce batch size
- Process videos in chunks for long sequences

### Import Errors  
- Verify environment: `conda activate primateface`
- Check installation: `python -c "import mmdet; import mmpose"`

### Model Loading Issues
- Run `python download_models.py` to get models
- Verify file paths and permissions

## Testing

```bash
# Run unit tests
python test_demos.py

# Or with pytest
pytest test_demos.py
```

## Directory Structure

```
demos/
├── primateface_demo.py      # Demo CLI (low-level, manual config paths)
├── download_models.py       # Model download from HuggingFace
├── classify_genus.py        # Species classification via VLM
├── test_demos.py            # Unit tests
└── notebooks/               # 5 interactive tutorial notebooks
    ├── quickstart.ipynb
    ├── lemur_video_timestamping.ipynb
    ├── macaque_face_recognition.ipynb
    ├── howler_vocal_motor_coupling.ipynb
    └── dyadic_facial_interaction.ipynb
```

**Note:** Core modules (processor, model registry, constants, viz, smoothing) have moved
to the `primateface/` package. Backward-compatible imports from `demos` still work.