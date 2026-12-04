# PrimateFace Tutorial Notebooks

Local Jupyter notebooks for the applications described in the PrimateFace [paper](https://www.biorxiv.org/content/10.1101/2025.08.12.669927). Models are auto-downloaded from [HuggingFace](https://huggingface.co/fparodi/primateface-models) on first run.

| Notebook | Description |
|----------|-------------|
| [`quickstart.ipynb`](quickstart.ipynb) | Quick Start: 3-line API, Face object, visualization, export |
| [`lemur_video_timestamping.ipynb`](lemur_video_timestamping.ipynb) | Detect and timestamp primate faces in video for behavioral coding (BORIS export) |
| [`macaque_face_recognition.ipynb`](macaque_face_recognition.ipynb) | Closed-set face recognition pipeline: detection, alignment, ArcFace / MegaDescriptor / DINOv2 embeddings |
| [`howler_vocal_motor_coupling.ipynb`](howler_vocal_motor_coupling.ipynb) | Correlate facial kinematics (mouth aperture) with vocalizations via cross-correlation and SVR |
| [`dyadic_facial_interaction.ipynb`](dyadic_facial_interaction.ipynb) | Dyadic & multi-individual facial interaction workflow: proximity, coarse mutual facing, and mouth-aperture turn-taking |

## Prerequisites

- Python 3.10+ environment with PyTorch and CUDA (see main [README](../../README.md))
- `uv pip install -e ".[rfdetr]"` (for Apache-2.0 RF-DETR-M detection) and/or MMDetection + MMPose (`mim install mmdet==3.2.0 mmpose==1.3.2`)
- `uv pip install huggingface-hub` (for model auto-download)

## Quick Start

```python
# Models download automatically when you run a notebook.
# To download manually:
from notebook_utils import download_models_hf
from pathlib import Path
download_models_hf(Path("../"))  # saves to demos/
```
