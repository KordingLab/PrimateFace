# PrimateFace Tutorial Notebooks

Local Jupyter notebooks for the applications in the PrimateFace [paper](https://www.biorxiv.org/content/10.1101/2025.08.12.669927). Models auto-download from [Hugging Face](https://huggingface.co/fparodi/primateface-models) on first run.

| Notebook | Description |
|----------|-------------|
| [`quickstart.ipynb`](quickstart.ipynb) | Quick Start: 3-line API, Face object, visualization, export |
| [`lemur_video_timestamping.ipynb`](lemur_video_timestamping.ipynb) | Detect and timestamp primate faces in video for behavioral coding (BORIS export) |
| [`macaque_face_recognition.ipynb`](macaque_face_recognition.ipynb) | Closed-set face recognition pipeline: detection, alignment, ArcFace / MegaDescriptor / DINOv2 embeddings |
| [`howler_vocal_motor_coupling.ipynb`](howler_vocal_motor_coupling.ipynb) | Correlate facial kinematics (mouth aperture) with vocalizations via cross-correlation and SVR |
| [`dyadic_facial_interaction.ipynb`](dyadic_facial_interaction.ipynb) | Dyadic & multi-individual facial interaction workflow: proximity, coarse mutual facing, and mouth-aperture turn-taking |

## Prerequisites

- Python 3.10+ (`>=3.9`) with PyTorch and CUDA (see the root [README](../../README.md))
- `uv pip install -e ".[rfdetr]"` for Apache-2.0 RF-DETR-M face detection; for local 68-point MMPose landmarks, follow the MMPose setup steps in [`demos/README.md`](../README.md)

## Manual Model Download

```python
from pathlib import Path
from notebook_utils import download_models_hf

download_models_hf(Path("../"))  # saves checkpoints to demos/
```
