<div align="center">

<img src="docs/visuals/primateface_logo.png" alt="PrimateFace Logo" width="120"/>

# PrimateFace

**A machine learning resource for automated primate face analysis**

[![PyPI](https://img.shields.io/pypi/v/primateface?color=blue)](https://pypi.org/project/primateface/)
[![CI](https://github.com/KordingLab/PrimateFace/actions/workflows/ci.yml/badge.svg)](https://github.com/KordingLab/PrimateFace/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Docs](https://img.shields.io/badge/Docs-kordinglab.com-blue)](https://kordinglab.com/PrimateFace/docs/)
[![bioRxiv](https://img.shields.io/badge/Preprint-bioRxiv-orange)](https://www.biorxiv.org/content/10.1101/2025.08.12.669927)
[![Zenodo](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.24690050-blue)](https://doi.org/10.5281/zenodo.24690050)
[![Code Ocean](https://img.shields.io/badge/Code%20Ocean-Capsule-teal)](https://doi.org/10.24433/CO.7043334.v1)
[![HF Models](https://img.shields.io/badge/%F0%9F%A4%97-Models-yellow)](https://huggingface.co/fparodi/primateface-models)
[![HF Dataset](https://img.shields.io/badge/%F0%9F%A4%97-Dataset-yellow)](https://huggingface.co/datasets/fparodi/PrimateFace)

[Project Showcase](https://kordinglab.com/PrimateFace/) · [Documentation](https://kordinglab.com/PrimateFace/docs/) · [Colab Tutorials](https://kordinglab.com/PrimateFace/docs/guides/tutorials/) · [Zenodo Archive](https://doi.org/10.5281/zenodo.24690050) · [Code Ocean](https://doi.org/10.24433/CO.7043334.v1)

</div>

---

**PrimateFace `v1.0.0`** pairs a curated dataset of **240,241 real images and 291,231 verified faces across 69 primate genera** (all 6 superfamilies; `34,623` openly licensed Tier-1 images + `205,618` Tier-2 provider references; plus `36,360` training-only synthetic faces) with permissively licensed pretrained models (MIT / Apache-2.0 / BSD-3-Clause; zero AGPL dependencies) and reproducible notebooks ([Parodi et al., 2025](https://www.biorxiv.org/content/10.1101/2025.08.12.669927)). A CUDA GPU is recommended for large-scale video analysis; laptops (CPU) and free Google Colab GPUs are supported out of the box.

<p align="center">
  <img src="docs/visuals/Figure2_PF.png" alt="PrimateFace cross-species primate face detection and 68-point facial landmarks" width="760"/>
</p>

## Quick Start

```bash
pip install "primateface[rfdetr]"
```

```python
import primateface

pf = primateface.PrimateFace()
faces = pf.analyze("demos/ateles_000003.jpeg")
print(faces[0].bbox, faces[0].head_pose)
```

> **Pose backend prerequisite:** `PrimateFace()` runs face detection (`RF-DETR-M`) + 68-point landmarks (`HRNetV2-W18` by default) and requires **MMPose** — follow the 15-second zero-compile Python 3.12 setup in the [Installation Guide](https://kordinglab.com/PrimateFace/docs/getting-started/installation/#step-4-install-a-68-point-pose-backend), or launch any zero-setup [Google Colab notebook](https://kordinglab.com/PrimateFace/docs/guides/tutorials/). Standalone face detection (`RF-DETR-M`), 69-genus classification, and `68 ↔ 48` landmark conversion run without MMPose.

## Model Zoo (`v1.0.0`)

All core models download automatically on first use (SHA-256 verified against `SHA256SUMS.txt` on [Hugging Face](https://huggingface.co/fparodi/primateface-models)):

| Task | Model | Key Metric | Size | License |
|---|---|---|---|---|
| **Face Detection** | `RF-DETR-M` *(default)* | `AP = 0.670` / `AP@0.50 = 0.961` | 137 MB | Apache-2.0 |
| **68-Pt Landmarks (MMPose)** | `ViTPose-L` *(highest accuracy)* | `0.58%` median NME (`584 FPS`) | 1.23 GB | Apache-2.0 |
| **68-Pt Landmarks (MMPose)** | `RTMPose-M` *(fastest)* | `0.71%` median NME (`4,066 FPS`) | 62 MB | Apache-2.0 |
| **68-Pt Landmarks (MMPose)** | `HRNetV2-W18` *(lightweight default)* | `0.85%` median NME (`878 FPS`) | 41 MB | Apache-2.0 |
| **68-Pt Cross-Platform** | DeepLabCut 3.0.2 `RTMPose-M` | `0.62%` median NME | 62 MB | Apache-2.0 / LGPL-3.0 |
| **68-Pt Cross-Platform** | Lightning Pose 2.0 `ResNet-18` | `0.85%` median NME | 45 MB | MIT |
| **68-Pt Cross-Platform** | SLEAP-NN `ConvNeXt-Tiny` | `1.09%` median NME | 109 MB | BSD-3-Clause |
| **69-Genus Classification** | `ConvNeXt-Small` | `96.0%` Top-1 (`97.6%` indep-ID) | 198 MB | BSD-3-Clause |
| **68 ↔ 48 Conversion** | Universal Procrustes RBF *(NumPy-only)* | `2.86–2.88%` IOD (`~1.3 ms/face` CPU) | 2.6 MB | MIT |

Additional training and inference scripts for six observable facial-attribute heads live in [`demos/train_attribute_heads.py`](demos/train_attribute_heads.py). See the [Model Selection Guide](https://kordinglab.com/PrimateFace/docs/guides/models/) for full benchmarks.

## Installation

PrimateFace is published on [PyPI](https://pypi.org/project/primateface/) for Python `>=3.9` (Python `3.12` recommended; NumPy `1.24–2.x` supported):

```bash
uv venv --python 3.12 --seed
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 1. Install PyTorch (CUDA 12.4 example; use .../whl/cpu for CPU-only)
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 2. Install PrimateFace from PyPI (with the Apache-2.0 RF-DETR-M detector)
pip install "primateface[rfdetr]"

# Core package only (analysis, I/O, CLI, 68<->48 conversion):
# pip install primateface

# Editable install from a local clone (to run standalone demos/evals or develop):
# git clone https://github.com/KordingLab/PrimateFace.git && cd PrimateFace
# uv pip install -e ".[rfdetr,dinov2,gui,dev]"
```

Optional extras: `rfdetr` (RF-DETR-M detector), `interop` (SLEAP/NWB export), `dinov2` (DINOv2 features & UMAP), `embedding` (ArcFace), `megadescriptor` (MegaDescriptor), `gui` (Gradio pseudo-labeling), `dev` (pytest & tooling).

### 68-Point Pose Backends

- **MMPose (recommended, 15 s zero-compile install on Python 3.12):** [Installation Guide](https://kordinglab.com/PrimateFace/docs/getting-started/installation/#step-4-install-a-68-point-pose-backend) · [demos/README.md](demos/README.md)
- **DeepLabCut 3.0.2:** [evals/dlc/README.md](evals/dlc/README.md)
- **Lightning Pose 2.0:** [evals/lightning_pose/README.md](evals/lightning_pose/README.md)
- **SLEAP-NN:** [evals/sleap/README.md](evals/sleap/README.md)

## Interactive Tutorials (8 Notebooks)

Run any notebook locally or in free Google Colab via the [Tutorials Hub](https://kordinglab.com/PrimateFace/docs/guides/tutorials/):

| Notebook | Workflow | Runtime |
|---|---|---|
| [`quickstart`](demos/notebooks/quickstart.ipynb) | 3-line API, 68 landmarks, 3D head pose, `HRNet` vs `RTMPose`, CSV/COCO/DLC/SLEAP/NWB export | T4 GPU / CPU |
| [`genus_classification`](demos/notebooks/genus_classification.ipynb) | Detect faces (`RF-DETR-M`) & classify 69 genera (`ConvNeXt-Small`) with selective abstention | Zero MMPose |
| [`landmark_conversion_68_48`](demos/notebooks/landmark_conversion_68_48.ipynb) | Pure-NumPy `68 ↔ 48` Procrustes RBF converter (`~1.3 ms/face`), 104-landmark schema & kinematics | CPU only |
| [`batch_video_and_export`](demos/notebooks/batch_video_and_export.ipynb) | Frame-by-frame video tracking with `MedianSavgolSmoother`, quality filtering & explicit blank gaps | T4 GPU / CPU |
| [`lemur_video_timestamping`](demos/notebooks/lemur_video_timestamping.ipynb) | Pure `RF-DETR-M` video detection, IoU tracking, presence timelines & **BORIS v7.0** export | Zero MMPose |
| [`howler_vocal_motor_coupling`](demos/notebooks/howler_vocal_motor_coupling.ipynb) | Wild *Alouatta* mouth-aperture kinematics vs 150–1,200 Hz howl envelope + circular-shift null | T4 GPU / CPU |
| [`macaque_face_recognition`](demos/notebooks/macaque_face_recognition.ipynb) | Temporally disjoint individual recognition: raw vs 2-pt Umeyama eye alignment (ArcFace, MegaDescriptor, DINOv2) | T4 GPU / CPU |
| [`dyadic_facial_interaction`](demos/notebooks/dyadic_facial_interaction.ipynb) | Dyadic proximity, rectified mutual facing & lagged mouth-aperture turn-taking + circular-shift null | CPU only |

## Archival Resources & Repository Layout

| Resource | Location | Contents |
|---|---|---|
| **PyPI Package** | [pypi.org/project/primateface](https://pypi.org/project/primateface/) | `pip install primateface` (`v1.0.0`, MIT) |
| **Zenodo Archive** | [10.5281/zenodo.24690050](https://doi.org/10.5281/zenodo.24690050) | `v1.0.0` manifests, COCO annotations, attribute predictions, and archival ViTPose-L weights |
| **Code Ocean Capsule** | [10.24433/CO.7043334.v1](https://doi.org/10.24433/CO.7043334.v1) | Pinned Dockerfile compute capsule with bundled core weights and verified demos |
| **Hugging Face Models** | [fparodi/primateface-models](https://huggingface.co/fparodi/primateface-models) | Programmatic mirror of all `v1.0.0` weights and configs (`SHA256SUMS.txt` verified) |
| **Hugging Face Dataset** | [fparodi/PrimateFace](https://huggingface.co/datasets/fparodi/PrimateFace) | Gated research access to `v1.0.0` manifests, Tier-1 images, and Tier-2 hydration metadata |

```text
primateface/             # Core Python API, CLI (analyze, models), analysis & export (CSV/COCO/DLC/SLEAP/NWB)
configs/release_v1.0.0/  # MMPose v1.0.0 configs (ViTPose-L, RTMPose-M, HRNetV2-W18)
demos/                   # CLI scripts, model downloader, genus/attribute tools, and 8 tutorial notebooks
dataset/                 # Dataset overview, two-tier access notes, and citation
landmark-converter/      # Universal Procrustes RBF & neural keypoint converters (68 <-> 48 kpts)
dinov2/                  # DINOv2 feature extraction, UMAP visualization, and subset selection
gui/                     # Pseudo-labeling CLI and Gradio annotation tools
evals/                   # Cross-framework training & evaluation (MMPose, DLC 3, Lightning Pose 2, SLEAP-NN)
docs/                    # MkDocs documentation source
tests/                   # Unit & regression tests
```

## Citation

If PrimateFace contributes to your research, please cite:

```bibtex
@article{parodi2025primateface,
  title={PrimateFace: A machine learning resource for automated primate face analysis},
  author={Parodi, Felipe and Matelsky, Jordan K. and Lamacchia, Alessandro P. and Segado, Melanie and Jiang, Yaoguang and Regla-Vargas, Alejandra and Sofi, Liala and Kimock, Clare and Waller, Bridget M. and Platt, Michael L. and Kording, Konrad P.},
  journal={bioRxiv},
  year={2025},
  doi={10.1101/2025.08.12.669927}
}
```

## License

PrimateFace code is released under the [MIT License](LICENSE). Core pretrained weights use permissive licenses (MIT, Apache-2.0, BSD-3-Clause; zero AGPL dependencies). Dataset images follow a two-tier licensing structure detailed in [dataset/README.md](dataset/README.md) and the [Dataset Reference](https://kordinglab.com/PrimateFace/docs/reference/dataset/).
