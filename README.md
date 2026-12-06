<img src="docs/visuals/primateface_logo.png" alt="PrimateFace Logo" width="150" align="left" style="margin-right: 20px; margin-bottom: 10px;"/>

# PrimateFace: A machine learning resource for automated primate face analysis

<p align="center">
  <a href="https://pypi.org/project/primateface/">
    <img src="https://img.shields.io/pypi/v/primateface?color=blue" alt="PyPI">
  </a>
  &nbsp;&nbsp;
  <a href="https://www.biorxiv.org/content/10.1101/2025.08.12.669927">
    <img src="https://img.shields.io/badge/Preprint-bioRxiv-orange" alt="bioRxiv">
  </a>
  &nbsp;&nbsp;
  <a href="https://kordinglab.com/PrimateFace/">
    <img src="https://img.shields.io/badge/Website-Showcase-teal" alt="Project Website">
  </a>
  &nbsp;&nbsp;
  <a href="https://kordinglab.com/PrimateFace/docs/">
    <img src="https://img.shields.io/badge/%F0%9F%93%96-Documentation-blue" alt="Documentation">
  </a>
  &nbsp;&nbsp;
  <a href="https://huggingface.co/datasets/fparodi/PrimateFace">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset-blue" alt="Hugging Face Dataset">
  </a>
  &nbsp;&nbsp;
  <a href="https://huggingface.co/fparodi/primateface-models">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-blue" alt="Hugging Face Models">
  </a>
</p>

**PrimateFace v1.0.0** is an open machine learning resource for automated primate face analysis—pairing a curated dataset of **240,241 real images and 291,231 verified faces across 69 primate genera** (all 6 superfamilies; 34,623 openly licensed Tier-1 images + 205,618 Tier-2 links/identifiers; plus 36,360 training-only synthetic faces) with permissively licensed pretrained models (MIT / Apache-2.0 / BSD-3-Clause) and tutorials ([Parodi et al., 2025](https://www.biorxiv.org/content/10.1101/2025.08.12.669927)). A CUDA GPU is recommended for local inference; CPU and Google Colab are supported ([tutorials](https://kordinglab.com/PrimateFace/docs/guides/tutorials/)).

<p align="center">
  <img src="docs/visuals/Figure2_PF.png" alt="PrimateFace demos" width="750"/>
</p>

## Quick Start

Install from PyPI (plus the zero-compile MMPose backend below for 68-point landmarks):

```bash
pip install "primateface[rfdetr]"
```

```python
import primateface
pf = primateface.PrimateFace()
faces = pf.analyze("demos/ateles_000003.jpeg")
```

> **Prerequisite for `PrimateFace()`:** `PrimateFace()` runs both face detection (`RF-DETR-M`) and 68-point landmark estimation (`HRNetV2-W18` by default) and requires **MMPose** — follow the 15-second zero-compile Python 3.12 setup in the [Installation Guide](https://kordinglab.com/PrimateFace/docs/getting-started/installation/#step-4-install-a-68-point-pose-backend) (or [demos/README.md](demos/README.md)), or run immediately in [Google Colab](https://kordinglab.com/PrimateFace/docs/guides/tutorials/). Standalone detection (`RF-DETR-M`), 69-genus classification, and `68 ↔ 48` landmark conversion run without MMPose.

- Browse the [Hugging Face Dataset](https://huggingface.co/datasets/fparodi/PrimateFace) for annotations, provenance metadata, and Tier-1 images.
- Run the **8 self-contained [tutorial notebooks](demos/notebooks/)** locally or in [Google Colab](https://kordinglab.com/PrimateFace/docs/guides/tutorials/).
- Download pretrained v1.0.0 weights locally with `python demos/download_models.py` (SHA-256 verified).

## Repository Structure

```
configs/release_v1.0.0/  # MMPose v1.0.0 configs (ViTPose-L, RTMPose-M, HRNetV2-W18)
dataset/                 # Dataset overview, two-tier access notes, and citation
demos/                   # CLI demos, model downloader, genus/attribute scripts, and 8 notebooks
dinov2/                  # DINOv2 feature extraction and visualization
docs/                    # Documentation source
evals/                   # Model evaluation across frameworks & datasets
gui/                     # Pseudo-labeling CLI and annotation tools
landmark-converter/      # Universal Procrustes RBF & neural keypoint converters (68 <-> 48 kpts)
primateface/             # Core library (Core Python API & CLI)
├── analysis/            #   Facial analysis (kinematics, symmetry, head pose, quality)
├── io.py                #   Export to CSV, COCO, DLC, SLEAP, NWB
└── cli.py               #   CLI: primateface analyze, primateface models
tests/                   # Unit tests
```

## Shipped v1.0.0 Model Stack (Zero AGPL Dependencies)

- **Face Detection:** `RF-DETR-M` (Apache-2.0, AP = 0.670 / AP@0.50 = 0.961; legacy `Cascade R-CNN` retained as optional comparator)
- **68-Point Facial Landmarks (MMPose, Apache-2.0):** `ViTPose-L` (0.58% median NME), `RTMPose-M` (0.71%), `HRNetV2-W18` (0.85%)
- **Companion Cross-Platform 68-Point Weights:** DeepLabCut 3.0.2 `RTMPose-M` (0.62%, Apache-2.0 weights / LGPL-3.0 DLC), Lightning Pose 2.0 `ResNet-18` (0.85%, MIT), SLEAP-NN `ConvNeXt-Tiny` (1.09%, BSD-3-Clause)
- **Genus & Facial Attributes:** `ConvNeXt-Small` 69-genus classifier (BSD-3-Clause, 96.0% Top-1 / 97.6% indep-ID) plus training/inference scripts for six observable facial-attribute heads (`demos/train_attribute_heads.py`)
- **Landmark Conversion:** Universal Procrustes RBF `68→48` converter (MIT, NumPy-only, 2.6 MB, ~1.3 ms/face on CPU)

## Installation

PrimateFace is published on [PyPI](https://pypi.org/project/primateface/). We recommend [`uv`](https://docs.astral.sh/uv/) (or standard `pip`) with Python 3.12 (`>=3.9`) and PyTorch matching your CUDA version ([pytorch.org](https://pytorch.org/get-started/locally/)):

```bash
uv venv --python 3.12 --seed
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 1. Install PyTorch (CUDA 12.4 example; use .../whl/cpu for CPU-only)
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 2. Install PrimateFace from PyPI (with the recommended Apache-2.0 RF-DETR-M detector)
pip install "primateface[rfdetr]"

# Core package only (analysis, I/O, CLI, 68<->48 conversion):
# pip install primateface

# Or install editable from a local clone (to run standalone scripts/demos or develop):
# git clone https://github.com/KordingLab/PrimateFace.git && cd PrimateFace
# uv pip install -e ".[rfdetr,dinov2,gui,dev]"
```

Individual optional extras: `rfdetr` (Apache-2.0 RF-DETR-M detector), `interop` (SLEAP/NWB export), `dinov2` (DINOv2 feature extraction), `embedding` (ArcFace), `megadescriptor` (MegaDescriptor), `gui` (pseudo-labeling tools), `dev` (pytest & tooling).

### 68-Point Pose Backends (Required for `PrimateFace()`)

- **MMDetection / MMPose** (`ViTPose-L`, `RTMPose-M`, `HRNetV2-W18` — 15 s zero-compile install on Python 3.12): [Installation Guide](https://kordinglab.com/PrimateFace/docs/getting-started/installation/#step-4-install-a-68-point-pose-backend) & [demos/README.md](demos/README.md)
- **DeepLabCut 3.0.2:** [evals/dlc/README.md](evals/dlc/README.md)
- **Lightning Pose 2.0:** [evals/lightning_pose/README.md](evals/lightning_pose/README.md)
- **SLEAP-NN:** [evals/sleap/README.md](evals/sleap/README.md)

## Tutorials & Links

[Project Website](https://kordinglab.com/PrimateFace/) · [Documentation](https://kordinglab.com/PrimateFace/docs/) · [Tutorials](https://kordinglab.com/PrimateFace/docs/guides/tutorials/) · [PyPI](https://pypi.org/project/primateface/) · [HF Dataset](https://huggingface.co/datasets/fparodi/PrimateFace) · [HF Models](https://huggingface.co/fparodi/primateface-models) · [GitHub](https://github.com/KordingLab/PrimateFace)

| Tutorial | Description |
|----------|-------------|
| [`quickstart`](demos/notebooks/quickstart.ipynb) | **Start here** — 3-line API, 68 landmarks, 3D pose, `HRNet` vs `RTMPose`, CSV/COCO/DLC/SLEAP/NWB export |
| [`genus_classification`](demos/notebooks/genus_classification.ipynb) | Detect faces (`RF-DETR-M`) & classify **69 genera** (`ConvNeXt-Small`) with selective abstention (zero MMPose) |
| [`landmark_conversion_68_48`](demos/notebooks/landmark_conversion_68_48.ipynb) | Pure-NumPy `68 ↔ 48` Procrustes RBF converter (~1 ms/face), 104-landmark table & kinematics (CPU only) |
| [`batch_video_and_export`](demos/notebooks/batch_video_and_export.ipynb) | Batch photo/video tracking with `MedianSavgolSmoother`, quality filtering & explicit blank gaps |
| [`lemur_video_timestamping`](demos/notebooks/lemur_video_timestamping.ipynb) | Pure `RF-DETR-M` video detection, IoU tracking, presence timelines & **BORIS v7.0** export (zero MMPose) |
| [`howler_vocal_motor_coupling`](demos/notebooks/howler_vocal_motor_coupling.ipynb) | Wild *Alouatta* mouth-aperture kinematics vs 150–1,200 Hz howl envelope + circular-shift null & controls |
| [`macaque_face_recognition`](demos/notebooks/macaque_face_recognition.ipynb) | Temporally disjoint individual recognition: raw vs 2-pt Umeyama eye alignment (ArcFace, MegaDescriptor, DINOv2) |
| [`dyadic_facial_interaction`](demos/notebooks/dyadic_facial_interaction.ipynb) | Dyadic proximity, rectified mutual facing & lagged mouth-aperture turn-taking + circular-shift null (CPU only) |

## Citation

```bibtex
@article{parodi2025primateface,
  title={PrimateFace: A Machine Learning Resource for Automated Face Analysis in Human and Non-human Primates},
  author={Parodi, Felipe and Matelsky, Jordan K. and Lamacchia, Alessandro P. and Segado, Melanie and Jiang, Yaoguang and Regla-Vargas, Alejandra and Sofi, Liala and Kimock, Clare and Waller, Bridget M. and Platt, Michael L. and Kording, Konrad P.},
  journal={bioRxiv},
  year={2025},
  doi={10.1101/2025.08.12.669927}
}
```

## Contact & Contributors

Questions or collaborations: [primateface@gmail.com](mailto:primateface@gmail.com) · [fparodi@upenn.edu](mailto:fparodi@upenn.edu)

**Contributors:** Felipe Parodi<sup>\*</sup> (UPenn), Jordan K. Matelsky (UPenn; JHU APL), Alessandro P. Lamacchia (UPenn), Melanie Segado (UPenn), Yaoguang Jiang (UPenn), Alejandra Regla-Vargas (UPenn), Liala Sofi (UPenn), Clare Kimock (Nottingham Trent Univ.), Bridget M. Waller (Nottingham Trent Univ.), Michael L. Platt<sup>\*</sup> (UPenn), Konrad P. Kording<sup>\*</sup> (UPenn; CIFAR).

Maintained by the [Kording](https://kordinglab.com/) and [Platt](https://www.drmichaelplatt.com/) labs at the University of Pennsylvania. Released under the **MIT License**.

## Acknowledgements

| Category | Framework / Resource | Link |
|----------|----------------------|------|
| Face Analysis | **InsightFace** | [github.com/deepinsight/insightface](https://github.com/deepinsight/insightface) |
| Comp. Ethology | **DeepLabCut** | [github.com/DeepLabCut/DeepLabCut](https://github.com/DeepLabCut/DeepLabCut) |
| | **Lightning Pose** | [github.com/paninski-lab/lightning-pose](https://github.com/paninski-lab/lightning-pose) |
| | **SLEAP** | [github.com/talmolab/sleap](https://github.com/talmolab/sleap) |
| General ML / CV | **RF-DETR** | [github.com/roboflow/rf-detr](https://github.com/roboflow/rf-detr) |
| | **MMDetection** | [github.com/open-mmlab/mmdetection](https://github.com/open-mmlab/mmdetection) |
| | **MMPose** | [github.com/open-mmlab/mmpose](https://github.com/open-mmlab/mmpose) |
| | **DINOv2** | [github.com/facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) |
| | **Hugging Face** | [huggingface.co](https://huggingface.co) |
