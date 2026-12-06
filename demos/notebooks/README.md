# PrimateFace v1.0.0 Tutorial Notebooks

8 self-contained notebooks runnable in **Google Colab** (zero-compile Python 3.12 bootstrap included in Cell 1) or locally via JupyterLab.

## Simple Starters

| Notebook | Workflow | Runtime | Colab |
|---|---|---|---|
| `quickstart.ipynb` | 3-line API, 68 landmarks, 3D pose, `HRNet` vs `RTMPose`, CSV/COCO/DLC/SLEAP/NWB export | CPU / T4 GPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KordingLab/PrimateFace/blob/main/demos/notebooks/quickstart.ipynb) |
| `genus_classification.ipynb` | `RF-DETR-M` + calibrated `ConvNeXt-Small` 69-genus + selective abstention (**zero MMPose**) | CPU / T4 GPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KordingLab/PrimateFace/blob/main/demos/notebooks/genus_classification.ipynb) |
| `landmark_conversion_68_48.ipynb` | Pure-NumPy `68 ↔ 48` Procrustes RBF converter (~1 ms/face), 104-landmark table & kinematics | **CPU only** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KordingLab/PrimateFace/blob/main/demos/notebooks/landmark_conversion_68_48.ipynb) |
| `batch_video_and_export.ipynb` | Folder & video tracking with `MedianSavgolSmoother`, quality filter, explicit gaps, CSV/DLC/COCO | T4 GPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KordingLab/PrimateFace/blob/main/demos/notebooks/batch_video_and_export.ipynb) |

## Research Workflows

| Notebook | Workflow | Runtime | Colab |
|---|---|---|---|
| `lemur_video_timestamping.ipynb` | Pure `RF-DETR-M` video detection, threshold sweep, IoU tracking, presence timeline & **BORIS v7.0** export | CPU / T4 GPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KordingLab/PrimateFace/blob/main/demos/notebooks/lemur_video_timestamping.ipynb) |
| `howler_vocal_motor_coupling.ipynb` | Wild *Alouatta* 3-pair mouth aperture vs 150–1,200 Hz howl envelope + 500-shift circular-shift null & controls | T4 GPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KordingLab/PrimateFace/blob/main/demos/notebooks/howler_vocal_motor_coupling.ipynb) |
| `macaque_face_recognition.ipynb` | Temporally disjoint individual recognition: raw vs 2-pt Umeyama eye alignment (ArcFace, MegaDescriptor, DINOv2) | T4 GPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KordingLab/PrimateFace/blob/main/demos/notebooks/macaque_face_recognition.ipynb) |
| `dyadic_facial_interaction.ipynb` | Inter-face proximity, rectified mutual facing, and lagged mouth-aperture turn-taking + circular-shift null | **CPU only** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KordingLab/PrimateFace/blob/main/demos/notebooks/dyadic_facial_interaction.ipynb) |

## Local Setup

```bash
pip install "primateface[rfdetr,dev]"  # Or from a local clone: uv pip install -e ".[rfdetr,dev]"
jupyter lab demos/notebooks/
```

For local MMPose setup (needed for 68-point landmark notebooks), see [../README.md](../README.md) or the [Installation Guide](https://kordinglab.com/PrimateFace/docs/getting-started/installation/). Each notebook selectively downloads only the SHA-256-verified `v1.0.0` weights it needs via `notebook_utils.download_models_hf(...)`.
