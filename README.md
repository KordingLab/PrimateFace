<img src="docs/visuals/primateface_logo.png" alt="PrimateFace Logo" width="150" align="left" style="margin-right: 20px; margin-bottom: 10px;"/>

# **PrimateFace: A machine learning resource for automated primate face analysis**

<p align="center">
  <a href="https://www.biorxiv.org/content/10.1101/2025.08.12.669927">
    <img src="https://img.shields.io/badge/Preprint-bioRxiv-orange" alt="bioRxiv">
  </a>
  &nbsp;&nbsp;
  <a href="https://kordinglab.com/PrimateFace/">
    <img src="https://img.shields.io/badge/Website-Showcase-teal" alt="Project Website">
  </a>
  &nbsp;&nbsp;
  <a href="https://kordinglab.com/PrimateFace/docs/">
    <img src="https://img.shields.io/badge/📖-Documentation-blue" alt="Documentation">
  </a>
  &nbsp;&nbsp;
  <a href="https://huggingface.co/datasets/fparodi/PrimateFace">
    <img src="https://img.shields.io/badge/🤗%20Hugging%20Face-Dataset-blue" alt="Hugging Face Dataset">
  </a>
  &nbsp;&nbsp;
  <a href="https://huggingface.co/fparodi/primateface-models">
    <img src="https://img.shields.io/badge/🤗%20Hugging%20Face-Models-blue" alt="Hugging Face Models">
  </a>
</p>

**PrimateFace v1.0.0** is an open machine learning resource for automated primate face analysis—pairing a curated dataset of **240,241 real images and 291,231 verified faces across 69 primate genera** (all 6 superfamilies; 34,623 openly licensed Tier-1 images + 205,618 Tier-2 links/identifiers; plus 36,360 training-only synthetic faces) with permissively licensed pretrained models (MIT / Apache-2.0 / BSD-3-Clause) and tutorials ([Parodi et al., 2025](https://www.biorxiv.org/content/10.1101/2025.08.12.669927)).

This codebase enables you to use an off-the-shelf PrimateFace model for tracking facial movements or you can quickly fine-tune a PrimateFace model.

Most of the PrimateFace modules require GPU access. If you don't have access to a GPU, you can still use PrimateFace in Google Colab (see [tutorials](https://kordinglab.com/PrimateFace/docs/guides/tutorials/)).


<p align="center">
  <img src="docs/visuals/Figure2_PF.png" alt="PrimateFace demos" width="750"/>
</p>


#### **Quick Start**
1. Browse the [Hugging Face Dataset](https://huggingface.co/datasets/fparodi/PrimateFace) to explore the PrimateFace annotations, provenance metadata, and openly licensed images.

2. Run through the [Google Colab Notebook tutorials](https://kordinglab.com/PrimateFace/docs/guides/tutorials/) to explore several applications of PrimateFace.

3. Clone this repository, install the dependencies, download the pretrained models (`python demos/download_models.py`), and run through the different modules (e.g., DINOv2, image and video demos, pseudo-labeling GUI, etc.) to fully utilize PrimateFace.


#### Structure
This repository contains the code for PrimateFace, an ecosystem for facilitating cross-species primate face analysis.

```
|--- primateface        # Core library (pip install primateface)
   |--- analysis        #   Facial analysis (kinematics, symmetry, head pose, quality)
   |--- io.py           #   Export to CSV, COCO, DLC, SLEAP, NWB
   |--- cli.py          #   CLI: primateface analyze, primateface models
|--- demos              # Demo scripts and tutorial notebooks
   |--- notebooks       #   5 Jupyter notebooks (Quick Start, face rec, dyadic interaction, etc.)
|--- dinov2             # DINOv2 feature extraction and visualization
|--- docs               # Documentation
|--- evals              # Model evaluation across frameworks & datasets
|--- gui                # Pseudo-labeling GUI
|--- landmark-converter # Universal Procrustes RBF & neural keypoint converters (68 <-> 48 kpts)
|--- tests              # Unit tests
```


#### Shipped v1.0.0 Model Stack (Zero AGPL Dependencies)
- **Face Detection:** `RF-DETR-M` (Apache-2.0, AP = 0.670 / AP@0.50 = 0.961; legacy `Cascade R-CNN` retained as optional comparator)
- **68-Point Facial Landmarks (MMPose, Apache-2.0):** `ViTPose-L` (0.58% median NME), `RTMPose-M` (0.71%), `HRNetV2-W18` (0.85%)
- **Companion Cross-Platform 68-Point Weights:** DeepLabCut 3.0.2 `RTMPose-M` (0.62%, Apache-2.0 weights / LGPL-3.0 DLC), Lightning Pose 2.0 `ResNet-18` (0.85%, MIT), SLEAP-NN `ConvNeXt-Tiny` (1.09%, BSD-3-Clause)
- **Genus & Facial Attributes:** `ConvNeXt-Small` 69-genus classifier (BSD-3-Clause, 96.0% Top-1 / 97.6% indep-ID) plus training/inference scripts for the six observable facial-attribute heads (`demos/train_attribute_heads.py`)
- **Landmark Conversion:** Universal Procrustes RBF `68→48` converter (MIT, NumPy-only, 2.6 MB, ~1.3 ms/face on CPU)


#### Installation

We recommend [`uv`](https://docs.astral.sh/uv/) with Python 3.10+ and modern PyTorch:

**Step 1: Create a virtual environment with `uv`**
```bash
uv venv --python 3.10
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

**Step 2: Install PyTorch for your system**
Check your CUDA version (`nvidia-smi` / `nvcc --version`) and install a matching PyTorch wheel from [pytorch.org](https://pytorch.org/get-started/locally/):

```bash
# Example: CUDA 12.4
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Or CPU-only:
# uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Verify PyTorch installation
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
```

**Step 3: Install PrimateFace and optional modules**
```bash
# Recommended: Install core library + RF-DETR-M detector + DINOv2 + GUI + dev tools (zero AGPL dependencies):
uv pip install -e ".[rfdetr,dinov2,gui,dev]"

# Or install individual extras:
uv pip install -e ".[rfdetr]"   # Apache-2.0 RF-DETR-M face detector
uv pip install -e ".[dinov2]"   # DINOv2 feature extraction
uv pip install -e ".[gui]"      # Pseudo-labeling GUI
uv pip install -e ".[dev]"      # Testing & development tools (pytest, etc.)
```

**Step 4: Install optional pose/tracking frameworks** (install only what you need):
- **MMDetection/MMPose** (`ViTPose-L`, `RTMPose-M`, `HRNetV2-W18`): See [demos/README.md](demos/README.md) and `configs/release_v1.0.0/`
- **DeepLabCut 3.0.2**: See [evals/dlc/README.md](evals/dlc/README.md)
- **Lightning Pose 2.0**: See [evals/lightning_pose/README.md](evals/lightning_pose/README.md)
- **SLEAP-NN**: See [evals/sleap/README.md](evals/sleap/README.md)


#### Links
- [Project Showcase & Website](https://kordinglab.com/PrimateFace/)
- [Documentation](https://kordinglab.com/PrimateFace/docs/)
- [Notebook Tutorials](https://kordinglab.com/PrimateFace/docs/guides/tutorials/)
- [Hugging Face Dataset (`fparodi/PrimateFace`)](https://huggingface.co/datasets/fparodi/PrimateFace)
- [Hugging Face Models (`fparodi/primateface-models`)](https://huggingface.co/fparodi/primateface-models)
- [GitHub Repository](https://github.com/KordingLab/PrimateFace)

| Tutorial | Description |
|----------|-------------|
| [`quickstart`](demos/notebooks/quickstart.ipynb) | **Start here** — 3-line API, Face object, visualization, export |
| [`lemur_video_timestamping`](demos/notebooks/lemur_video_timestamping.ipynb) | Detect and timestamp primate faces in video (illustrative frame-presence) |
| [`macaque_face_recognition`](demos/notebooks/macaque_face_recognition.ipynb) | Face recognition alignment: ArcFace vs MegaDescriptor vs DINOv2 |
| [`howler_vocal_motor_coupling`](demos/notebooks/howler_vocal_motor_coupling.ipynb) | Correlate facial kinematics with vocalizations |
| [`dyadic_facial_interaction`](demos/notebooks/dyadic_facial_interaction.ipynb) | Dyadic & multi-individual facial interaction workflow (proximity, mutual facing, turn-taking) |


#### References
If you use PrimateFace in your research, please cite:

    Parodi, Felipe, et al. "PrimateFace: A Machine Learning Resource for Automated Face Analysis in Human and Non-human Primates." bioRxiv (2025): 2025-08.

BibTeX:

    @article{parodi2025primateface,
    title={PrimateFace: A Machine Learning Resource for Automated Face Analysis in Human and Non-human Primates},
    author={Parodi, Felipe and Matelsky, Jordan and Lamacchia, Alessandro and Segado, Melanie and Jiang, Yaoguang and Regla-Vargas, Alejandra and Sofi, Liala and Kimock, Clare and Waller, Bridget M and Platt, Michael and others},
    journal={bioRxiv},
    pages={2025--08},
    year={2025},
    publisher={Cold Spring Harbor Laboratory}
    }

#### Contact

For questions or collaborations, reach out via:
- PrimateFace Email: [primateface@gmail.com](mailto:primateface@gmail.com)
- Felipe Parodi Email: [fparodi@upenn.edu](mailto:fparodi@upenn.edu)

#### Contributors
- **Felipe Parodi<sup>*</sup>**, University of Pennsylvania
- **Jordan K. Matelsky**, University of Pennsylvania; Johns Hopkins University Applied Physics Laboratory
- **Alessandro P. Lamacchia**, University of Pennsylvania
- **Melanie Segado**, University of Pennsylvania
- **Yaoguang Jiang**, University of Pennsylvania
- **Alejandra Regla-Vargas**, University of Pennsylvania
- **Liala Sofi**, University of Pennsylvania
- **Clare Kimock**, Nottingham Trent University
- **Bridget M. Waller**, Nottingham Trent University
- **Michael L. Platt<sup>*</sup>**, University of Pennsylvania
- **Konrad P. Kording<sup>*</sup>**, University of Pennsylvania; Learning in Machines & Brains, CIFAR

PrimateFace is maintained by the [Kording](https://kordinglab.com/) and [Platt labs](https://plattlabs.rocks/) at the University of Pennsylvania.


#### License
PrimateFace is released under the MIT License. 


#### Acknowledgements

We thank the developers of foundational frameworks that enabled this project, including:

| Category                | Framework/Resource | Link |
|-------------------------|--------------------|------|
| Face Analysis           | **InsightFace**    | [https://github.com/deepinsight/insightface](https://github.com/deepinsight/insightface) |
| Comp. Ethology          | **DeepLabCut**     | [https://github.com/DeepLabCut/DeepLabCut](https://github.com/DeepLabCut/DeepLabCut) |
|                         | **SLEAP**          | [https://github.com/murthylab/sleap](https://github.com/murthylab/sleap) |
| General ML/CV           | **RF-DETR**        | [https://github.com/roboflow/rf-detr](https://github.com/roboflow/rf-detr) |
|                         | **MMDetection**    | [https://github.com/open-mmlab/mmdetection](https://github.com/open-mmlab/mmdetection) |
|                         | **MMPose**         | [https://github.com/open-mmlab/mmpose](https://github.com/open-mmlab/mmpose) |
|                         | **DINOv2**         | [https://github.com/facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) |
|                         | **Hugging Face**   | [https://huggingface.co](https://huggingface.co) |
