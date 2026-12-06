# PrimateFace

**A machine learning resource for automated primate face analysis.**

<p align="center">
  <a href="https://pypi.org/project/primateface/"><img src="https://img.shields.io/pypi/v/primateface?color=blue" alt="PyPI"></a>
  <a href="https://kordinglab.com/PrimateFace/"><img src="https://img.shields.io/badge/Showcase-Video%20Demos-teal" alt="Showcase & Video Demos"></a>
  <a href="https://www.biorxiv.org/content/10.1101/2025.08.12.669927"><img src="https://img.shields.io/badge/Preprint-bioRxiv-orange" alt="bioRxiv Preprint"></a>
  <a href="https://doi.org/10.5281/zenodo.24690050"><img src="https://img.shields.io/badge/Zenodo-Archive-blue" alt="Zenodo Archive"></a>
  <a href="https://doi.org/10.24433/CO.7043334.v1"><img src="https://img.shields.io/badge/Code%20Ocean-Capsule-teal" alt="Code Ocean Capsule"></a>
  <a href="https://huggingface.co/fparodi/primateface-models"><img src="https://img.shields.io/badge/Hugging%20Face-Models-yellow" alt="Hugging Face Models"></a>
  <a href="https://huggingface.co/datasets/fparodi/PrimateFace"><img src="https://img.shields.io/badge/Hugging%20Face-Dataset-yellow" alt="Hugging Face Dataset"></a>
  <a href="https://github.com/KordingLab/PrimateFace"><img src="https://img.shields.io/badge/GitHub-KordingLab%2FPrimateFace-black" alt="GitHub"></a>
</p>

> **Looking for interactive video demos and project overview?** Visit the [PrimateFace Showcase & Video Demos](https://kordinglab.com/PrimateFace/).

PrimateFace (`v1.0.0`) is an open-source dataset, model collection, and Python toolkit for measuring primate faces in photos and videos—built for primatologists, behavioral ecologists, neuroscientists, and machine-learning researchers.

<p align="center">
  <img src="visuals/Figure2_PF.png" alt="PrimateFace cross-species face detection and 68-point facial landmarks across primate clades" width="720"/>
</p>

## What PrimateFace does for your research

Instead of hand-coding frames in an ethogram spreadsheet or training a custom computer-vision model from scratch, PrimateFace lets you measure primate faces automatically:

- **Find primate faces** in photos and videos across lemurs, lorises, tarsiers, monkeys, apes, and humans—drawing a tight box around each face (excluding ears, whose shape varies drastically across species).
- **Place 68 anatomical landmarks** along the jaw, eyebrows, nose, eyes, and lips—or convert them to the 48-point human–macaque overlap schema used in older facial-landmark studies.
- **Quantify facial behavior directly**—mouth opening, eye opening, brow height, facial symmetry, image quality, and 3D head orientation (`yaw`, `pitch`, `roll`)—normalized by eye-to-eye distance so measurements stay comparable when an animal moves closer to or farther from the camera.
- **Sort images by primate genus** across 69 genera and tag six observable facial attributes (visible teeth, mouth openness, head tilt, apparent age class, head turn, and partial occlusion).
- **Export straight to the tools you already use**—open results as a CSV spreadsheet in Excel or R, or export to DeepLabCut, Lightning Pose, SLEAP, COCO JSON (standard computer-vision annotation format), or NWB (Neurodata Without Borders, a standard neuroscience file format).

!!! info "No deep-learning background or lab server required"
    You can try PrimateFace on your own photos or short videos in a web browser using **free Google Colab**—no software installation and no local graphics card (GPU) needed.

    **Just analyzing your own primate photos or videos? You do NOT need to download the 240,241-image dataset.** PrimateFace automatically downloads only the compact pretrained models (41–137 MB) on first run.

## Get started

=== "Google Colab (No Install, Free GPU)"

    Open one of our interactive notebooks in Google Colab to test PrimateFace on a free cloud GPU (graphics processor) directly from your browser:

    - **New to PrimateFace?** Start with the **Quick Start** notebook to upload a primate photo, plot 68 landmarks, and download a CSV table of facial measurements.
    - **Working with video or behavior?** Try the walkthroughs for lemur face-visibility time-stamping, macaque face recognition alignment, howler monkey vocal–motor coupling, and our multi-individual geometric interaction template.

    [Open the Interactive Tutorials :octicons-arrow-right-16:](guides/tutorials.md){ .md-button .md-button--primary }

=== "Local Python (3 Lines of Code)"

    Once installed ([Installation Guide](getting-started/installation.md)), analyzing an image takes three lines of Python. Required pretrained weights download automatically on first run:

    ```python
    import primateface

    pf = primateface.PrimateFace()
    faces = pf.analyze("demos/ateles_000003.jpeg")
    print(faces[0], faces[0].head_pose)
    ```

    Expected output:

    ```text
    Face(score=0.96, bbox=[142, 68, 418, 355], landmarks=68) (4.8, -2.3, 1.1)
    ```

    [Read the Step-by-Step Quickstart :octicons-arrow-right-16:](getting-started/quickstart.md){ .md-button .md-button--primary }

## At a glance (`v1.0.0`)

| Component | What is included in `v1.0.0` | Plain-language summary |
| :--- | :--- | :--- |
| **Curated dataset** | **240,241** real images · **291,231** verified faces · **69** genera across all **6** primate superfamilies | Covers strepsirrhines, tarsiers, New World monkeys, Old World monkeys, apes, and humans (plus 36,360 training-only synthetic faces). |
| **Permissive models** | **9** released checkpoints — permissively licensed (MIT / Apache-2.0 / BSD-3-Clause — safe for academic and commercial projects; zero AGPL) | Free to use in academic and commercial labs without restrictive copyleft licensing. |
| **Detection & landmarks** | `RF-DETR-M` detector (AP@0.50 = **0.961**); `ViTPose-L` (**0.58%** median NME), `RTMPose-M`, `HRNetV2-W18` | AP@0.50 measures how reliably faces are found (1.0 is perfect); 0.58% NME (normalized mean error) is ~1 pixel of landmark error on a 200-pixel face. |
| **4 pose ecosystems** | **MMPose**, **DeepLabCut 3.0.2**, **Lightning Pose 2.0**, and **SLEAP-NN** | Pretrained 68-point weights and file converters so you can stay inside your lab's existing tracking toolkit. |

## Where to go next

| If you want to… | Go to |
| :--- | :--- |
| Install PrimateFace on your laptop, workstation, or cluster | [Installation Guide](getting-started/installation.md) |
| Run your first photo, visualize landmarks, and export a CSV | [Quickstart Tutorial](getting-started/quickstart.md) |
| Check what PrimateFace is—and is *not*—validated to measure | [Scope & Intended Use](getting-started/scope.md) |
| Pick the best detector and landmark model for your hardware | [Pretrained Models](guides/models.md) |
| Run 69-genus classification or facial-attribute tagging | [Genus & Attributes](guides/genus-and-attributes.md) |
| Convert between 68-point and 48-point landmark schemas | [Landmark Conversion](guides/landmark-conversion.md) |
| Compute kinematics, head pose, symmetry, or export to DLC / SLEAP / NWB | [Analysis & Data Export](guides/analysis-and-io.md) |
| Use PrimateFace weights in DeepLabCut, Lightning Pose, or SLEAP | [Framework Integration](guides/frameworks.md) |
| Label your own species faster with the GUI or DINOv2 frame selector | [Annotation & Frame Selection](guides/annotation-and-selection.md) |
| Explore dataset access, benchmarks, API docs, or reproducibility | [Dataset](reference/dataset.md) · [Evaluation](reference/evaluation.md) · [API](reference/api.md) · [Reproducibility](paper/reproducibility.md) |

## Community, support & citation

- **Stuck on an error?** Check [Troubleshooting](troubleshooting.md) or open a [GitHub Issue](https://github.com/KordingLab/PrimateFace/issues).
- **Want to share primate images or contribute code?** See [Contribute](contribute.md).
- **Maintained by** the [Kording Lab](https://kordinglab.com/) and [Platt Lab](https://www.drmichaelplatt.com/) at the University of Pennsylvania (`primateface@gmail.com`).

!!! note "Citing PrimateFace"
    If PrimateFace contributes to a publication, please cite **Parodi et al. (2025)** and review [Scope & Intended Use](getting-started/scope.md) for responsible reporting guidance. Full BibTeX and links to the [Hugging Face models](https://huggingface.co/fparodi/primateface-models), [Hugging Face dataset](https://huggingface.co/datasets/fparodi/PrimateFace), and [GitHub repository](https://github.com/KordingLab/PrimateFace) are on the [Paper & Citation](paper/index.md) page.
