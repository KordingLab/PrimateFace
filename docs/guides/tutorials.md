# Interactive Tutorials & Notebooks

The fastest way to learn PrimateFace is by running one of our **5 curated Jupyter notebooks** in `demos/notebooks/`—4 end-to-end PrimateFace workflow notebooks using sample primate footage and automatic model downloads, plus 1 CPU-only synthetic template for dyadic interaction math.

!!! tip "New to Python or no GPU? Start in Google Colab"
    You do **not** need to install anything on your laptop to try PrimateFace. All 4 PrimateFace workflow notebooks include an automatic **Google Colab bootstrap cell** at the top that installs `primateface` and its dependencies automatically—just click any **Open in Colab** badge below, choose **Runtime → Change runtime type → T4 GPU**, and click **Runtime → Run all** (first-time Colab setup takes **~2–3 minutes**).

## Curated Notebooks Overview

| Notebook | Focal Primate(s) | Biological Workflow | Hardware | Launch |
| :--- | :--- | :--- | :---: | :--- |
| **`quickstart.ipynb`** | Spider monkey (*Ateles*) | 3-line `PrimateFace` API, inspecting `Face` metrics, drawing overlays, and exporting CSV / DLC / SLEAP / NWB | CPU or T4 GPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KordingLab/PrimateFace/blob/main/demos/notebooks/quickstart.ipynb) · [GitHub](https://github.com/KordingLab/PrimateFace/blob/main/demos/notebooks/quickstart.ipynb) |
| **`lemur_video_timestamping.ipynb`** | Lemurs | Detecting when primate faces appear in field video and exporting presence intervals for behavioral coding (e.g., BORIS) | T4 GPU recommended | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KordingLab/PrimateFace/blob/main/demos/notebooks/lemur_video_timestamping.ipynb) · [GitHub](https://github.com/KordingLab/PrimateFace/blob/main/demos/notebooks/lemur_video_timestamping.ipynb) |
| **`macaque_face_recognition.ipynb`** | Rhesus macaques (*Macaca mulatta*) | Landmark-based face alignment followed by individual re-identification comparing ArcFace, MegaDescriptor, and DINOv2 | T4 GPU recommended | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KordingLab/PrimateFace/blob/main/demos/notebooks/macaque_face_recognition.ipynb) · [GitHub](https://github.com/KordingLab/PrimateFace/blob/main/demos/notebooks/macaque_face_recognition.ipynb) |
| **`howler_vocal_motor_coupling.ipynb`** | Wild howler monkeys (*Alouatta*) | Extracting frame-by-frame mouth-aperture kinematics and synchronizing them with field audio recordings | T4 GPU recommended | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KordingLab/PrimateFace/blob/main/demos/notebooks/howler_vocal_motor_coupling.ipynb) · [GitHub](https://github.com/KordingLab/PrimateFace/blob/main/demos/notebooks/howler_vocal_motor_coupling.ipynb) |
| **`dyadic_facial_interaction.ipynb`** | Synthetic 68-pt template (multi-species) | **CPU-only illustrative starter template** using synthetic 68-point landmark geometry to demonstrate proximity, coarse mutual facing, and mouth-aperture turn-taking math | CPU only (no GPU needed) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KordingLab/PrimateFace/blob/main/demos/notebooks/dyadic_facial_interaction.ipynb) · [GitHub](https://github.com/KordingLab/PrimateFace/blob/main/demos/notebooks/dyadic_facial_interaction.ipynb) |

## What Each Notebook Teaches

### 1. `quickstart.ipynb` — First Analysis & Data Export

Best starting point for every new user (under 3 minutes, runs cleanly on CPU):

- Runs the 3-line `PrimateFace().analyze()` pipeline on a spider monkey (*Ateles*) photo.
- Inspects every attribute on the returned `Face` object: bounding box, 68 landmarks, head pose (`yaw, pitch, roll`), mouth aperture, eye opening, quality score, and facial symmetry.
- Draws a publication-ready landmark overlay and exports results to CSV, DeepLabCut/Lightning Pose CSV, SLEAP `.slp`, and NWB.

### 2. `lemur_video_timestamping.ipynb` — Automated Presence Intervals

Built for researchers who currently scrub through hours of enclosure or camera-trap video to log when animals are visible:

- Detects lemur faces frame by frame across a field clip.
- Merges consecutive detections into clean start/stop presence intervals.
- Writes a timestamp table ready to import into behavioral coding tools like **BORIS**, **R**, or **Excel**.

### 3. `macaque_face_recognition.ipynb` — Individual Identification

Shows why 68-landmark face alignment matters before identity matching:

- Crops and aligns rhesus macaque faces to a canonical eye-and-mouth template.
- Extracts numerical face fingerprints (**embeddings**) and compares **ArcFace**, **MegaDescriptor**, and **DINOv2** on closed-set individual recognition.

### 4. `howler_vocal_motor_coupling.ipynb` — Linking Face Kinematics to Audio

Demonstrates how to turn 68 facial landmarks into a behavioral time series:

- Tracks normalized mouth opening across video frames of calling wild howler monkeys (*Alouatta*).
- Synchronizes the mouth-aperture curve with the field audio envelope via cross-correlation and support-vector regression (SVR).

### 5. `dyadic_facial_interaction.ipynb` — Social Interactions Between Two Primates (Starter Template)

A **CPU-only illustrative starter template** that uses synthetic 68-point landmark geometry to walk through dyadic interaction math (no GPU or sample video required):

- Computes normalized inter-face proximity across frames.
- Estimates coarse mutual facing from each individual's head-pose yaw angle and measures mouth-aperture turn-taking over time.
- Ready to adapt to your own recordings: replace the synthetic landmark generator cell with `PrimateFace().analyze()` outputs from your two-animal footage.

## Running Notebooks: Google Colab vs. Local Python

=== "Google Colab (Zero Setup)"

    1. Click any **Open in Colab** badge in the table above.
    2. For the 4 PrimateFace workflow notebooks, click **Runtime → Change runtime type → T4 GPU** (`dyadic_facial_interaction.ipynb` runs directly on CPU).
    3. Click **Runtime → Run all**. Each workflow notebook includes an automatic Colab bootstrap cell at the top that installs `primateface` and its dependencies and auto-downloads the `v1.0.0` weights from [Hugging Face](https://huggingface.co/fparodi/primateface-models) (first-time setup takes **~2–3 minutes**).

    ??? note "Running on your own photo or video in Colab"
        Click the folder icon on the left sidebar of Google Colab and drag-and-drop your `.jpg` or `.mp4` file into `/content/`, then replace the sample filename in the notebook cell with `"/content/my_monkey.jpg"`.

=== "Local Python (Workstation / Lab Server)"

    First complete **Steps 1–4** of [Installation](../getting-started/installation.md) (Python 3.10 environment, PyTorch, `.[rfdetr]`, and optional MMPose for 68-point landmarks), then install the Jupyter extras (`[dev]`) and launch JupyterLab:

    ```bash
    uv pip install -e ".[dev]"
    jupyter lab demos/notebooks/
    ```

    Expected output:

    ```text
    Jupyter Server is running at: http://localhost:8888/lab
    ```

    Open any `.ipynb` file in the browser tab. Model weights download automatically on first run and cache in `~/.cache/huggingface/`.

!!! note "Optional extras for specific local notebooks"
    - **`macaque_face_recognition.ipynb`** compares optional re-ID backends: run `uv pip install -e ".[embedding,megadescriptor,dinov2]"` locally to execute all three embedding comparisons.
    - **`quickstart.ipynb`** includes optional SLEAP `.slp` and NWB `.nwb` export cells: run `uv pip install -e ".[interop]"` locally to enable them.

## Next Steps

- Need step-by-step local setup instructions? See [Installation](../getting-started/installation.md).
- Want to look up every `Face` property and export function? See [Analysis Features & Data Export](analysis-and-io.md).
- Need to reproduce the exact benchmark tables and figures from the paper? See [Reproducibility](../paper/reproducibility.md).
