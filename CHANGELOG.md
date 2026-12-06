# Changelog

All notable changes to PrimateFace will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-11-29

### Added
- **Permissive v1.0.0 Model Stack (MIT / Apache-2.0 / BSD-3-Clause)**
  - `RF-DETR-M` (Apache-2.0) primate face detector for real-time and high-accuracy detection
  - 68-point facial landmark models: `ViTPose-L`, `HRNetV2-W18`, and `RTMPose-M`
  - `ConvNeXt-Small` 69-genus primate face classifier
  - Universal Procrustes RBF `68→48` landmark converter (NumPy-only, ~1.3 ms/face on CPU, 2.6 MB artifact)
- **Release Hygiene & Integrity**
  - Published `primateface==1.0.0` to PyPI (`pip install primateface`) via GitHub OIDC Trusted Publishing with PEP 740 attestations and NumPy `>=1.24,<3` compatibility
  - Zero-compile Python 3.12 `mmcv-lite` compatibility in `primateface/_processor.py`
  - SHA-256 checkpoint verification in model manager (`primateface/_model_manager.py`)
  - 8 curated, reproducible Jupyter tutorial notebooks under `demos/notebooks/` (including `dyadic_facial_interaction.ipynb`)
- **Data, Code & Weights Distribution**
  - PyPI package: [https://pypi.org/project/primateface/](https://pypi.org/project/primateface/)
  - Archival dataset manifests, annotations, and ViTPose-L weights on Zenodo: [https://doi.org/10.5281/zenodo.24690050](https://doi.org/10.5281/zenodo.24690050)
  - Reproducible compute capsule on Code Ocean: [https://doi.org/10.24433/CO.7043334.v1](https://doi.org/10.24433/CO.7043334.v1)
  - Pretrained models on Hugging Face: [https://huggingface.co/fparodi/primateface-models](https://huggingface.co/fparodi/primateface-models)
  - Dataset on Hugging Face: [https://huggingface.co/datasets/fparodi/PrimateFace](https://huggingface.co/datasets/fparodi/PrimateFace)
  - Code & tutorials on GitHub: [https://github.com/KordingLab/PrimateFace](https://github.com/KordingLab/PrimateFace)

### Removed
- Removed AGPL-licensed `ultralytics` / YOLO dependency and framework wrappers to guarantee a 100% permissive release stack
- Removed deprecated third-party notebooks (`infant_gaze_following.ipynb`, `facial_action_discovery.ipynb`, `landmark_demographics.ipynb`) and associated `GazeLLE` / `MotionMapper` dependencies

## [0.1.0] - 2025-08-22

### Added
- **Core Framework**
  - Cross-species primate face detection using mmdetection
  - 68-point facial landmark estimation with mmpose
  - Support for multiple primate species (macaques, marmosets, lemurs, chimpanzees, etc.)
  - COCO format annotations for standardized data handling

- **Model Support**
  - Integration with MMDetection and MMPose frameworks
  - Ultralytics YOLO support for real-time inference
  - DeepLabCut and SLEAP integration for behavioral analysis
  - Pre-trained models optimized for primate faces

- **Tools & Features**
  - Interactive GUI for pseudo-labeling and annotation refinement
  - DINOv2 feature extraction for unsupervised analysis
  - Landmark converter for 68→49 point format conversion
  - Parallel GPU processing for large-scale video analysis
  - Temporal smoothing for stable video tracking

- **Documentation & Examples**
  - 6 interactive Jupyter notebook tutorials
  - Comprehensive API documentation
  - Installation guides for multiple platforms
  - Example scripts for common workflows

### Known Issues
- VLM genus classification requires >PyTorch 2.1.0 specifically
- High GPU memory usage for batch processing (recommend 8GB+ VRAM)

## Contributing

See [CONTRIBUTING.md](.github/CONTRIBUTING.md) for information on how to contribute to PrimateFace.

## Links

- [Project Showcase](https://kordinglab.com/PrimateFace/)
- [Documentation](https://kordinglab.com/PrimateFace/docs/)
- [Tutorials](https://kordinglab.com/PrimateFace/docs/guides/tutorials/)
- [PyPI](https://pypi.org/project/primateface/)
- [Paper (bioRxiv)](https://www.biorxiv.org/content/10.1101/2025.08.12.669927)
- [Zenodo Archive](https://doi.org/10.5281/zenodo.24690050)
- [Code Ocean Capsule](https://doi.org/10.24433/CO.7043334.v1)
- [Dataset (Hugging Face)](https://huggingface.co/datasets/fparodi/PrimateFace)
- [Models (Hugging Face)](https://huggingface.co/fparodi/primateface-models)
- [GitHub](https://github.com/KordingLab/PrimateFace)
