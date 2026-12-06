# PrimateFace v1.0.0 Dataset

## Overview

The **PrimateFace v1.0.0** dataset is a curated, taxonomically broad resource for primate face analysis spanning **240,241 real non-human primate images** containing **291,231 verified face bounding boxes** (**240,516 training-usable faces** ≥32 px) across **69 genera** and all **six primate superfamilies** (*Lemuroidea*, *Lorisoidea*, *Tarsioidea*, *Ceboidea*, *Cercopithecoidea*, and *Hominoidea*), with 55 genera represented by at least 200 images.

- **68-point facial landmarks:** Annotated on **158,012** faces clear enough for reliable keypoint placement, with 4-state per-landmark visibility (`visible`, `hidden`, `unsure`, `out-of-frame`).
- **Six observable facial attributes:** Predicted across **281,520** attribute-labeled faces (teeth visibility, mouth openness, head tilt/pitch, apparent age class, head turn/yaw, and facial occlusion).
- **Group-disjoint 80/10/10 splits:** All images are clustered into **221,570** independent image/video groups before splitting so related frames and near-duplicates never leak across train/val/test.
- **Training-only synthetic supplement:** **36,360** synthetic faces (**15,894** thinned subset), strictly excluded from all evaluation splits (`synth_faces_final.parquet`).

## Dataset Access

- **Zenodo Archive (permanent DOI):** [https://doi.org/10.5281/zenodo.24690050](https://doi.org/10.5281/zenodo.24690050) (archival manifests, COCO annotations, attribute predictions, and ViTPose-L weights)
- **Hugging Face Dataset (gated research access):** [https://huggingface.co/datasets/fparodi/PrimateFace](https://huggingface.co/datasets/fparodi/PrimateFace)
  - Full manifests (`primateface_v1.0.0_images.parquet`, `primateface_v1.0.0_faces.parquet`, `split_manifest.parquet`, `synth_faces_final.parquet`)
  - Canonical COCO-format detection and pose splits (`det_{train,val,test}.json.gz`, `pose_{train,val,test}.json.gz`)
  - Tier-1 openly licensed image archives (**34,623 images**, 14.41%) with `tier1_license_attribution.csv`
  - Tier-2 hydration metadata (**205,618 images**, 85.59%) with persistent URLs/IDs/SHA-256 hashes and `hydrate_tier2.py`
- **Hugging Face Model Weights (public):** [https://huggingface.co/fparodi/primateface-models](https://huggingface.co/fparodi/primateface-models) (`SHA256SUMS.txt` verified)
- **Code & Tutorials:** [GitHub (`KordingLab/PrimateFace`)](https://github.com/KordingLab/PrimateFace) · [PyPI (`pip install primateface`)](https://pypi.org/project/primateface/) · [Code Ocean (`10.24433/CO.7043334.v1`)](https://doi.org/10.24433/CO.7043334.v1)

## Two-Tier Licensing & Usage Guidelines

1. **Tier-1 (34,623 images, 14.41%):** Openly licensed media redistributed directly as image bytes with per-image license and attribution records (`tier1_license_attribution.csv`).
2. **Tier-2 (205,618 images, 85.59%):** Distributed as full annotations, provenance metadata, and persistent provider identifiers, URLs, or SHA-256 content hashes under each source's original license terms.
3. **Ethical scope:** PrimateFace measures observable facial geometry, kinematics, facial attributes, and genus identity; it is not validated for inferring internal emotions, pain, eye gaze, or species identity within a genus, and must not be used for unauthorized surveillance.

## Citation

If you use the PrimateFace dataset or models, please cite:

```bibtex
@article{parodi2025primateface,
  title={PrimateFace: A machine learning resource for automated primate face analysis},
  author={Parodi, Felipe and Matelsky, Jordan K. and Lamacchia, Alessandro P. and Segado, Melanie and Jiang, Yaoguang and Regla-Vargas, Alejandra and Sofi, Liala and Kimock, Clare and Waller, Bridget M. and Platt, Michael L. and Kording, Konrad P.},
  journal={bioRxiv},
  year={2025},
  doi={10.1101/2025.08.12.669927}
}
```

Dataset: [https://huggingface.co/datasets/fparodi/PrimateFace](https://huggingface.co/datasets/fparodi/PrimateFace) | Models: [https://huggingface.co/fparodi/primateface-models](https://huggingface.co/fparodi/primateface-models)

## Contact

- Email: [primateface@gmail.com](mailto:primateface@gmail.com)
- Felipe Parodi: [fparodi@upenn.edu](mailto:fparodi@upenn.edu)
