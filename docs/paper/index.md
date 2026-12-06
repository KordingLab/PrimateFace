# Paper & Citation

## PrimateFace: A machine learning resource for automated primate face analysis

### Authors

Felipe Parodi<sup>1\*</sup>, Jordan K. Matelsky<sup>2,3</sup>, Alessandro P. Lamacchia<sup>4</sup>, Melanie Segado<sup>2</sup>, Yaoguang Jiang<sup>1,5,6</sup>, Alejandra Regla-Vargas<sup>7</sup>, Liala Sofi<sup>1</sup>, Clare Kimock<sup>8</sup>, Bridget M. Waller<sup>8</sup>, Michael L. Platt<sup>1,5,6\*</sup>, Konrad P. Kording<sup>1,6,9\*</sup>

### Affiliations

1. Department of Neuroscience, University of Pennsylvania, Philadelphia, PA, USA
2. Department of Bioengineering, University of Pennsylvania, Philadelphia, PA, USA
3. Johns Hopkins University Applied Physics Laboratory, Laurel, MD, USA
4. Department of Pathobiology, School of Veterinary Medicine, University of Pennsylvania, Philadelphia, PA, USA
5. Department of Marketing, University of Pennsylvania, Philadelphia, PA, USA
6. Department of Psychology, University of Pennsylvania, Philadelphia, PA, USA
7. Department of Sociology, University of Pennsylvania, Philadelphia, PA, USA
8. Department of Psychology, Nottingham Trent University, Nottingham, UK
9. Learning in Machines & Brains, CIFAR, Toronto, Canada

<sup>\*</sup> **Corresponding authors:** `fparodi@upenn.edu`, `mplatt@pennmedicine.upenn.edu`, `kording@upenn.edu`

---

## Quick-Access Resources

| Resource | Link / Identifier | What You Will Find |
|---|---|---|
| **Preprint (bioRxiv)** | [10.1101/2025.08.12.669927](https://www.biorxiv.org/content/10.1101/2025.08.12.669927) | Full manuscript, methods, and biological case studies. |
| **PyPI (`v1.0.0`)** | [pypi.org/project/primateface](https://pypi.org/project/primateface/) | Installable Python package (`pip install primateface` / `pip install "primateface[rfdetr]"`). |
| **GitHub (`v1.0.0`)** | [KordingLab/PrimateFace](https://github.com/KordingLab/PrimateFace) | MIT-licensed source code, CLI, configs, 8 tutorial notebooks, and `evals/`. |
| **Zenodo Archive** | [10.5281/zenodo.24690050](https://doi.org/10.5281/zenodo.24690050) | Archival `v1.0.0` manifests, COCO annotations, attribute predictions, and ViTPose-L weights. |
| **Code Ocean Capsule** | [10.24433/CO.7043334.v1](https://doi.org/10.24433/CO.7043334.v1) | Reproducible Dockerfile compute capsule with bundled core weights and verified demos. |
| **Hugging Face Models** | [fparodi/primateface-models](https://huggingface.co/fparodi/primateface-models) | Public `v1.0.0` pretrained weights (auto-downloaded by `primateface`). |
| **Hugging Face Dataset** | [fparodi/PrimateFace](https://huggingface.co/datasets/fparodi/PrimateFace) | Curated `v1.0.0` manifests, COCO annotations, Tier-1 media, and Tier-2 hydration table (gated research access). |
| **Reproducibility Map** | [Figure & Table Map](reproducibility.md) | Mapping from every figure and table to scripts, checkpoints, and Source Data. |

---

## Key Findings in 4 Bullet Points

- **A broad 69-genus primate face resource:** PrimateFace `v1.0.0` curates **240,241 real images** and **291,231 verified faces** spanning **69 genera across all six primate superfamilies** (`158,012` faces with 68-point landmarks and `281,520` with six observable facial attributes), partitioned into leakage-free group-disjoint splits. See [Dataset Reference](../reference/dataset.md).
- **Taxonomic diversity beats clade specialists:** At matched training budgets, training across diverse primate clades cuts landmark placement error by **38–59% overall** (`42–64%` versus specialists' out-of-clade error) and reduces error on **20 completely unseen genera by 52.2%** compared with single-genus (*Macaca*) training.
- **Joint human–primate training bridges the species gap:** Standard human face detectors miss most non-human primates (off-the-shelf SCRFD-10G recovers only `22.7%` of faces on `det_test` at confidence ≥ `0.50`). Joint human–primate training resolves these failures on non-human primates while largely preserving human benchmark accuracy.
- **Three validated biological applications:** Without task-specific landmark retraining, PrimateFace powers (1) individual face recognition in macaques, (2) wild *Alouatta* (howler monkey) vocal–motor coupling between mouth opening and field audio, and (3) comparative craniofacial morphometrics across 55 primate genera.

---

## How to Cite

!!! tip "Which Citation Should I Use?"
    Cite the **manuscript** (`parodi2025primateface`) for any work using PrimateFace methods, code, pretrained weights, or dataset resources, and note the exact release version (`v1.0.0`) used from [Hugging Face](https://huggingface.co/fparodi/primateface-models) and [GitHub](https://github.com/KordingLab/PrimateFace).

*Tip: Copy the BibTeX block below and import it directly into **Zotero**, **Mendeley**, or **Paperpile** (or paste into a `.bib` file).*

```bibtex
@article{parodi2025primateface,
  title   = {PrimateFace: A machine learning resource for automated primate face analysis},
  author  = {Parodi, Felipe and Matelsky, Jordan K. and Lamacchia, Alessandro P. and Segado, Melanie and Jiang, Yaoguang and Regla-Vargas, Alejandra and Sofi, Liala and Kimock, Clare and Waller, Bridget M. and Platt, Michael L. and Kording, Konrad P.},
  journal = {bioRxiv},
  year    = {2025},
  doi     = {10.1101/2025.08.12.669927}
}
```

---

## Next Steps

- **[Figure & Table Reproducibility Map](reproducibility.md)** — Trace every figure, Extended Data item, and Supplementary table to code and data.
- **[Quickstart](../getting-started/quickstart.md)** — Run PrimateFace on your own primate photos in 3 lines of Python.
- **[Model Zoo](../guides/models.md)** — Compare all `v1.0.0` detectors, landmark models, and pose-framework checkpoints.
