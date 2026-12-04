# Figure & Table Reproducibility Map (`v1.0.0`)

*Looking to analyze your own primate photos or videos? You can skip this page and start with [Quickstart](../getting-started/quickstart.md)—this table is a technical index for reviewers and researchers reproducing paper figures.*

Every Main Figure (**Figs. 1–6**), Extended Data item (**ED Figs. 1–6**, **ED Tables 1–3**), and Supplementary item (**Suppl. Figs. 1–3**, **Suppl. Table 1**, **Suppl. Video 1**) in the manuscript maps directly to public MIT-licensed code in **[GitHub `v1.0.0`](https://github.com/KordingLab/PrimateFace)**, pretrained weights on **[Hugging Face Models (`fparodi/primateface-models`)](https://huggingface.co/fparodi/primateface-models)**, dataset manifests and annotations on **[Hugging Face Datasets (`fparodi/PrimateFace`)](https://huggingface.co/datasets/fparodi/PrimateFace)**, Source Data CSVs provided with the paper, and exact evaluation metrics.

!!! tip "Verify Everything Without Installing a Local GPU Stack"
    - **Zero-setup cloud run:** Launch our interactive Google Colab notebooks from **[GitHub (`demos/notebooks/`)](https://github.com/KordingLab/PrimateFace/tree/main/demos/notebooks)** (see [Interactive Tutorials](../guides/tutorials.md)) to verify detection, 68-point landmarking, 69-genus classification, and `68→48` landmark conversion end to end on a free cloud GPU.
    - **Cryptographic verification:** `PrimateFace(...)` and `demos/download_models.py` automatically check downloaded weights against their pinned SHA-256 digests in `primateface/_model_registry.py`, and `SHA256SUMS.txt` verifies the `v1.0.0` manifests, annotations, and model checkpoints from Hugging Face.

---

## 3-Step Verification Workflow

1. **Fetch & verify `v1.0.0` checkpoints and manifests** from **[Hugging Face Models](https://huggingface.co/fparodi/primateface-models)** and **[Hugging Face Datasets](https://huggingface.co/datasets/fparodi/PrimateFace)**:
   ```bash
   python demos/download_models.py ./models
   sha256sum -c SHA256SUMS.txt --ignore-missing
   ```
2. **Reproduce the end-to-end pipeline** locally with `primateface analyze` / `demos/primateface_demo.py` from **[GitHub](https://github.com/KordingLab/PrimateFace)** or in Google Colab (see [Quickstart](../getting-started/quickstart.md) and [Interactive Tutorials](../guides/tutorials.md)).
3. **Inspect paper Source Data CSVs** directly in Python, R, or any spreadsheet editor (no GPU needed):
   ```python
   import pandas as pd
   df = pd.read_csv("source_data_fig4.csv")
   print(df.head())
   ```

??? note "Core `v1.0.0` Release Files Hosted on Hugging Face"
    - **Manifests & annotations (`fparodi/PrimateFace`, 13 files):** `primateface_v1.0.0_images.parquet`, `primateface_v1.0.0_faces.parquet`, `split_manifest.parquet`, `synth_faces_final.parquet`, `det_{train,val,test}.json.gz`, `pose_{train,val,test}.json.gz`, `tier1_license_attribution.csv`, `tier2_hydration_table.parquet`, and `hydrate_tier2.py`.
    - **Model checkpoints (`fparodi/primateface-models`, 9 checkpoints):** `primateface_rfdetr_m_v1.0.0.pth`, `primateface_vitpose_l_v1.0.0.pth`, `primateface_rtmpose_m_v1.0.0.pth`, `primateface_hrnet_w18_v1.0.0.pth`, `dlc3_rtmpose_m_v1.0.0.pt`, `lp2_resnet18_v1.0.0.ckpt`, `sleap_convnext_tiny_v1.0.0.ckpt`, `primateface_genus_convnext_s_v1.0.0.pth`, and `primateface_68to48_procrustes_krr_v1.0.0.npz`.
    - **Documentation & checksums:** `README.md`, `LICENSE_SUMMARY.md`, and `SHA256SUMS.txt`.

---

## Complete 34-Row Reproducibility Map (Supplementary Table 2)

New to the metrics in the rightmost column? See the plain-English [Evaluation & Metrics Glossary](../reference/evaluation.md).

| Display Item | Public Entrypoint(s) (GitHub `v1.0.0`) | Detection Model(s) | Landmark / Other Model(s) | Source Data / Archive | Evaluation Metric(s) |
|---|---|---|---|---|---|
| **Fig. 1** | Illustrator schematic (workflow & scope); `primateface/cli.py`; `demos/primateface_demo.py` | `primateface_rfdetr_m_v1.0.0.pth` | `primateface_vitpose_l_v1.0.0.pth`; `primateface_genus_convnext_s_v1.0.0.pth`; `primateface_68to48_procrustes_krr_v1.0.0.npz` | GitHub `v1.0.0` & Hugging Face (`fparodi/primateface-models`) | Overview schematic (N/A) |
| **Fig. 2** | `demos/visualize_coco_annotations.py`; `demos/primateface_demo.py` | N/A (curated corpus crops) | 68-pt annotations / `primateface_vitpose_l_v1.0.0.pth` | `primateface_v1.0.0_images.parquet`; `primateface_v1.0.0_faces.parquet` | Qualitative across 6 superfamilies |
| **Fig. 3a** | `evals/compare_det_models.py`; `demos/primateface_demo.py` | Legacy v0.1.0 Cascade R-CNN R101; human detector; Grounding DINO | N/A | Legacy v0.1.0 qualitative tiles (HF root `detection/`) | Qualitative detection comparison |
| **Fig. 3b** | `primateface/core.py`; `evals/compare_det_models.py`; `evals/core/metrics.py` | `primateface_rfdetr_m_v1.0.0.pth` (HF) | N/A | `source_data_fig3.csv` (paper); `det_test.json.gz` (HF Datasets) | AP@0.50:0.95; AP@0.50; AP@0.75 (200 group-bootstrap resamples) |
| **Fig. 3c** | `evals/compare_det_models.py`; `evals/score_scrfd_canonical_test.py` | RetinaNet-R50 (human-only, NHP-only, joint; 2 seeds); off-the-shelf InsightFace SCRFD-10G | N/A | `source_data_fig3.csv` (paper); `det_test.json.gz` (HF Datasets) | AP@0.50:0.95 (2,000 group-bootstrap resamples); SCRFD recall@0.50 & IoU ≥ 0.10 |
| **Fig. 3d** | `primateface/core.py`; `evals/core/metrics.py` | 7 matched-budget RF-DETR-M models (3,000 boxes each) | N/A | `source_data_fig3.csv` (paper) | 7×6 superfamily transfer AP@0.50:0.95 (×100) |
| **Fig. 4a** | `evals/compare_pose_models.py`; `demos/primateface_demo.py` | N/A (reference crops) | Legacy v0.1.0 HRNetV2-W18 (PF-68-Pose); human 68-pt model; DLC-55-MFace | Legacy v0.1.0 qualitative tiles (HF root `pose/`) | Qualitative landmark comparison (display floor 0.30) |
| **Fig. 4b** | `configs/release_v1.0.0/vitpose_l_68kpt_v1.0.0_config.py`; `evals/core/metrics.py` | N/A (curated reference boxes) | `primateface_vitpose_l_v1.0.0.pth` (HF) | `source_data_fig4.csv` (paper); `pose_test.json.gz` (HF Datasets) | Median, IQR, and 95th-percentile visible-landmark NME (% face size) |
| **Fig. 4c** | `configs/release_v1.0.0/hrnetv2_w18_dark_68kpt_v1.0.0_config.py`; `evals/core/metrics.py` | N/A (reference boxes) | ImageNet-init HRNetV2-W18 (human-only, NHP-only, joint; 16k faces/arm, 2 seeds) | `source_data_fig4.csv` (paper) | Cross-domain NME (% face size; 2,000 group-bootstrap resamples) |
| **Fig. 4d** | `configs/release_v1.0.0/hrnetv2_w18_dark_68kpt_v1.0.0_config.py`; `evals/core/metrics.py` | N/A (reference boxes) | 7 matched-budget ImageNet-init HRNetV2-W18 models (2,000 faces each) | `source_data_fig4.csv` (paper) | 7×6 superfamily transfer median NME (% face size) |
| **Fig. 4e–f** | `configs/release_v1.0.0/`; `evals/dlc/evaluate_nme.py`; `evals/lightning_pose/evaluate_lpose_nme.py`; `evals/sleap/evaluate_sleap_nme.py` | N/A (curated reference boxes) | `primateface_vitpose_l_v1.0.0.pth`; `dlc3_rtmpose_m_v1.0.0.pt`; `primateface_rtmpose_m_v1.0.0.pth`; `primateface_hrnet_w18_v1.0.0.pth`; `lp2_resnet18_v1.0.0.ckpt`; `sleap_convnext_tiny_v1.0.0.ckpt` | `source_data_fig4.csv` (paper); `pose_test.json.gz` (HF Datasets) | Median & IQR NME (% face size; 1,000 group-bootstrap); eye-region px discrepancy |
| **Fig. 5a–b** | `demos/classify_genus.py`; `demos/primateface_demo.py` | `primateface_rfdetr_m_v1.0.0.pth` | `primateface_genus_convnext_s_v1.0.0.pth` (HF) | `source_data_fig5.csv` (paper) | Top-1 & Top-5 accuracy; 55-genus macro-F1; independent-ID Top-1 |
| **Fig. 5c** | `demos/train_attribute_heads.py` | N/A (face crops) | Frozen DINOv3-L + BioCLIP 2.5 multi-task MLP heads (`demos/train_attribute_heads.py`) | `source_data_fig5.csv` (paper); `primateface_v1.0.0_faces.parquet` (HF Datasets) | Held-out accuracy, macro-F1, and majority baseline (n = 1,617; age n = 1,608) |
| **Fig. 5d–f** | `landmark-converter/procrustes_krr_converter.py`; `landmark-converter/convert_coco_68to48.py`; `landmark-converter/train.py` | N/A (paired frames) | `primateface_68to48_procrustes_krr_v1.0.0.npz`; baseline attention-MLP (Fig. 5f) | `source_data_fig5.csv` (paper) | Per-landmark pixel error & % IOD (outer-eye-corner distance) |
| **Fig. 6a–c** | `demos/notebooks/macaque_face_recognition.ipynb`; `primateface/_embedding.py` | `primateface_rfdetr_m_v1.0.0.pth` | `primateface_vitpose_l_v1.0.0.pth`; frozen DINOv3-B/16; InsightFace ArcFace (`w600k_r50`) | `source_data_fig6.csv` (paper) | Held-out gallery-vs-query ID accuracy; paired individual-clustered bootstrap (1,000 resamples) |
| **Fig. 6d–g** | `demos/notebooks/howler_vocal_motor_coupling.ipynb`; `primateface/analysis/kinematics.py` | `primateface_rfdetr_m_v1.0.0.pth` | `primateface_vitpose_l_v1.0.0.pth` (zero retraining) | `source_data_fig6.csv` (paper) | Mouth–audio cross-correlation r & excess coupling Δr vs circular-shift null (one-sided Wilcoxon) |
| **Fig. 6h–j** | `primateface/core.py`; `primateface/analysis/kinematics.py`; `primateface/analysis/symmetry.py` | `primateface_rfdetr_m_v1.0.0.pth` | `primateface_vitpose_l_v1.0.0.pth` (zero retraining) | `source_data_fig6.csv` (paper) | Adams's K_mult (5,000 tip permutations); natural-log PGLS β & two-sided P; blind human ratio Pearson r |
| **ED Fig. 1a–c** | `demos/classify_genus.py`; `demos/train_attribute_heads.py`; `evals/plot_genus_distribution.py` | `primateface_rfdetr_m_v1.0.0.pth` | `primateface_genus_convnext_s_v1.0.0.pth`; frozen DINOv3-L + BioCLIP 2.5 MLP heads | `source_data_ed_fig1.csv` (paper) | Corpus counts; attribute accuracy & macro-F1; genus Top-1/Top-5/ECE/selective coverage |
| **ED Fig. 2a** | `evals/eval_genera.py`; `evals/visualize_eval_results.py` | `primateface_rfdetr_m_v1.0.0.pth` | `primateface_vitpose_l_v1.0.0.pth` | `source_data_ed_fig2.csv` (paper) | Superfamily AP@0.50:0.95 (200 group-bootstrap); per-genus median NME (1,000 group-bootstrap) |
| **ED Fig. 2b** | `evals/compare_det_models.py`; `evals/core/metrics.py` | 4-fold RF-DETR-M & RetinaNet-R50 (*Macaca* vs multi-genus) | 4-fold ImageNet-init HRNetV2-W18 (3 seeds; *Macaca* vs multi-genus) | `source_data_ed_fig2.csv` (paper) | 20-unseen-genus AP@0.50:0.95 & visible-landmark NME (% face size) |
| **ED Fig. 3a–d** | `primateface/core.py`; `evals/core/metrics.py` | `primateface_rfdetr_m_v1.0.0.pth` (3a); pre-release RF-DETR-M (3c) | `primateface_vitpose_l_v1.0.0.pth` (3b, 3d) | `source_data_ed_fig3.csv` (paper) | Image-level face-absent FPR sweep; stratified pose/occlusion NME; size-stratified P/R/F1 & COCO area AP |
| **ED Fig. 4a–e** | `landmark-converter/procrustes_krr_converter.py`; `landmark-converter/convert_coco_68to48.py` | N/A (paired frames / landmarks) | `primateface_68to48_procrustes_krr_v1.0.0.npz`; `primateface_{vitpose_l,rtmpose_m,hrnet_w18}_v1.0.0.pth` | `source_data_ed_fig4.csv` (paper) | Procrustes PCA NME (% IOD); readout macro ROC-AUC; date-disjoint 5-fold CV % IOD |
| **ED Fig. 5a–c** | `configs/release_v1.0.0/hrnetv2_w18_dark_68kpt_v1.0.0_config.py`; `evals/core/metrics.py` | N/A (reference boxes) | 6-arm ImageNet-init HRNetV2-W18-DARK (2 seeds/arm) | `source_data_ed_fig5.csv` (paper); `synth_faces_final.parquet` (HF Datasets) | Visible-landmark NME (% face size; 2,000 group-bootstrap resamples) |
| **ED Fig. 6a** | `demos/notebooks/macaque_face_recognition.ipynb`; `primateface/_embedding.py` | `primateface_rfdetr_m_v1.0.0.pth` | `primateface_vitpose_l_v1.0.0.pth`; frozen DINOv3-B/16; ArcFace; SigLIP 2 | `source_data_ed_fig6.csv` (paper) | Zero-shot cosine nearest-neighbor Rank-1 retrieval (individual-clustered bootstrap) |
| **ED Fig. 6b** | `demos/notebooks/lemur_video_timestamping.ipynb`; `demos/primateface_demo.py` | `primateface_rfdetr_m_v1.0.0.pth` | N/A | `source_data_ed_fig6.csv` (paper) | Frame-level face-presence rate, detected intervals, and interior gap lengths |
| **ED Fig. 6c** | `primateface/core.py`; `primateface/analysis/kinematics.py` | `primateface_rfdetr_m_v1.0.0.pth` | `primateface_vitpose_l_v1.0.0.pth`; frozen DINOv3-L delta | `source_data_ed_fig6.csv` (paper) | Cross-species AU retrieval ROC-AUC (10,000 within-species permutations; LOSO checks) |
| **ED Table 1** | `dataset/README.md` (manifest schema & accounting); [Dataset Reference](../reference/dataset.md) | Curation pipeline (multi-scale detector + SAM 3 + VLM verification) | Offline curation classifiers (separate from shipped runtime models) | `table1_source.csv` (paper); `primateface_v1.0.0_{images,faces}.parquet` (HF Datasets) | Exact reconciled image, face, group, capture-type, and license counts |
| **ED Table 2** | `landmark-converter/README.md`; `primateface/analysis/constants.py` | N/A | Unified 104-landmark correspondence dictionary (COCO-68 / DLC-55 / PF-48) | Extended Data Tables workbook (paper) & GitHub docs | Anatomical mapping & 4-state visibility specification (N/A) |
| **ED Table 3** | [Model Zoo](../guides/models.md); `primateface/cli.py` (`primateface models list`) | `primateface_rfdetr_m_v1.0.0.pth` | All `v1.0.0` shipped & external companion checkpoints | Extended Data Tables workbook & Source Data (paper) | Capability scope & benchmark summary |
| **Suppl. Fig. 1** | `demos/visualize_coco_annotations.py`; `demos/primateface_demo.py` | `primateface_rfdetr_m_v1.0.0.pth` | 68-pt facial landmark overlays | `primateface_v1.0.0_faces.parquet` (HF Datasets) | Qualitative morphological diversity |
| **Suppl. Fig. 2a–b** | `dinov2/dinov2_cli.py`; `dinov2/selection.py` | Cascade R-CNN R101 (2b sampling curve) | Offline curation taxonomy pipeline (2a); frozen DINOv2-base (2b) | `primateface_v1.0.0_images.parquet` (HF Datasets) | Taxonomic agreement counts; observed AP@0.50:0.95 across 500–7,235 budgets |
| **Suppl. Fig. 3a–c** | `demos/notebooks/macaque_face_recognition.ipynb`; `demos/notebooks/howler_vocal_motor_coupling.ipynb`; `primateface/analysis/kinematics.py` | `primateface_rfdetr_m_v1.0.0.pth` | `primateface_vitpose_l_v1.0.0.pth`; frozen DINOv3-B/16 (3a) | `source_data_fig6.csv`; `source_data_ed_fig6.csv` (paper) | Rank-1 cosine retrieval; clip-level mouth–audio r & Δr; genus FI & IOR exemplars |
| **Suppl. Table 1** | Literature & resource comparison matrix | N/A | 22 prior primate vision/facial resource families vs PrimateFace `v1.0.0` | Supplementary Information document | Qualitative & published-scale comparison |
| **Suppl. Video 1** | `demos/notebooks/howler_vocal_motor_coupling.ipynb`; `demos/primateface_demo.py` | `primateface_rfdetr_m_v1.0.0.pth` | `primateface_vitpose_l_v1.0.0.pth` (zero retraining) | `Supplementary_Video_1_Alouatta_vocal_motor.mp4` (7.14 MB) | Live 68-pt landmark & inner-lip aperture tracking synced to field audio |

---

## Related Documentation

- **[Paper & Citation](index.md)** — Full author list, key findings, and BibTeX.
- **[Dataset Reference](../reference/dataset.md)** — Hugging Face `v1.0.0` Parquet/COCO schema and `SHA256SUMS.txt` verification.
- **[Evaluation & Metrics](../reference/evaluation.md)** — Plain-English metric definitions and `evals/` CLI examples.
- **[Model Zoo](../guides/models.md)** — All `v1.0.0` checkpoints, sizes, licenses, and hardware trade-offs.
