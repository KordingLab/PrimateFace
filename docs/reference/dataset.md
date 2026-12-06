# Dataset Reference (`v1.0.0`)

The **PrimateFace `v1.0.0` dataset** is a curated, taxonomically broad collection of non-human primate face annotations spanning **69 genera across all six primate superfamilies**. Every image is linked to verified face boxes, provenance and license records, and leakage-free train/validation/test splits so researchers can audit taxonomic coverage, train custom models, or analyze craniofacial variation.

!!! info "Only analyzing your own photos or videos?"
    **Only analyzing your own photos or videos? You do NOT need to download this dataset.** Pretrained PrimateFace models auto-download separately when you run `PrimateFace()`—start with the [Quickstart](../getting-started/quickstart.md) instead.

!!! tip "Plain-English File Formats (No GPU Required)"
    You can inspect the full dataset manifests on any laptop in seconds—no GPU needed. The release uses two standard open formats:

    - **Parquet (`.parquet`)** — A fast, compressed tabular file (like a spreadsheet or CSV, but 5–10× smaller and quicker to load in Python or R without scrambling column types).
    - **COCO JSON (`.json.gz`)** — Compressed text files in the standard computer-vision format storing image dimensions, face bounding boxes, and 68-point landmark coordinates for training or evaluating models.

---

## Corpus at a Glance

| Measure | `v1.0.0` Count | Biological & Curation Context |
|---|---|---|
| **Real non-human primate (NHP) images** | **240,241** | `93.5%` still photos, `2.4%` confirmed video frames (≥922 recordings), `4.1%` mixed public benchmark; `84.7%` single-face / `15.3%` multi-face. |
| **Verified face boxes** | **291,231** | `240,516` training-usable faces (≥32 px); `2,014` co-occurring human faces marked so detectors skip human faces during training and focus on non-human primates. |
| **68-point landmarked faces** | **158,012** | Annotated with 4-state per-landmark visibility (`visible`, `hidden`, `unsure`, `out-of-frame`). |
| **Attribute-labeled faces** | **281,520** | Predictions for 6 observable attributes: teeth visibility, mouth openness, head tilt (pitch), apparent age class, head turn (yaw), and facial occlusion. |
| **Taxonomic breadth** | **69 label-genera** | `55` genera with ≥200 images across all 6 primate superfamilies (*Lemuroidea*, *Lorisoidea*, *Tarsioidea*, *Ceboidea*, *Cercopithecoidea*, *Hominoidea*). |
| **Independent groups** | **221,570** | Near-duplicates and video frames are clustered before building leakage-free **80 / 10 / 10** train / val / test splits. |
| **Synthetic supplement** | **36,360** (`15,894` thinned—deduplicated/balanced subset) | **Strictly training-only** synthetic faces (`synth_faces_final.parquet`); completely excluded from all validation and test splits. |

!!! note "Why Group-Disjoint Splits & 4-State Visibility Matter"
    - **Leakage-free splits:** If frame 10 of a lemur video is in training and frame 11 is in testing, a model looks artificially accurate. Clustering all `240,241` images into `221,570` independent groups ensures every frame from the same video or photo burst stays in the same split.
    - **4-state landmark visibility:** In profile views or behind branches, some facial points cannot be seen. Every landmark carries a visibility state (`visible`, `hidden`, `unsure`, or `out-of-frame`) so downstream kinematic analyses can filter out occluded landmarks cleanly.

---

## Two-Tier Licensing Explained Simply

Primate photographs online carry different copyright terms. To maximize openness while respecting every photographer and repository license, PrimateFace `v1.0.0` separates images into two transparent tiers:

- **Tier-1 (`34,623` images, `14.41%`):** Openly licensed images (e.g., Creative Commons / public domain) distributed **directly as image files** on [Hugging Face Datasets (`fparodi/PrimateFace`)](https://huggingface.co/datasets/fparodi/PrimateFace), accompanied by per-image license and author credit in `tier1_license_attribution.csv`.
- **Tier-2 (`205,618` images, `85.59%`):** Full bounding boxes, 68-point landmarks, attributes, split assignments, and provenance metadata distributed alongside persistent URLs, archive/provider IDs, or SHA-256 content hashes. Researchers use the bundled `hydrate_tier2.py` helper to fetch Tier-2 media directly from original sources under each provider's terms.

??? note "How Tier-2 Hydration Works (`hydrate_tier2.py`)"
    Instead of redistributing copyrighted media files directly, the [Hugging Face dataset release](https://huggingface.co/datasets/fparodi/PrimateFace) ships `tier2_hydration_table.parquet` alongside `hydrate_tier2.py`. Running the script reads the table, fetches available public URLs under the original provider's terms, and checks each downloaded file against its recorded SHA-256 content hash so your local copy matches the exact pixels used in the annotations.

!!! warning "Responsible Use & Ethical Scope"
    PrimateFace measures observable facial geometry, kinematics, visible attributes, and genus identity. It is **not** validated for inferring internal emotions, pain, eye gaze, or species identity within a genus, and must not be used for unauthorized surveillance. See [Scope & Ethics](../getting-started/scope.md).

---

## Hugging Face `v1.0.0` Dataset File Map

The `v1.0.0` dataset release is archived on **[Zenodo (`10.5281/zenodo.24690050`)](https://doi.org/10.5281/zenodo.24690050)** and mirrored for programmatic access on **[Hugging Face Datasets (`fparodi/PrimateFace`)](https://huggingface.co/datasets/fparodi/PrimateFace)** (gated research access), with pretrained model checkpoints on **[Hugging Face Models (`fparodi/primateface-models`)](https://huggingface.co/fparodi/primateface-models)**, package releases on **[PyPI (`primateface`)](https://pypi.org/project/primateface/)**, and code on **[GitHub (`KordingLab/PrimateFace`)](https://github.com/KordingLab/PrimateFace)**.

| File in `v1.0.0` Release | Format | Contents |
|---|---|---|
| `primateface_v1.0.0_images.parquet` | Parquet | Image-level metadata, genus/superfamily labels, capture type, license tier, and group IDs (`240,241` rows). |
| `primateface_v1.0.0_faces.parquet` | Parquet | Face-level boxes, landmark availability, 6 observable attributes, and quality flags (`291,231` rows). |
| `split_manifest.parquet` | Parquet | Canonical group-disjoint 80 / 10 / 10 `train`, `val`, and `test` assignments (`221,570` groups). |
| `synth_faces_final.parquet` | Parquet | Training-only synthetic faces (`36,360` total; `15,894` thinned—deduplicated/balanced—subset). |
| `det_{train,val,test}.json.gz` | COCO JSON (gzip) | Canonical detection annotations (`det_test` has *n* = 23,897 images / 28,912 faces). |
| `pose_{train,val,test}.json.gz` | COCO JSON (gzip) | Canonical 68-point landmark annotations (`pose_test` has *n* = 15,814 faces). |
| `tier1_license_attribution.csv` | CSV | Per-image license, source, and creator attribution for all `34,623` Tier-1 images. |
| `tier2_hydration_table.parquet` | Parquet | Persistent URLs, provider IDs, and SHA-256 hashes for all `205,618` Tier-2 images. |
| `hydrate_tier2.py` | Python script | Helper script to download and verify Tier-2 images under original provider terms. |
| `SHA256SUMS.txt` | Text checksums | Cryptographic checksums for the `v1.0.0` manifests, annotations, and model weights. |

### Verify Download Integrity

After downloading the release files from Hugging Face, run `sha256sum` from your download root directory to check that no files were corrupted in transit:

```bash
sha256sum -c SHA256SUMS.txt --ignore-missing
```

Expected output shows `OK` next to each verified file.

---

## Inspecting the Manifest in Python or R

=== "Python (pandas)"

    ```python
    import pandas as pd

    faces = pd.read_parquet("primateface_v1.0.0_faces.parquet")
    print(f"Faces: {len(faces):,} | Columns: {len(faces.columns)}")
    print(faces.head(3))
    ```

    Expected output:

    ```text
    Faces: 291,231 | Columns: ...
    ...
    ```

=== "R (arrow)"

    ```r
    # Install once: install.packages("arrow")
    faces <- arrow::read_parquet("primateface_v1.0.0_faces.parquet")
    dim(faces)
    # [1] 291231 ...
    ```

---

## Related Pages

- **[Paper & Citation](../paper/index.md)** — Full manuscript summary, author list, and BibTeX for citing the dataset.
- **[Evaluation & Metrics](evaluation.md)** — How detection AP, landmark NME, and group-disjoint splits are scored on `det_test` and `pose_test`.
- **[Model Zoo](../guides/models.md)** — Pretrained `v1.0.0` models trained on these splits.
- **[Contribute Data](../contribute.md)** — Share new primate photos or field videos to expand underrepresented genera.
