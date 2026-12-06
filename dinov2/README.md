# DINOv2 Feature Extraction and Analysis

Extract, visualize, and subsample DINOv2 image embeddings for primate face datasets (UMAP clustering, active-learning subset selection, and patch/attention visualization).

![DINOv2 Attention Heatmaps](../docs/visuals/dinov2.png)

## Installation

Requires Python `3.10+` (`>=3.9` supported) with PyTorch installed:

```bash
pip install "primateface[dinov2]"
# Or from a local git clone: uv pip install -e ".[dinov2]"
```

## Core Usage

### 1. Extract Features

```python
from dinov2 import DINOv2Extractor

extractor = DINOv2Extractor(model_name="facebook/dinov2-base")
embeddings, image_ids = extractor.extract_from_directory("./images/")
```

```bash
python -m dinov2.dinov2_cli extract \
    --input ./images/ \
    --output embeddings.pt
```

### 2. Visualize Features (UMAP)

```python
from dinov2 import UMAPVisualizer

viz = UMAPVisualizer()
viz.fit_transform(embeddings)
viz.cluster(n_clusters=5)
viz.plot_interactive("umap.html", image_paths=image_ids)
```

```bash
python -m dinov2.dinov2_cli visualize \
    --embeddings embeddings.pt \
    --output viz.html \
    --interactive \
    --n-clusters 5 \
    --show-images
```

### 3. Select Diverse Subset

```python
from dinov2 import DiverseImageSelector

selector = DiverseImageSelector(strategy="hybrid")
indices, selected_ids = selector.select(embeddings, n_samples=1000, image_ids=image_ids)
```

```bash
python -m dinov2.dinov2_cli select \
    --embeddings embeddings.pt \
    --n 1000 \
    --strategy hybrid \
    --output subset.txt
```

## Reference

| Model (`--model`) | Params | Dim | Selection (`--strategy`) | Key CLI Options (Defaults) |
|---|---|---|---|---|
| `facebook/dinov2-small` | 21M | 384 | `random` — uniform baseline | `--batch-size` (`32`), `--num-workers` (`4`) |
| `facebook/dinov2-base` *(default)* | 86M | 768 | `cluster` — K-means coverage | `--device` (auto `cuda`/`cpu`) |
| `facebook/dinov2-large` | 300M | 1024 | `fps` — farthest-point diversity | `--n-clusters` (`100`), `--n-neighbors` (`15`) |
| `facebook/dinov2-giant` | 1.1B | 1536 | `hybrid` *(default)* — K-means + FPS | `--min-dist` (`0.1`), `--metric` (`cosine`) |

For patch/attention maps (`python -m dinov2.dinov2_cli patches --images ./images/ --output ./patches/`) and empirical selection recommendations, see the [Annotation & Selection Guide](../docs/guides/annotation-and-selection.md).

## Documentation

- **[Annotation & Selection Guide](../docs/guides/annotation-and-selection.md)** — Pseudo-labeling workflow, DINOv2 UMAP visualization, and empirical selection tips
- **[Main Documentation](https://kordinglab.com/PrimateFace/docs/)** — Complete PrimateFace documentation
- **[DINOv2 Paper](https://arxiv.org/abs/2304.07193)** — Oquab et al. (2023)
