# Landmark Converter (`v1.0.0`)

Convert 68-point COCO primate facial landmarks to the 48-point human–macaque overlap scheme (`68↔48`) without retraining.

![Landmark Converter](../docs/visuals/lndmrkcv.png)

## Recommended (`v1.0.0`): Universal Procrustes RBF Converter (NumPy-only)

The released `v1.0.0` converter (`procrustes_krr_converter.py`, artifact `primateface_68to48_procrustes_krr_v1.0.0.npz`, 2.6 MB, MIT License) runs in pure NumPy at **~1.3 ms/face on CPU** (2.86–2.88% IOD under 5-fold date-disjoint cross-validation across `ViTPose-L`, `RTMPose-M`, and `HRNetV2-W18`).

Hosted on [Hugging Face (`fparodi/primateface-models`)](https://huggingface.co/fparodi/primateface-models) (`v1.0.0/conversion/primateface_68to48_procrustes_krr_v1.0.0.npz`) and downloaded automatically with the default core stack:

```bash
python demos/download_models.py ./models
```

### Batch COCO Conversion & Python API

```bash
# Convert a 68-point COCO JSON to 48-point COCO JSON (+ optional visual overlays)
python landmark-converter/convert_coco_68to48.py \
    --model-path ./models/primateface_68to48_procrustes_krr_v1.0.0.npz \
    --coco-json preds_68kpts.json \
    --image-dir ./images \
    --output-dir ./out_48kpts \
    --save-png
```

Optional flags: `--output-coco-json` (default `annotations_48kpts.json`), `--max-viz` (default `12`).

```python
from procrustes_krr_converter import ProcrustesRBFConverter

conv = ProcrustesRBFConverter.load("models/primateface_68to48_procrustes_krr_v1.0.0.npz")
pts_48 = conv.predict(pts_68)  # (68, 2) or (N, 68, 2) -> (48, 2) or (N, 48, 2)
```

To refit the universal converter from a paired 68/48-point `.npz` dataset:

```bash
python landmark-converter/procrustes_krr_converter.py \
    --npz paired_68_48.npz \
    --out-model ./models/primateface_68to48_procrustes_krr_v1.0.0.npz
```

## Appendix: Legacy Neural Baseline Trainers (`68↔49`, PyTorch)

Earlier PyTorch baselines (`train.py`, `apply_model.py`, and per-model trainers) are preserved for reproducibility. Optional GNN dependencies: `uv pip install -e ".[landmark_gnn]"`.

```bash
# Train a baseline converter (run from landmark-converter/)
python train.py \
    --model mlp \
    --coco_json annotations.json \
    --conversion_mode 68_to_49 \
    --epochs 100

# Apply a trained checkpoint to a COCO JSON (saves PDF/PNG overlays and optional COCO JSON)
python apply_model.py \
    --model_path best_model.pth \
    --coco_json test.json \
    --image-dir ./images \
    --output_dir predictions/ \
    --output_coco_json preds_49.json
```

| Flag (`train.py` / `parser_utils.py`) | Values / Description | Default |
|---|---|---|
| `--model` | `simple_linear`, `mlp`, `minimal_mlp`, `mlp_attention`, `gnn` | *(required)* |
| `--conversion_mode` | `68_to_49` or `49_to_68` | `None` |
| `--epochs` / `--batch_size` | Training epochs / batch size | `100` / `32` |
| `--lr` (`--learning_rate`) | Optimizer learning rate | `1e-4` |
| `--train_ratio` / `--val_ratio` | Train and validation split ratios | `0.7` / `0.15` |
| `--gpu_id` | CUDA device index (`None` for auto) | `None` |

## Documentation

- **[Landmarks & 68↔48 Conversion Guide](../docs/guides/landmark-conversion.md)** — Schema overview, Procrustes RBF details, and visibility flags
- **[Main Documentation](https://kordinglab.com/PrimateFace/docs/)** — Complete PrimateFace documentation
