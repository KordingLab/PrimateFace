# Landmark Converter (`v1.0.0`)

Convert 68-point COCO primate facial landmarks to the 48-point human–macaque overlap scheme (`68↔48`) without retraining.

## Recommended (`v1.0.0`): Universal Procrustes RBF Converter (NumPy-only)

The released `v1.0.0` converter (`procrustes_krr_converter.py`, artifact `primateface_68to48_procrustes_krr_v1.0.0.npz`, 2.6 MB, MIT License) runs in pure NumPy at **~1.3 ms/face on CPU** (2.86–2.88% IOD under 5-fold date-disjoint cross-validation across `ViTPose-L`, `RTMPose-M`, and `HRNetV2-W18`):

```bash
# Batch-convert a 68-point COCO JSON to 48-point COCO JSON (+ optional visual overlays)
python landmark-converter/convert_coco_68to48.py \
    --model-path primateface_68to48_procrustes_krr_v1.0.0.npz \
    --coco-json preds_68kpts.json \
    --image-dir ./images \
    --output-dir ./out_48kpts \
    --save-png
```

```python
from procrustes_krr_converter import ProcrustesRBFConverter

conv = ProcrustesRBFConverter.load("primateface_68to48_procrustes_krr_v1.0.0.npz")
pts_48 = conv.predict(pts_68)  # (68, 2) or (N, 68, 2) -> (48, 2) or (N, 48, 2)
```

---

## Legacy Neural Baseline Trainers (`68↔49`, PyTorch)

This directory also preserves the earlier PyTorch baseline converter trainers (Linear, MLP, Attention-MLP, GNN) for reproducibility:

![Landmark Converter](../docs/visuals/lndmrkcv.png)

## Installation

```bash
# After activating primateface environment
uv pip install -e ".[landmark_gnn]"  # Optional: for GNN models
```

## Core Usage

### 1. Train Converter
```python
from src.models import KeypointConverterMLP
from utils.data_utils import CocoPairedKeypointDataset

# Initialize model
model = KeypointConverterMLP(num_source_kpts=68, num_target_kpts=49)

# Train
dataset = CocoPairedKeypointDataset("annotations.json")
trainer = ModelTrainer(model, dataset)
trainer.train(epochs=100)
```

Or via CLI:
```bash
python train.py \
    --model mlp \
    --coco_json annotations.json \
    --epochs 100
```

### 2. Apply Converter
```python
from src.models import KeypointConverterMLP
from utils.data_utils import normalize_keypoints_bbox

# Load model
model = KeypointConverterMLP(num_source_kpts=68, num_target_kpts=49)
model.load_state_dict(torch.load('best_model.pth')['model_state_dict'])

# Convert keypoints
keypoints = torch.randn(1, 68, 2)  # [batch, num_kpts, 2]
bbox = torch.tensor([[100, 100, 200, 200]])
converted = model(normalize_keypoints_bbox(keypoints, bbox))
```

Or via CLI:
```bash
python apply_model.py \
    --model_path best_model.pth \
    --coco_json test.json \
    --output_dir predictions/
```

## Model Architectures

| Model | Parameters | Speed | Use Case |
|-------|------------|-------|----------|
| `simple_linear` | ~7K | Fast | Baseline/testing |
| `mlp` | ~85K | Balanced | **Recommended** |
| `mlp_attention` | ~51K | Medium | Complex mappings |
| `gnn` | Varies | Slow | Structure preservation |

## Conversion Modes

| Mode | Description | When to Use |
|------|-------------|-------------|
| `68_to_49` | Standard conversion | **Most common** |
| `49_to_68` | Reverse mapping | Upsampling |
| `custom` | User-defined | Special cases |

## Common Options

| Option | Description | Default |
|--------|-------------|---------|
| `--model` | Model architecture | mlp |
| `--epochs` | Training epochs | 100 |
| `--batch_size` | Batch size | 32 |
| `--lr` | Learning rate | 1e-3 |
| `--val_split` | Validation ratio | 0.15 |
| `--augment` | Enable augmentation | False |

## Advanced Features

See the [Landmarks & 68↔48 Conversion Guide](../docs/guides/landmark-conversion.md) for:
- Custom conversion modes
- Model architecture details
- Training strategies
- Performance optimization
- Evaluation metrics

## Troubleshooting

### Poor Accuracy
- Try attention model: `--model mlp_attention`
- Increase epochs: `--epochs 1000`
- Enable augmentation: `--augment`

### CUDA Out of Memory
- Reduce batch size: `--batch_size 16`
- Use CPU: `--gpu_id -1`
- Try simpler model: `--model simple_linear`

### Data Format Issues
- Verify COCO JSON structure
- Check keypoint array lengths
- Ensure `num_keypoints` fields match

## Documentation

- **[Landmarks & 68↔48 Conversion Guide](../docs/guides/landmark-conversion.md)** - Schema overview, Procrustes RBF usage, and visibility flags
- **[Main Documentation](https://kordinglab.com/PrimateFace/docs/)** - Complete documentation