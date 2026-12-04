#!/usr/bin/env python3
"""Train and run the PrimateFace v1.0.0 six observable facial-attribute heads.

Models predict six observable visual attributes from concatenated frozen visual
embeddings (DINOv3-L face-context crop + BioCLIP 2.5 face crop + optional log-size
scalars):
  - teeth_visible: False | True
  - mouth: closed | slightly_open | wide_open
  - pitch_bin: level | down | up
  - age_class: adult | juvenile | infant
  - yaw_bin: frontal | three_quarter | profile | extreme
  - occlusion: none | partial | heavy

Supports both an independent linear head per attribute and a shared multi-task
MLP trunk (d -> 512, GELU, Dropout 0.2) trained with square-root inverse-frequency
class-weighted masked cross-entropy and label smoothing (0.05).

Usage:
    # Train and evaluate on group-disjoint 80/20 split, saving checkpoint + report
    python demos/train_attribute_heads.py train \
        --features features.npy \
        --labels labels.parquet \
        --out-dir ./attr_heads_out

    # Run inference on precomputed feature matrix (.npy)
    python demos/train_attribute_heads.py predict \
        --checkpoint ./attr_heads_out/attr_heads.pt \
        --features query_features.npy \
        --out predictions.parquet
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ATTRIBUTE_CLASSES: Dict[str, List[str]] = {
    "teeth_visible": ["False", "True"],
    "mouth": ["closed", "slightly_open", "wide_open"],
    "pitch_bin": ["level", "down", "up"],
    "age_class": ["adult", "juvenile", "infant"],
    "yaw_bin": ["frontal", "three_quarter", "profile", "extreme"],
    "occlusion": ["none", "partial", "heavy"],
}


class FacialAttributeNet(nn.Module):
    """Multi-task facial attribute classifier on frozen visual embeddings."""

    def __init__(
        self,
        in_dim: int,
        shared: bool = True,
        hidden_dim: int = 512,
        dropout: float = 0.2,
        attr_classes: Optional[Dict[str, List[str]]] = None,
    ) -> None:
        super().__init__()
        self.shared = shared
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.attr_classes = attr_classes or ATTRIBUTE_CLASSES
        self.trunk: nn.Module = (
            nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout))
            if shared
            else nn.Identity()
        )
        head_in = hidden_dim if shared else in_dim
        self.heads = nn.ModuleDict(
            {attr: nn.Linear(head_in, len(vals)) for attr, vals in self.attr_classes.items()}
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        z = self.trunk(x)
        return {attr: head(z) for attr, head in self.heads.items()}


def train_model(
    X: np.ndarray,
    Y: Dict[str, np.ndarray],
    shared: bool = True,
    epochs: int = 40,
    batch_size: int = 512,
    lr: float = 1e-3,
    seed: int = 0,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> FacialAttributeNet:
    """Train a shared-trunk MLP or independent linear multi-task attribute model."""
    torch.manual_seed(seed)
    has_any_label = np.any(
        np.column_stack([Y[attr] >= 0 for attr in ATTRIBUTE_CLASSES]), axis=1
    )
    if not has_any_label.any():
        raise ValueError("No rows contain any known attribute labels (all targets are -1).")
    X = X[has_any_label]
    Y = {attr: Y[attr][has_any_label] for attr in ATTRIBUTE_CLASSES}
    n, d = X.shape
    net = FacialAttributeNet(d, shared=shared).to(device)

    weights = {}
    for attr, vals in ATTRIBUTE_CLASSES.items():
        valid = Y[attr][Y[attr] >= 0]
        counts = np.bincount(valid, minlength=len(vals))
        w = (counts.sum() / (len(counts) * np.maximum(counts, 1))) ** 0.5
        weights[attr] = torch.tensor(w, dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2 if shared else 1e-3)
    steps_per_epoch = max(1, (n + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr * 2.0, total_steps=epochs * steps_per_epoch)

    Xt = torch.from_numpy(X.astype(np.float32)).to(device)
    Yt = {attr: torch.from_numpy(Y[attr].astype(np.int64)).to(device) for attr in ATTRIBUTE_CLASSES}
    logit_scale = 1.0 if shared else 10.0

    for _ in range(epochs):
        net.train()
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            out = net(Xt[idx])
            loss: Optional[torch.Tensor] = None
            for attr in ATTRIBUTE_CLASSES:
                y = Yt[attr][idx]
                mask = y >= 0
                if mask.any():
                    term = F.cross_entropy(
                        out[attr][mask] * logit_scale,
                        y[mask],
                        weight=weights[attr],
                        label_smoothing=0.05,
                    )
                    loss = term if loss is None else loss + term
            if loss is None:
                continue
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()

    return net.eval()


@torch.inference_mode()
def predict_probs(
    net: FacialAttributeNet,
    X: np.ndarray,
    batch_size: int = 8192,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> Dict[str, np.ndarray]:
    """Predict calibrated class probabilities for each observable facial attribute."""
    net = net.to(device).eval()
    logit_scale = 1.0 if net.shared else 10.0
    outputs: Dict[str, List[np.ndarray]] = {attr: [] for attr in net.attr_classes}
    X32 = X.astype(np.float32)
    for start in range(0, len(X32), batch_size):
        batch = torch.from_numpy(X32[start : start + batch_size]).to(device)
        logits = net(batch)
        for attr in net.attr_classes:
            probs = F.softmax(logits[attr] * logit_scale, dim=-1).cpu().numpy()
            outputs[attr].append(probs)
    return {attr: np.concatenate(chunks, axis=0) for attr, chunks in outputs.items()}


def evaluate_predictions(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    """Compute held-out accuracy and macro-F1 on labeled entries (y_true >= 0)."""
    from sklearn.metrics import f1_score

    mask = y_true >= 0
    if not mask.any():
        return {"n": 0, "accuracy": float("nan"), "macro_f1": float("nan")}
    pred = probs[mask].argmax(axis=1)
    return {
        "n": int(mask.sum()),
        "accuracy": round(float((pred == y_true[mask]).mean()), 4),
        "macro_f1": round(float(f1_score(y_true[mask], pred, average="macro")), 4),
    }


def encode_labels(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Encode string attribute columns to integer class IDs (-1 for missing/unknown)."""
    encoded: Dict[str, np.ndarray] = {}
    for attr, vals in ATTRIBUTE_CLASSES.items():
        if attr not in df.columns:
            encoded[attr] = np.full(len(df), -1, dtype=np.int64)
        else:
            mapping = {v: i for i, v in enumerate(vals)}
            encoded[attr] = df[attr].astype(str).map(mapping).fillna(-1).astype(np.int64).to_numpy()
    return encoded


def split_by_group(groups: np.ndarray, val_fraction: float = 0.2, seed: int = 0) -> np.ndarray:
    """Return boolean test mask holding out entire image/group clusters."""
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    n_test = max(1, int(round(len(unique) * val_fraction)))
    test_groups = set(rng.choice(unique, size=n_test, replace=False).tolist())
    return np.isin(groups, list(test_groups))


def cmd_train(args: argparse.Namespace) -> int:
    X = np.load(args.features).astype(np.float32)
    df = pd.read_parquet(args.labels) if str(args.labels).endswith(".parquet") else pd.read_csv(args.labels)
    if len(df) != len(X):
        raise ValueError(f"Feature rows ({len(X)}) != label rows ({len(df)})")

    Y = encode_labels(df)
    groups = df[args.group_col].to_numpy() if args.group_col in df.columns else np.arange(len(df))
    is_test = split_by_group(groups, val_fraction=args.val_fraction, seed=args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: Dict[str, object] = {"n_total": int(len(df)), "n_test": int(is_test.sum()), "modes": {}}
    best_net: Optional[FacialAttributeNet] = None
    best_mean_f1 = -1.0
    best_mode = "shared"

    for mode, shared in (("linear", False), ("shared", True)):
        net = train_model(
            X[~is_test],
            {k: v[~is_test] for k, v in Y.items()},
            shared=shared,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            device=args.device,
        )
        probs = predict_probs(net, X[is_test], device=args.device)
        metrics = {attr: evaluate_predictions(Y[attr][is_test], probs[attr]) for attr in ATTRIBUTE_CLASSES}
        report["modes"][mode] = metrics  # type: ignore[index]
        mean_f1 = float(np.nanmean([m["macro_f1"] for m in metrics.values()]))
        if mean_f1 > best_mean_f1:
            best_mean_f1 = mean_f1
            best_mode = mode
            best_net = net

    assert best_net is not None
    # Refit best architecture on all labeled samples for deployment
    final_net = train_model(
        X,
        Y,
        shared=(best_mode == "shared"),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
    )
    ckpt_path = args.out_dir / "attr_heads.pt"
    torch.save(
        {
            "in_dim": int(X.shape[1]),
            "shared": best_mode == "shared",
            "hidden_dim": final_net.hidden_dim,
            "attr_classes": ATTRIBUTE_CLASSES,
            "state_dict": final_net.state_dict(),
        },
        ckpt_path,
    )
    report["selected_mode"] = best_mode
    report["checkpoint"] = str(ckpt_path)
    (args.out_dir / "attr_heads_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved attribute heads ({best_mode}) -> {ckpt_path}")
    print(json.dumps(report["modes"][best_mode], indent=2))
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    net = FacialAttributeNet(
        in_dim=int(ckpt["in_dim"]),
        shared=bool(ckpt["shared"]),
        hidden_dim=int(ckpt.get("hidden_dim", 512)),
        attr_classes=ckpt["attr_classes"],
    )
    net.load_state_dict(ckpt["state_dict"], strict=True)
    X = np.load(args.features).astype(np.float32)
    probs = predict_probs(net, X, device=args.device)

    rows: Dict[str, object] = {}
    for attr, classes in net.attr_classes.items():
        p = probs[attr]
        top_idx = p.argmax(axis=1)
        rows[attr] = [classes[i] for i in top_idx]
        rows[f"p_{attr}"] = p.max(axis=1).astype(np.float32)
    out_df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if str(args.out).endswith(".parquet"):
        out_df.to_parquet(args.out, index=False)
    else:
        out_df.to_csv(args.out, index=False)
    print(f"Wrote {len(out_df)} attribute predictions -> {args.out}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="PrimateFace v1.0.0 Observable Facial-Attribute Heads")
    sub = parser.add_subparsers(dest="command", required=True)

    p_tr = sub.add_parser("train", help="Train and evaluate facial-attribute heads on precomputed features")
    p_tr.add_argument("--features", type=Path, required=True, help="Feature matrix .npy (N, D)")
    p_tr.add_argument("--labels", type=Path, required=True, help="Label table (.parquet or .csv)")
    p_tr.add_argument("--out-dir", type=Path, required=True, help="Output directory for checkpoint and report")
    p_tr.add_argument("--group-col", default="image_key", help="Group column for leakage-free split")
    p_tr.add_argument("--val-fraction", type=float, default=0.2)
    p_tr.add_argument("--epochs", type=int, default=40)
    p_tr.add_argument("--batch-size", type=int, default=512)
    p_tr.add_argument("--lr", type=float, default=1e-3)
    p_tr.add_argument("--seed", type=int, default=0)
    p_tr.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    p_pr = sub.add_parser("predict", help="Predict observable facial attributes from precomputed features")
    p_pr.add_argument("--checkpoint", type=Path, required=True, help="Trained attr_heads.pt checkpoint")
    p_pr.add_argument("--features", type=Path, required=True, help="Feature matrix .npy (N, D)")
    p_pr.add_argument("--out", type=Path, required=True, help="Output .parquet or .csv path")
    p_pr.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    args = parser.parse_args(argv)
    if args.command == "train":
        return cmd_train(args)
    return cmd_predict(args)


if __name__ == "__main__":
    raise SystemExit(main())
