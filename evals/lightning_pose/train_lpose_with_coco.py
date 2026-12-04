#!/usr/bin/env python3
"""Exact-split Lightning Pose 2.0 trainer for 68-keypoint primate face estimation.

Uses Lightning Pose's HeatmapTracker & HeatmapDataset on face crops resized to
256x256 (downsample_factor=2 -> 64x64 heatmaps) with exact train/val splits and
an anatomically symmetric COCO-68 horizontal-flip wrapper.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import imgaug.augmenters as iaa
import lightning.pytorch as pl
import numpy as np
import torch
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from torch.utils.data import DataLoader, Dataset

from lightning_pose.callbacks import UnfreezeBackbone
from lightning_pose.data.datamodules import BaseDataModule
from lightning_pose.data.datasets import HeatmapDataset
from lightning_pose.losses.factory import LossFactory
from lightning_pose.models import HeatmapTracker

COCO68_FLIP = np.arange(68, dtype=np.int64)
for _a, _b in [
    (0, 16), (1, 15), (2, 14), (3, 13), (4, 12), (5, 11), (6, 10), (7, 9),
    (17, 26), (18, 25), (19, 24), (20, 23), (21, 22),
    (31, 35), (32, 34),
    (36, 45), (37, 44), (38, 43), (39, 42), (40, 47), (41, 46),
    (48, 54), (49, 53), (50, 52), (55, 59), (56, 58),
    (60, 64), (61, 63), (65, 67),
]:
    COCO68_FLIP[_a], COCO68_FLIP[_b] = _b, _a


class SymmetricFlipWrapper(Dataset):
    """Wrap Lightning Pose HeatmapDataset with 50% horizontal flip and exact 68-pt L/R swap."""

    def __init__(self, base_ds: HeatmapDataset, p_flip: float = 0.5) -> None:
        self.base = base_ds
        self.p_flip = p_flip
        self.w = base_ds.image_resize_width
        self.perm = torch.from_numpy(COCO68_FLIP)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict:
        sample = self.base[idx]
        if self.p_flip > 0.0 and torch.rand(1).item() < self.p_flip:
            sample["images"] = torch.flip(sample["images"], dims=[-1])
            if "keypoints" in sample:
                kp = sample["keypoints"].view(68, 2).clone()
                valid = ~torch.isnan(kp[:, 0])
                kp[valid, 0] = (self.w - 1.0) - kp[valid, 0]
                kp = kp[self.perm]
                sample["keypoints"] = kp.reshape(-1)
            if "heatmaps" in sample:
                hm = torch.flip(sample["heatmaps"], dims=[-1])[self.perm]
                # Align flipped grid cell centers (stride = 4 -> +0.75 heatmap cell shift)
                hm_shifted = torch.zeros_like(hm)
                hm_shifted[..., 1:] = 0.75 * hm[..., :-1] + 0.25 * hm[..., 1:]
                hm_shifted[..., 0] = 0.25 * hm[..., 0]
                sample["heatmaps"] = hm_shifted
        return sample


class ExactSplitDataModule(BaseDataModule):
    """DataModule preserving exact pre-defined group-disjoint train/val CSV splits."""

    def __init__(self, train_ds: Dataset, val_ds: Dataset, batch_size: int, num_workers: int) -> None:
        super().__init__(
            dataset=train_ds,
            train_batch_size=batch_size,
            val_batch_size=batch_size,
            test_batch_size=batch_size,
            num_workers=num_workers,
        )
        self.train_dataset = train_ds
        self.val_dataset = val_ds
        self.test_dataset = val_ds
        self._batch_size = batch_size
        self._num_workers = num_workers

    def _setup(self) -> None:
        pass

    def setup(self, stage: str | None = None) -> None:
        pass

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self._batch_size,
            shuffle=True,
            num_workers=self._num_workers,
            pin_memory=True,
            persistent_workers=self._num_workers > 0,
            drop_last=True,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self._batch_size,
            shuffle=False,
            num_workers=max(2, self._num_workers // 2),
            pin_memory=True,
            persistent_workers=self._num_workers > 0,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Lightning Pose 2.0 on 68-keypoint PrimateFace crops")
    ap.add_argument("--crops-root", type=Path, required=True, help="Root directory referenced by train/val CSVs")
    ap.add_argument("--train-csv", type=Path, required=True, help="DLC/Lightning-Pose format training CSV")
    ap.add_argument("--val-csv", type=Path, required=True, help="DLC/Lightning-Pose format validation CSV")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for checkpoints and metadata")
    ap.add_argument("--backbone", default="resnet18", help="Lightning Pose backbone (default: resnet18)")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--loss", default="heatmap_kl", choices=["heatmap_kl", "heatmap_mse"])
    ap.add_argument("--resume", type=Path, default=None)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pl.seed_everything(args.seed, workers=True)
    torch.set_float32_matmul_precision("high")

    train_aug = iaa.Sequential([
        iaa.Sometimes(
            0.8,
            iaa.Affine(
                rotate=(-35, 35),
                scale=(0.75, 1.25),
                translate_percent={"x": (-0.12, 0.12), "y": (-0.12, 0.12)},
            ),
        ),
        iaa.Sometimes(0.3, iaa.Multiply((0.8, 1.2))),
        iaa.Resize({"height": 256, "width": 256}),
    ])
    val_aug = iaa.Sequential([iaa.Resize({"height": 256, "width": 256})])

    base_train = HeatmapDataset(
        root_directory=str(args.crops_root),
        csv_path=str(args.train_csv),
        image_resize_height=256,
        image_resize_width=256,
        imgaug_transform=train_aug,
        downsample_factor=2,
    )
    train_ds = SymmetricFlipWrapper(base_train, p_flip=0.5)
    val_ds = HeatmapDataset(
        root_directory=str(args.crops_root),
        csv_path=str(args.val_csv),
        image_resize_height=256,
        image_resize_width=256,
        imgaug_transform=val_aug,
        downsample_factor=2,
    )
    dm = ExactSplitDataModule(train_ds, val_ds, batch_size=args.batch_size, num_workers=args.num_workers)

    m1 = max(1, int(args.epochs * 0.65))
    m2 = max(m1 + 1, int(args.epochs * 0.85))
    loss_factory = LossFactory(losses_params_dict={args.loss: {"log_weight": 0.0}}, data_module=dm)
    model = HeatmapTracker(
        num_keypoints=68,
        loss_factory=loss_factory,
        backbone=args.backbone,
        downsample_factor=2,
        pretrained=True,
        torch_seed=args.seed,
        optimizer="AdamW",
        optimizer_params={"learning_rate": args.lr},
        lr_scheduler="multisteplr",
        lr_scheduler_params={"milestones": [m1, m2], "gamma": 0.2},
    )

    ckpt_cb = ModelCheckpoint(
        dirpath=str(args.out_dir),
        filename="best-{epoch:02d}-{val_supervised_loss:.4f}",
        monitor="val_supervised_loss",
        mode="min",
        save_top_k=1,
        save_last=True,
    )
    unfreeze_cb = UnfreezeBackbone(unfreeze_epoch=1, initial_ratio=0.5, warm_up_ratio=2.0)
    if args.resume:
        unfreeze_cb._initial_lr = args.lr * 0.5

    t0 = time.time()
    trainer = pl.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision="bf16-mixed" if torch.cuda.is_available() else "32-true",
        max_epochs=args.epochs,
        default_root_dir=str(args.out_dir),
        callbacks=[unfreeze_cb, ckpt_cb, LearningRateMonitor(logging_interval="epoch")],
        log_every_n_steps=50,
    )
    trainer.fit(model, datamodule=dm, ckpt_path=str(args.resume) if args.resume else None)
    dt = time.time() - t0

    meta = {
        "framework": "lightning_pose_2.0",
        "backbone": args.backbone,
        "train_csv": str(args.train_csv),
        "val_csv": str(args.val_csv),
        "n_train": len(base_train),
        "n_val": len(val_ds),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "best_ckpt": ckpt_cb.best_model_path,
        "best_val_loss": float(ckpt_cb.best_model_score) if ckpt_cb.best_model_score is not None else None,
        "wall_seconds": round(dt, 1),
    }
    (args.out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Done: {args.backbone} in {dt / 60:.2f} min | best={ckpt_cb.best_model_path}")


if __name__ == "__main__":
    main()
