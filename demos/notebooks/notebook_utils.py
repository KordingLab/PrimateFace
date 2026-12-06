"""Shared utilities for PrimateFace v1.0.0 tutorial notebooks.

Provides environment inspection, selective SHA-256-verified Hugging Face model
downloads, public demo media fetching, 2-point Umeyama eye alignment, and
publication-quality matplotlib styling.
"""

from __future__ import annotations

import os
import shutil
import sys
import urllib.request
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

HF_DEMO_MEDIA_BASE = (
    "https://huggingface.co/fparodi/primateface-models/resolve/main/v1.0.0/demos"
)

DEFAULT_V1_MODEL_KEYS = (
    "rfdetr_checkpoint",
    "mmpose_config",
    "mmpose_checkpoint",
)

MODEL_KEY_ALIASES: Dict[str, str] = {
    "rfdetr_checkpoint": "primateface_rfdetr_m_v1.0.0.pth",
    "genus_classifier": "primateface_genus_convnext_s_v1.0.0.pth",
    "mmpose_config": "mmpose_config.py",
    "mmpose_checkpoint": "mmpose_checkpoint.pth",
    "hrnet_config": "mmpose_config.py",
    "hrnet_checkpoint": "mmpose_checkpoint.pth",
    "vitpose_config": "vitpose_config.py",
    "vitpose_checkpoint": "vitpose_checkpoint.pth",
    "rtmpose_config": "rtmpose_config.py",
    "rtmpose_checkpoint": "rtmpose_checkpoint.pth",
    "landmark_converter_68to48": "primateface_68to48_procrustes_krr_v1.0.0.npz",
    "procrustes_68to48": "primateface_68to48_procrustes_krr_v1.0.0.npz",
    "mmdet_config": "mmdet_config.py",
    "mmdet_checkpoint": "mmdet_checkpoint.pth",
    "dlc3_rtmpose": "dlc3_rtmpose_m_v1.0.0.pt",
    "lp2_resnet18": "lp2_resnet18_v1.0.0.ckpt",
    "sleap_convnext": "sleap_convnext_tiny_v1.0.0.ckpt",
}


def check_environment(require_packages: Optional[List[str]] = None) -> Dict[str, str]:
    """Inspect Python, PyTorch, NumPy, CUDA, and optional package availability."""
    info: Dict[str, str] = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }

    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = str(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["device"] = "cuda:0"
            info["gpu_name"] = torch.cuda.get_device_name(0)
            gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
            info["gpu_memory_gb"] = f"{gpu_mem:.1f}"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            info["device"] = "mps"
            info["gpu_name"] = "Apple Silicon MPS"
        else:
            info["device"] = "cpu"
            info["gpu_name"] = "N/A"
    except ImportError:
        info["torch"] = "NOT INSTALLED"
        info["cuda"] = "False"
        info["device"] = "cpu"
        info["gpu_name"] = "N/A"

    if require_packages:
        for pkg in require_packages:
            try:
                mod = __import__(pkg)
                info[pkg] = getattr(mod, "__version__", "installed")
            except ImportError:
                info[pkg] = "NOT INSTALLED"

    print("=" * 56)
    print("PrimateFace v1.0.0 Environment")
    print("=" * 56)
    print(f"  Python:   {info['python']}")
    print(f"  NumPy:    {info['numpy']}")
    print(f"  PyTorch:  {info.get('torch', '?')}")
    print(f"  Device:   {info.get('device', '?')}")
    if info.get("gpu_name") and info["gpu_name"] != "N/A":
        mem = f" ({info['gpu_memory_gb']} GB)" if "gpu_memory_gb" in info else ""
        print(f"  GPU:      {info['gpu_name']}{mem}")
    if require_packages:
        for pkg in require_packages:
            status = info.get(pkg, "?")
            marker = "OK" if status != "NOT INSTALLED" else "MISSING"
            print(f"  {pkg}: {status} [{marker}]")
    print("=" * 56)
    return info


def get_device(prefer_gpu: bool = True) -> str:
    """Return best available device ('cuda:0', 'mps', or 'cpu')."""
    try:
        import torch

        if prefer_gpu and torch.cuda.is_available():
            return "cuda:0"
        if prefer_gpu and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def download_models_hf(
    output_dir: Optional[Path] = None,
    keys: Optional[Sequence[str]] = None,
    verify: bool = True,
) -> Dict[str, Path]:
    """Download selected PrimateFace v1.0.0 models from Hugging Face with SHA-256 verification.

    Args:
        output_dir: Optional local directory to copy models into. If None, returns
            direct Hugging Face cache paths without duplicating files on disk.
        keys: Subset of keys from ``primateface._model_registry.MODELS`` to download.
            Defaults to ``("rfdetr_checkpoint", "mmpose_config", "mmpose_checkpoint")``.
        verify: Verify SHA-256 checksums against ``primateface._model_registry``.

    Returns:
        Dict mapping each requested key (and local filename) to its resolved ``Path``.
    """
    from huggingface_hub import hf_hub_download
    from primateface._model_registry import (
        HF_REPO_ID,
        LIBRARY_NAME,
        LIBRARY_VERSION,
        MODEL_ENTRIES,
        verify_sha256,
    )

    entries_by_name = {entry.local_name: entry for entry in MODEL_ENTRIES}
    selected = list(keys) if keys is not None else list(DEFAULT_V1_MODEL_KEYS)
    resolved_entries = []
    unknown = []
    for key in selected:
        local_name = MODEL_KEY_ALIASES.get(key, key)
        entry = entries_by_name.get(local_name)
        if entry is None:
            unknown.append(key)
        else:
            resolved_entries.append((key, entry))
    if unknown:
        valid = sorted(set(MODEL_KEY_ALIASES) | set(entries_by_name))
        raise KeyError(f"Unknown model key(s): {unknown}. Valid keys: {valid}")

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    paths: Dict[str, Path] = {}
    for key, entry in resolved_entries:
        local_name = entry.local_name
        cached = Path(
            hf_hub_download(
                repo_id=HF_REPO_ID,
                subfolder=entry.hf_subfolder,
                filename=entry.hf_filename,
                library_name=LIBRARY_NAME,
                library_version=LIBRARY_VERSION,
            )
        )
        if verify and entry.sha256:
            verify_sha256(cached, entry.sha256)

        if output_dir is not None:
            dest = output_dir / local_name
            if not dest.exists():
                shutil.copy2(cached, dest)
            resolved = Path(os.path.abspath(dest))
        else:
            # Preserve the snapshot symlink path (e.g. .py config extension);
            # .resolve() dereferences HF Hub symlinks to extensionless blobs/<sha>.
            resolved = Path(os.path.abspath(cached))

        paths[key] = resolved
        paths[local_name] = resolved
    return paths


def download_demo_media(
    filename: str,
    dest_dir: Optional[Path] = None,
    force: bool = False,
) -> Path:
    """Download a public PrimateFace v1.0.0 demo asset from Hugging Face CDN.

    Available files include ``demo1_face_detection.mp4`` through
    ``demo6_alignment_and_continuity.mp4``, ``landmark_map_68_48.png``, and
    ``thumbs/demo1_face_detection.jpg`` through ``thumbs/demo6_alignment_and_continuity.jpg``.
    """
    out_dir = Path(dest_dir) if dest_dir is not None else Path("demo_assets")
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / Path(filename).name
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest.resolve()

    url = f"{HF_DEMO_MEDIA_BASE}/{filename.lstrip('/')}"
    req = urllib.request.Request(url, headers={"User-Agent": "PrimateFace/1.0.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as fh:
        shutil.copyfileobj(resp, fh)
    return dest.resolve()


def umeyama_eye_align(
    image: np.ndarray,
    keypoints: np.ndarray,
    output_size: int = 112,
    eye_y: float = 0.40,
    left_eye_x: float = 0.33,
    right_eye_x: float = 0.67,
) -> np.ndarray:
    """Align a primate face using 2-point Umeyama similarity transform on eye centers.

    Uses the 68-point COCO-Face eye clusters (indices 36..41 and 42..47).
    Matches the alignment that yields +10.0 to +13.2 pp ArcFace ID gains in v1.0.0.

    Args:
        image: Input image array (H, W, 3) in RGB or BGR.
        keypoints: Facial landmarks of shape (68, 2) or (68, 3).
        output_size: Square output resolution in pixels (112 for ArcFace, 224/384 for ViT).

    Returns:
        Similarity-aligned square crop of shape ``(output_size, output_size, 3)``.
    """
    pts = np.asarray(keypoints, dtype=np.float32)[:, :2]
    eye_l = pts[36:42].mean(axis=0)
    eye_r = pts[42:48].mean(axis=0)
    if eye_l[0] > eye_r[0]:
        eye_l, eye_r = eye_r, eye_l

    src = np.vstack([eye_l, eye_r]).astype(np.float32)
    dst = np.array(
        [[left_eye_x * output_size, eye_y * output_size],
         [right_eye_x * output_size, eye_y * output_size]],
        dtype=np.float32,
    )
    M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if M is None:
        return cv2.resize(image, (output_size, output_size), interpolation=cv2.INTER_AREA)
    return cv2.warpAffine(
        image, M, (output_size, output_size),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
    )


def setup_publication_style() -> None:
    """Apply clean matplotlib defaults suitable for manuscripts and notebooks."""
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "legend.frameon": False,
        "figure.dpi": 140,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def save_fig(fig, path: Path, formats: Iterable[str] = ("png",)) -> List[Path]:
    """Save a matplotlib figure in one or more formats."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    for fmt in formats:
        out = path.with_suffix(f".{fmt}")
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        saved.append(out)
    return saved
