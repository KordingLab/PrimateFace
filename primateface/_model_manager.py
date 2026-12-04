"""Model download and path resolution for PrimateFace.

Wraps the ``demos.model_registry`` metadata and ``huggingface_hub``
download logic into a single ``ensure_models()`` call.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Optional, Tuple, Union

from ._model_registry import (
    HF_REPO_ID,
    LIBRARY_NAME,
    LIBRARY_VERSION,
    get_model_entry,
    verify_sha256,
)
from huggingface_hub import hf_hub_download

# Mapping from user-facing model names to registry variants
DET_MODEL_VARIANTS = {
    "rfdetr": "default",
    "rfdetr-m": "default",
    "cascade_rcnn": "cascade_rcnn_v1",
}

POSE_MODEL_VARIANTS = {
    "hrnet": "default",
    "rtmpose": "rtmpose",
    "vitpose": "vitpose",
}

_BUNDLED_CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs" / "release_v1.0.0"


class ModelManager:
    """Handles model file resolution, SHA-256 verification, and automatic downloading.

    On construction, does NOT download anything. Call
    :meth:`ensure_models` to check availability and download if needed.

    Args:
        model_dir: Optional custom directory for model files. If *None*,
            uses the HuggingFace Hub cache (``~/.cache/huggingface/``).
        pose_variant: Registry variant for the pose model
            (``"default"`` for HRNet, ``"rtmpose"`` for RTMPose-M,
            ``"vitpose"`` for ViTPose-L).
        det_variant: Registry variant for the detector
            (``"default"`` for RF-DETR-M v1.0.0, ``"cascade_rcnn_v1"`` for legacy MMDet).
        verify_checksums: Verify SHA-256 checksums for checkpoint files when registered.
    """

    def __init__(
        self,
        model_dir: Optional[Union[str, Path]] = None,
        pose_variant: str = "default",
        det_variant: str = "default",
        verify_checksums: bool = True,
    ) -> None:
        self._model_dir = Path(model_dir) if model_dir else None
        self._pose_variant = pose_variant
        self._det_variant = det_variant
        self._verify_checksums = verify_checksums

    def _resolve_entry(self, entry) -> Path:
        # 1. Check custom model_dir (by local_name or hf_filename)
        if self._model_dir is not None:
            for cand in (self._model_dir / entry.local_name, self._model_dir / entry.hf_filename):
                if cand.exists():
                    if self._verify_checksums:
                        verify_sha256(cand, entry.sha256)
                    return cand

        # 2. Bundled portable v1.0.0 pose configs inside the repo (works offline)
        if entry.file_type == "config" and _BUNDLED_CONFIG_DIR.exists():
            bundled = _BUNDLED_CONFIG_DIR / entry.hf_filename
            if bundled.exists():
                return bundled

        # 3. Download via HF Hub
        cached_path = Path(
            hf_hub_download(
                repo_id=HF_REPO_ID,
                filename=entry.hf_filename,
                subfolder=entry.hf_subfolder,
                library_name=LIBRARY_NAME,
                library_version=LIBRARY_VERSION,
            )
        )
        if self._verify_checksums:
            verify_sha256(cached_path, entry.sha256)

        if self._model_dir is not None:
            self._model_dir.mkdir(parents=True, exist_ok=True)
            local_path = self._model_dir / entry.local_name
            shutil.copy2(str(cached_path), str(local_path))
            return local_path
        return cached_path

    def ensure_models(self) -> Tuple[Optional[Path], Path, Path, Path]:
        """Ensure all required model files are available locally.

        Returns:
            Tuple of ``(det_config, det_checkpoint, pose_config,
            pose_checkpoint)`` where ``det_config`` is ``None`` for RF-DETR.
        """
        det_cfg: Optional[Path] = None
        if self._det_variant != "default":
            det_cfg = self._resolve_entry(
                get_model_entry("detection", "config", self._det_variant)
            )
        det_ckpt = self._resolve_entry(
            get_model_entry("detection", "checkpoint", self._det_variant)
        )
        pose_cfg = self._resolve_entry(
            get_model_entry("pose", "config", self._pose_variant)
        )
        pose_ckpt = self._resolve_entry(
            get_model_entry("pose", "checkpoint", self._pose_variant)
        )
        return (det_cfg, det_ckpt, pose_cfg, pose_ckpt)
