"""Centralized registry of PrimateFace models hosted on Hugging Face Hub.

Single source of truth for model metadata, HF repo location, and file
mappings. All download utilities should import from here rather than
defining their own constants.
"""

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ---------- HuggingFace Hub coordinates ----------

HF_REPO_ID: str = "fparodi/primateface-models"
HF_REPO_URL: str = f"https://huggingface.co/{HF_REPO_ID}"
LIBRARY_NAME: str = "primateface"
LIBRARY_VERSION: str = "1.0.0"


# ---------- Model entries ----------

@dataclass(frozen=True)
class ModelEntry:
    """Metadata for a single model file hosted on HF Hub.

    Attributes:
        local_name: Filename used locally (e.g. ``primateface_rfdetr_m_v1.0.0.pth``).
        hf_subfolder: Subdirectory in the HF repo (e.g. ``v1.0.0/detection``).
        hf_filename: Filename within the HF subfolder.
        task: One of ``detection``, ``pose``, ``classification``, or ``conversion``.
        file_type: One of ``config`` or ``checkpoint``.
        description: Human-readable one-liner.
        variant: Model variant name (``"default"`` for the standard model).
        sha256: Expected SHA-256 hex digest for integrity verification (optional).
    """

    local_name: str
    hf_subfolder: str
    hf_filename: str
    task: str
    file_type: str
    description: str
    variant: str = "default"
    sha256: Optional[str] = None


def verify_sha256(path: Path, expected: Optional[str]) -> bool:
    """Verify a local model file's SHA-256 digest when an expected hash is known."""
    if not expected:
        return True
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    actual = h.hexdigest()
    if actual.lower() != expected.lower():
        raise ValueError(
            f"SHA-256 mismatch for {path.name}: expected {expected}, got {actual}"
        )
    return True


MODEL_ENTRIES: List[ModelEntry] = [
    # -- Default v1.0.0 face detector: RF-DETR-Medium (Apache-2.0) --
    ModelEntry(
        local_name="primateface_rfdetr_m_v1.0.0.pth",
        hf_subfolder="v1.0.0/detection",
        hf_filename="primateface_rfdetr_m_v1.0.0.pth",
        task="detection",
        file_type="checkpoint",
        description="RF-DETR-Medium v1.0.0 face detector (Apache-2.0, 137 MB, recommended)",
        variant="default",
        sha256="8338a1ec7447cc06b52ba0e84f8d164fc6164b83a45c58012f95f5573f557472",
    ),
    # -- Legacy v1 face detector: Cascade R-CNN (optional backward compatibility) --
    ModelEntry(
        local_name="mmdet_config.py",
        hf_subfolder="detection",
        hf_filename="cascade_rcnn_r101_fpn_config.py",
        task="detection",
        file_type="config",
        description="Legacy MMDetection Cascade R-CNN face detector config (v1)",
        variant="cascade_rcnn_v1",
    ),
    ModelEntry(
        local_name="mmdet_checkpoint.pth",
        hf_subfolder="detection",
        hf_filename="cascade_rcnn_r101_fpn.pth",
        task="detection",
        file_type="checkpoint",
        description="Legacy MMDetection Cascade R-CNN face detector weights (v1, 340 MB)",
        variant="cascade_rcnn_v1",
    ),
    # -- Default lightweight v1.0.0 pose model: HRNetV2-W18-DARK --
    ModelEntry(
        local_name="mmpose_config.py",
        hf_subfolder="v1.0.0/pose",
        hf_filename="hrnetv2_w18_dark_68kpt_v1.0.0_config.py",
        task="pose",
        file_type="config",
        description="HRNetV2-W18-DARK v1.0.0 68-keypoint pose config (MMPose, Apache-2.0)",
        variant="default",
    ),
    ModelEntry(
        local_name="mmpose_checkpoint.pth",
        hf_subfolder="v1.0.0/pose",
        hf_filename="primateface_hrnet_w18_v1.0.0.pth",
        task="pose",
        file_type="checkpoint",
        description="HRNetV2-W18-DARK v1.0.0 68-keypoint pose weights (Apache-2.0, 41 MB, 878 FPS)",
        variant="default",
        sha256="3f0a134c2ae3bf581fdd4d7eba19b93ea4380aa5fb995e10ec7491892fe81d32",
    ),
    # -- High-accuracy v1.0.0 pose model: ViTPose-L --
    ModelEntry(
        local_name="vitpose_config.py",
        hf_subfolder="v1.0.0/pose",
        hf_filename="vitpose_l_68kpt_v1.0.0_config.py",
        task="pose",
        file_type="config",
        description="ViTPose-L v1.0.0 68-keypoint pose config (MMPose, Apache-2.0)",
        variant="vitpose",
    ),
    ModelEntry(
        local_name="vitpose_checkpoint.pth",
        hf_subfolder="v1.0.0/pose",
        hf_filename="primateface_vitpose_l_v1.0.0.pth",
        task="pose",
        file_type="checkpoint",
        description="ViTPose-L v1.0.0 68-keypoint pose weights (Apache-2.0, 1.23 GB, 584 FPS, recommended)",
        variant="vitpose",
        sha256="2f8e8cc0a70a45f5eb0fed1dbe897ab4c365007294a971db8832f5fd68bff3d0",
    ),
    # -- Real-time v1.0.0 pose model: RTMPose-M --
    ModelEntry(
        local_name="rtmpose_config.py",
        hf_subfolder="v1.0.0/pose",
        hf_filename="rtmpose_m_68kpt_v1.0.0_config.py",
        task="pose",
        file_type="config",
        description="RTMPose-M v1.0.0 68-keypoint pose config (MMPose, Apache-2.0)",
        variant="rtmpose",
    ),
    ModelEntry(
        local_name="rtmpose_checkpoint.pth",
        hf_subfolder="v1.0.0/pose",
        hf_filename="primateface_rtmpose_m_v1.0.0.pth",
        task="pose",
        file_type="checkpoint",
        description="RTMPose-M v1.0.0 68-keypoint pose weights (Apache-2.0, 62 MB, 4,066 FPS)",
        variant="rtmpose",
        sha256="8c8a9d5fa361b8efb2aa5d0fc0005cb2194133154c9e57349fa3333ae02ee7a2",
    ),
    # -- Native 69-genus classifier: ConvNeXt-Small --
    ModelEntry(
        local_name="primateface_genus_convnext_s_v1.0.0.pth",
        hf_subfolder="v1.0.0/classification",
        hf_filename="primateface_genus_convnext_s_v1.0.0.pth",
        task="classification",
        file_type="checkpoint",
        description="ConvNeXt-Small v1.0.0 69-genus classifier (BSD-3-Clause, 198 MB, 96.0% Top-1 / 97.6% indep-ID)",
        variant="genus_v1",
        sha256="8a8beae58c7c681e2323ef398c725f93fe002df81070f65e349cd8946243397c",
    ),
    # -- Universal 68->48 landmark converter: Procrustes RBF (NumPy-only) --
    ModelEntry(
        local_name="primateface_68to48_procrustes_krr_v1.0.0.npz",
        hf_subfolder="v1.0.0/conversion",
        hf_filename="primateface_68to48_procrustes_krr_v1.0.0.npz",
        task="conversion",
        file_type="checkpoint",
        description="Universal Procrustes RBF 68->48 landmark converter (MIT, NumPy-only, 2.6 MB)",
        variant="procrustes_68to48",
        sha256="798997729ca67cd957c8fd1c91e93d8e15725f1ce7f7c23dfd2de7178bbcc664",
    ),
    # -- Companion cross-platform 68-point pose checkpoints --
    ModelEntry(
        local_name="dlc3_rtmpose_m_v1.0.0.pt",
        hf_subfolder="v1.0.0/cross_platform",
        hf_filename="dlc3_rtmpose_m_v1.0.0.pt",
        task="pose",
        file_type="checkpoint",
        description="DeepLabCut 3.0.2 RTMPose-M v1.0.0 68-keypoint weights (Apache-2.0 weights / LGPL-3.0 DLC)",
        variant="dlc3_rtmpose",
        sha256="b813af80d951e92aad65c7d1ba080ca1c40b6293b3a7e10feeefff22a495afb4",
    ),
    ModelEntry(
        local_name="lp2_resnet18_v1.0.0.ckpt",
        hf_subfolder="v1.0.0/cross_platform",
        hf_filename="lp2_resnet18_v1.0.0.ckpt",
        task="pose",
        file_type="checkpoint",
        description="Lightning Pose 2.0 ResNet-18 v1.0.0 68-keypoint weights (MIT)",
        variant="lp2_resnet18",
        sha256="2a07229ebc7ab4a78fb8e4693b1ddeb694c2819e28778a4728a6a877b5ceb927",
    ),
    ModelEntry(
        local_name="sleap_convnext_tiny_v1.0.0.ckpt",
        hf_subfolder="v1.0.0/cross_platform",
        hf_filename="sleap_convnext_tiny_v1.0.0.ckpt",
        task="pose",
        file_type="checkpoint",
        description="SLEAP-NN ConvNeXt-Tiny v1.0.0 68-keypoint weights (BSD-3-Clause)",
        variant="sleap_convnext",
        sha256="871eb38e981df7bc079fa55a7c5bb7e36313b592d02123219c03b99fb7078fce",
    ),
]


# ---------- Derived convenience mappings ----------

# {local_name: (hf_subfolder, hf_filename)} — used by download functions
MODELS: Dict[str, Tuple[str, str]] = {
    e.local_name: (e.hf_subfolder, e.hf_filename) for e in MODEL_ENTRIES
}

LOCAL_FILENAMES: List[str] = [e.local_name for e in MODEL_ENTRIES]

DET_FILES: List[str] = [e.local_name for e in MODEL_ENTRIES if e.task == "detection"]
POSE_FILES: List[str] = [e.local_name for e in MODEL_ENTRIES if e.task == "pose"]
CLASSIFICATION_FILES: List[str] = [e.local_name for e in MODEL_ENTRIES if e.task == "classification"]
CONVERSION_FILES: List[str] = [e.local_name for e in MODEL_ENTRIES if e.task == "conversion"]


def get_model_entry(
    task: str, file_type: str, variant: str = "default"
) -> ModelEntry:
    """Look up a single model entry by task, file type, and variant.

    Args:
        task: ``"detection"``, ``"pose"``, ``"classification"``, or ``"conversion"``.
        file_type: ``"config"`` or ``"checkpoint"``.
        variant: Model variant (``"default"`` or e.g. ``"vitpose"``).

    Returns:
        The matching ModelEntry.

    Raises:
        KeyError: If no entry matches.
    """
    for entry in MODEL_ENTRIES:
        if (
            entry.task == task
            and entry.file_type == file_type
            and entry.variant == variant
        ):
            return entry
    raise KeyError(
        f"No model entry for task={task!r}, file_type={file_type!r}, "
        f"variant={variant!r}"
    )


AVAILABLE_VARIANTS: Dict[str, List[str]] = {}
for _e in MODEL_ENTRIES:
    AVAILABLE_VARIANTS.setdefault(_e.task, [])
    if _e.variant not in AVAILABLE_VARIANTS[_e.task]:
        AVAILABLE_VARIANTS[_e.task].append(_e.variant)
