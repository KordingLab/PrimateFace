"""Tests for pure-Python mmcv-lite compatibility and notebook utilities."""

import numpy as np


def test_enable_mmpose_lite_compat_is_idempotent() -> None:
    """Calling _enable_mmpose_lite_compat repeatedly must never raise."""
    from primateface._processor import _enable_mmpose_lite_compat

    _enable_mmpose_lite_compat()
    _enable_mmpose_lite_compat()


def test_umeyama_eye_align_output_shape() -> None:
    """2-point Umeyama eye alignment produces a square aligned crop of requested size."""
    import sys
    from pathlib import Path

    nb_dir = str(Path(__file__).resolve().parents[1] / "demos" / "notebooks")
    if nb_dir not in sys.path:
        sys.path.insert(0, nb_dir)
    from notebook_utils import DEFAULT_V1_MODEL_KEYS, umeyama_eye_align

    assert "rfdetr_checkpoint" in DEFAULT_V1_MODEL_KEYS
    assert "mmdet_checkpoint" not in DEFAULT_V1_MODEL_KEYS

    img = np.zeros((256, 256, 3), dtype=np.uint8)
    kpts = np.zeros((68, 3), dtype=np.float32)
    # Place left and right eye clusters horizontally separated
    kpts[36:42, 0] = 90.0
    kpts[36:42, 1] = 100.0
    kpts[42:48, 0] = 166.0
    kpts[42:48, 1] = 100.0
    kpts[:, 2] = 0.95

    aligned = umeyama_eye_align(img, kpts, output_size=112)
    assert aligned.shape == (112, 112, 3)
    assert aligned.dtype == np.uint8
