"""Unit tests for the permissive-license (AGPL-free) GUI module."""

from __future__ import annotations

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np


def _install_mocks() -> None:
    for mod in (
        "mmdet",
        "mmdet.apis",
        "mmpose",
        "mmpose.apis",
        "mmpose.utils",
        "mmpose.evaluation",
        "mmpose.evaluation.functional",
        "mmpose.structures",
        "mmpose.registry",
        "rfdetr",
        "segment_anything",
    ):
        sys.modules.setdefault(mod, MagicMock())


_install_mocks()

from gui.constants import (  # noqa: E402
    DEFAULT_BBOX_THR,
    DEFAULT_MAX_MONKEYS,
    IMAGE_EXTENSIONS,
    KEYPOINT_COLOR_CENTER,
    KEYPOINT_COLOR_LEFT,
    KEYPOINT_COLOR_RIGHT,
    VIDEO_EXTENSIONS,
)
from gui.core.detectors import Detector  # noqa: E402
from gui.core.models import FrameworkType, ModelManager  # noqa: E402
from gui.core.pose import PoseEstimator  # noqa: E402
from gui.core.sam import SAMMasker  # noqa: E402
from gui.pseudolabel import create_parser  # noqa: E402


class TestConstants(unittest.TestCase):
    def test_colors_and_defaults(self) -> None:
        for color in (KEYPOINT_COLOR_LEFT, KEYPOINT_COLOR_RIGHT, KEYPOINT_COLOR_CENTER):
            self.assertEqual(len(color), 3)
            self.assertTrue(all(0 <= v <= 255 for v in color))
        self.assertTrue(0.0 < DEFAULT_BBOX_THR < 1.0)
        self.assertGreater(DEFAULT_MAX_MONKEYS, 0)
        self.assertIn(".jpg", IMAGE_EXTENSIONS)
        self.assertIn(".mp4", VIDEO_EXTENSIONS)


class TestFrameworkTypes(unittest.TestCase):
    def test_no_agpl_ultralytics_framework(self) -> None:
        values = {ft.value for ft in FrameworkType}
        self.assertIn("rfdetr", values)
        self.assertIn("mmdet", values)
        self.assertIn("mmpose", values)
        self.assertIn("sam", values)
        self.assertNotIn("ultralytics", values)


class TestDetectorRFDETR(unittest.TestCase):
    def test_rfdetr_detect_frame_orders_and_caps(self) -> None:
        fake_model = MagicMock()
        fake_model.predict.return_value = SimpleNamespace(
            xyxy=np.array([[10.0, 20.0, 50.0, 60.0], [1.0, 2.0, 30.0, 40.0]]),
            confidence=np.array([0.72, 0.95]),
        )
        mgr = MagicMock(spec=ModelManager)
        mgr.load_model.return_value = (fake_model, {"framework": "rfdetr"})

        det = Detector(
            framework="rfdetr",
            checkpoint_path="primateface_rfdetr_m_v1.0.0.pth",
            bbox_thr=0.5,
            max_instances=1,
            model_manager=mgr,
        )
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        boxes, scores = det.detect_frame(frame, return_scores=True)
        self.assertEqual(len(boxes), 1)
        self.assertAlmostEqual(scores[0], 0.95, places=4)
        self.assertEqual(boxes[0], [1.0, 2.0, 30.0, 40.0])

    def test_rfdetr_empty_returns_empty(self) -> None:
        fake_model = MagicMock()
        fake_model.predict.return_value = SimpleNamespace(
            xyxy=np.zeros((0, 4)),
            confidence=np.zeros((0,)),
        )
        mgr = MagicMock(spec=ModelManager)
        mgr.load_model.return_value = (fake_model, {"framework": "rfdetr"})
        det = Detector(framework="rfdetr", checkpoint_path="dummy.pth", model_manager=mgr)
        self.assertEqual(det.detect_frame(np.zeros((64, 64, 3), dtype=np.uint8)), [])


class TestPoseAndSAM(unittest.TestCase):
    def test_pose_estimator_init_mmpose(self) -> None:
        fake_model = MagicMock()
        fake_model.cfg.model.head.out_channels = 68
        mgr = MagicMock(spec=ModelManager)
        mgr.load_model.return_value = (
            fake_model,
            {"framework": "mmpose", "keypoint_names": [f"k{i}" for i in range(68)], "skeleton_links": []},
        )
        pe = PoseEstimator(framework="mmpose", config_path="c.py", checkpoint_path="m.pth", model_manager=mgr)
        self.assertEqual(pe.framework, FrameworkType.MMPOSE)
        self.assertEqual(pe.estimate_pose(np.zeros((64, 64, 3), dtype=np.uint8), []), [])

    def test_sam_requires_checkpoint(self) -> None:
        with self.assertRaises(ValueError):
            SAMMasker(checkpoint_path=None)

    def test_sam_composite_mask(self) -> None:
        empty = SAMMasker.composite_mask(np.zeros((0, 16, 16), dtype=np.uint8), (16, 16))
        self.assertEqual(empty.shape, (16, 16))
        self.assertEqual(int(empty.sum()), 0)


class TestPseudolabelCLI(unittest.TestCase):
    def test_cli_defaults_to_rfdetr_and_rejects_ultralytics(self) -> None:
        parser = create_parser()
        args = parser.parse_args(
            ["generate", "--input", "in_dir", "--type", "image", "--det-checkpoint", "det.pth", "--output-dir", "out_dir"]
        )
        self.assertEqual(args.framework, "rfdetr")
        self.assertEqual(args.pose_framework, "mmpose")
        with self.assertRaises(SystemExit):
            parser.parse_args(
                ["generate", "--input", "in_dir", "--type", "image", "--framework", "ultralytics", "--det-checkpoint", "x", "--output-dir", "o"]
            )


if __name__ == "__main__":
    unittest.main()
