"""Regression tests for PR #19 notebook utilities and export/edge-case fixes."""

from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = REPO_ROOT / "demos" / "notebooks"


def _load_notebook_cell(nb_name: str, cell_index: int) -> str:
    nb = json.loads((NOTEBOOKS_DIR / nb_name).read_text())
    return "".join(nb["cells"][cell_index]["source"])


def test_download_v1_models_preserves_hf_cache_symlink_extension(tmp_path: Path) -> None:
    """output_dir=None must keep the snapshot symlink path (.py), not dereference to blobs/<sha>."""
    if str(NOTEBOOKS_DIR) not in sys.path:
        sys.path.insert(0, str(NOTEBOOKS_DIR))
    import notebook_utils

    blobs_dir = tmp_path / "blobs"
    snap_dir = tmp_path / "snapshots" / "abc123" / "v1.0.0" / "pose"
    blobs_dir.mkdir(parents=True)
    snap_dir.mkdir(parents=True)

    blob_file = blobs_dir / "deadbeef0123456789"
    blob_file.write_text("model = dict(type='TopdownPoseEstimator')\n")
    symlink_path = snap_dir / "mmpose_config.py"
    symlink_path.symlink_to(blob_file)

    with patch("huggingface_hub.hf_hub_download", return_value=str(symlink_path)):
        result = notebook_utils.download_models_hf(
            keys=["mmpose_config"],
            output_dir=None,
            verify=False,
        )

    returned = result["mmpose_config"]
    assert returned == symlink_path
    assert returned.suffix == ".py"
    assert returned.name == "mmpose_config.py"
    assert returned.is_symlink()


def test_batch_video_export_cell_preserves_missed_frames_and_per_frame_coco(tmp_path: Path) -> None:
    """Cell 10 of batch_video_and_export.ipynb must preserve missed frames in DLC and emit per-frame COCO."""
    cell_src = _load_notebook_cell("batch_video_and_export.ipynb", 10)

    def _mock_face(frame_i: int) -> SimpleNamespace:
        kpts = np.zeros((68, 3), dtype=np.float32)
        kpts[:, 0] = 10.0 + frame_i
        kpts[:, 1] = 20.0 + frame_i
        kpts[:, 2] = 0.9
        return SimpleNamespace(
            bbox=np.array([5.0, 6.0, 55.0, 66.0], dtype=np.float32),
            keypoints=kpts,
            score=0.95,
        )

    # 5 frames: detected on 0, 2, 4; missed on 1, 3
    frame_faces = [_mock_face(0), None, _mock_face(2), None, _mock_face(4)]
    df = pd.DataFrame(
        [
            {
                "frame": i,
                "time_s": i / 30.0,
                "detected": f is not None,
                "score": 0.95 if f is not None else np.nan,
                "quality_score": 0.8 if f is not None else np.nan,
                "mouth_aperture": 0.1 if f is not None else np.nan,
                "yaw": 0.0 if f is not None else np.nan,
                "pitch": 0.0 if f is not None else np.nan,
                "roll": 0.0 if f is not None else np.nan,
            }
            for i, f in enumerate(frame_faces)
        ]
    )

    # Write a tiny 5-frame test video (64x48) so Cell 10 extracts real COCO frame JPEGs
    video_path = tmp_path / "gorilla_6s.avi"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (64, 48)
    )
    assert writer.isOpened(), "Failed to create synthetic test video"
    for i in range(5):
        writer.write(np.full((48, 64, 3), i * 40, dtype=np.uint8))
    writer.release()

    ns = {
        "cv2": cv2,
        "np": np,
        "pd": pd,
        "Path": Path,
        "OUT_DIR": tmp_path,
        "VIDEO_PATH": video_path,
        "frame_faces": frame_faces,
        "frame_size": (64, 48),
        "df": df,
    }
    exec(compile(cell_src, "batch_video_and_export.ipynb#cell10", "exec"), ns)

    dlc_check = ns["dlc_check"]
    assert dlc_check.shape == (5, 204)
    assert list(dlc_check.index) == [0, 1, 2, 3, 4]
    assert np.isnan(dlc_check.loc[1]).all()
    assert np.isnan(dlc_check.loc[3]).all()
    assert dlc_check.loc[0, ("primateface_v1", "point_0", "x")] == pytest.approx(10.0)
    assert dlc_check.loc[2, ("primateface_v1", "point_0", "x")] == pytest.approx(12.0)
    assert dlc_check.loc[4, ("primateface_v1", "point_0", "x")] == pytest.approx(14.0)

    coco_check = ns["coco_check"]
    assert len(coco_check["images"]) == 5
    assert [img["id"] for img in coco_check["images"]] == [1, 2, 3, 4, 5]
    assert [img["frame_idx"] for img in coco_check["images"]] == [0, 1, 2, 3, 4]
    for img in coco_check["images"]:
        img_file = tmp_path / img["file_name"]
        assert img_file.exists()
        loaded = cv2.imread(str(img_file))
        assert loaded is not None and loaded.shape[:2] == (48, 64)
    assert len(coco_check["annotations"]) == 3
    assert [ann["image_id"] for ann in coco_check["annotations"]] == [1, 3, 5]


@pytest.mark.parametrize(
    "frame_records",
    [
        [],  # zero detections above threshold
        [
            {
                "frame_idx": 5,
                "timestamp_s": 0.1667,
                "track_id": 1,
                "score": 0.85,
                "x1": 10.0,
                "y1": 10.0,
                "x2": 50.0,
                "y2": 50.0,
            }
        ],  # transient single-frame track filtered by MIN_TRACK_FRAMES=3
    ],
)
def test_lemur_timestamping_handles_zero_retained_tracks(
    tmp_path: Path, frame_records: list
) -> None:
    """Cells 9 (post-loop), 11, 13, and 15 of lemur_video_timestamping.ipynb must handle 0 tracks."""
    cell9_src = _load_notebook_cell("lemur_video_timestamping.ipynb", 9)
    cell11_src = _load_notebook_cell("lemur_video_timestamping.ipynb", 11)
    cell13_src = _load_notebook_cell("lemur_video_timestamping.ipynb", 13)
    cell15_src = _load_notebook_cell("lemur_video_timestamping.ipynb", 15)

    # Extract post-loop filtering block from Cell 9
    marker = "elapsed_s = time.perf_counter() - t0"
    assert marker in cell9_src
    post_loop_src = cell9_src[cell9_src.index(marker) :]

    ns = {
        "datetime": datetime,
        "json": json,
        "np": np,
        "pd": pd,
        "Path": Path,
        "Dict": dict,
        "List": list,
        "Tuple": tuple,
        "time": __import__("time"),
        "t0": 0.0,
        "frame_records": frame_records,
        "processed_frames": list(range(30)),
        "frame_idx": 30,
        "DEVICE": "cpu",
        "CONF_THRESHOLD": 0.70,
        "SAMPLE_EVERY": 1,
        "IOU_MATCH_THR": 0.30,
        "MAX_GAP_FRAMES": 5,
        "MIN_TRACK_FRAMES": 3,
        "FPS": 30.0,
        "TOTAL_FRAMES": 30,
        "DURATION_S": 1.0,
        "video_path": Path("empty_clip.mp4"),
        "OUTPUT_DIR": tmp_path,
        "annotated_sample": None,
    }

    exec(compile(post_loop_src, "lemur_video_timestamping.ipynb#cell9_post", "exec"), ns)
    assert len(ns["df_frames"]) == 0
    assert "track_id" in ns["df_frames"].columns

    exec(compile(cell11_src, "lemur_video_timestamping.ipynb#cell11", "exec"), ns)
    assert len(ns["df_bouts"]) == 0
    assert len(ns["df_track_summary"]) == 0
    assert ns["overall_metrics"]["num_tracks"] == 0
    assert ns["overall_metrics"]["total_bouts"] == 0

    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ns["plt"] = plt
    with patch.object(plt, "show"):
        exec(compile(cell13_src, "lemur_video_timestamping.ipynb#cell13", "exec"), ns)
    plt.close("all")
    assert (tmp_path / "timestamping_summary.png").exists()

    exec(compile(cell15_src, "lemur_video_timestamping.ipynb#cell15", "exec"), ns)
    boris_data = json.loads((tmp_path / "empty_clip.boris").read_text())
    assert boris_data["observations"]["empty_clip"]["events"] == []
    assert list(ns["df_boris_preview"].columns) == [
        "Timestamp (s)",
        "Subject",
        "Behavior",
        "Event Type",
    ]
