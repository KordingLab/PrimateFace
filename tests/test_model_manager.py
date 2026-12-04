"""Tests for the model manager."""

from pathlib import Path
from unittest.mock import patch

from primateface._model_manager import ModelManager


class TestModelManager:
    """Test model download and path resolution."""

    @patch("primateface._model_manager.verify_sha256")
    @patch("primateface._model_manager.hf_hub_download")
    def test_ensure_models_calls_hf_download(self, mock_download, mock_verify, tmp_path):
        """ensure_models should call hf_hub_download for RF-DETR-M + HRNetV2-W18 checkpoints (2 files; pose config is bundled)."""
        fake_path = tmp_path / "fake_model.pth"
        fake_path.touch()
        mock_download.return_value = str(fake_path)

        mgr = ModelManager()
        det_cfg, det_ckpt, pose_cfg, pose_ckpt = mgr.ensure_models()

        assert det_cfg is None
        assert pose_cfg.exists()
        assert mock_download.call_count == 2

        for call in mock_download.call_args_list:
            assert call.kwargs["repo_id"] == "fparodi/primateface-models"
            assert call.kwargs["library_name"] == "primateface"

    @patch("primateface._model_manager.verify_sha256")
    @patch("primateface._model_manager.hf_hub_download")
    def test_ensure_models_returns_4_paths(self, mock_download, mock_verify, tmp_path):
        fake_path = tmp_path / "fake.pth"
        fake_path.touch()
        mock_download.return_value = str(fake_path)

        mgr = ModelManager()
        result = mgr.ensure_models()
        assert len(result) == 4
        assert result[0] is None  # RF-DETR-M has no separate config file
        assert all(isinstance(p, Path) for p in result[1:])

    @patch("primateface._model_manager.verify_sha256")
    @patch("primateface._model_manager.hf_hub_download")
    def test_skips_download_when_files_exist(self, mock_download, mock_verify, tmp_path):
        """If model_dir has all default v1.0.0 files, should skip downloads."""
        for name in [
            "primateface_rfdetr_m_v1.0.0.pth",
            "hrnetv2_w18_dark_68kpt_v1.0.0_config.py",
            "primateface_hrnet_w18_v1.0.0.pth",
        ]:
            (tmp_path / name).touch()

        mgr = ModelManager(model_dir=tmp_path)
        mgr.ensure_models()

        mock_download.assert_not_called()

    @patch("primateface._model_manager.verify_sha256")
    @patch("primateface._model_manager.hf_hub_download")
    def test_creates_model_dir_if_missing(self, mock_download, mock_verify, tmp_path):
        fake_path = tmp_path / "fake.pth"
        fake_path.touch()
        mock_download.return_value = str(fake_path)

        new_dir = tmp_path / "models" / "subdir"
        mgr = ModelManager(model_dir=new_dir)
        mgr.ensure_models()

        assert new_dir.exists()
