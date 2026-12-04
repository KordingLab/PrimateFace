#!/usr/bin/env python3
"""Download PrimateFace v1.0.0 models from Hugging Face Hub with SHA-256 verification.

By default downloads the compact core v1.0.0 permissive stack (RF-DETR-M detector,
HRNetV2-W18 and RTMPose-M 68-point pose models + configs, ConvNeXt-Small 69-genus
classifier, and the 2.6-MB Procrustes RBF 68->48 landmark converter).

Optional flags include ViTPose-L (1.23 GB), cross-platform pose weights (DeepLabCut 3.0.2,
Lightning Pose 2.0, SLEAP-NN), or the legacy v0.1.0 Cascade R-CNN detector.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Iterable, List

try:
    from primateface._model_registry import (
        HF_REPO_ID,
        HF_REPO_URL,
        LIBRARY_NAME,
        LIBRARY_VERSION,
        MODEL_ENTRIES,
        ModelEntry,
        verify_sha256,
    )
except ImportError:
    from model_registry import (  # type: ignore[no-redef]
        HF_REPO_ID,
        HF_REPO_URL,
        LIBRARY_NAME,
        LIBRARY_VERSION,
        MODEL_ENTRIES,
        ModelEntry,
        verify_sha256,
    )

_LEGACY_VARIANTS = {"cascade_rcnn_v1"}
_XPLAT_VARIANTS = {"dlc3_rtmpose", "lp2_resnet18", "sleap_convnext"}
_VITPOSE_VARIANTS = {"vitpose"}


def select_entries(
    include_vitpose: bool = False,
    include_cross_platform: bool = False,
    include_legacy: bool = False,
    download_all: bool = False,
) -> List[ModelEntry]:
    """Select which registry entries to download."""
    selected: List[ModelEntry] = []
    for entry in MODEL_ENTRIES:
        if download_all:
            selected.append(entry)
            continue
        if entry.variant in _LEGACY_VARIANTS and not include_legacy:
            continue
        if entry.variant in _XPLAT_VARIANTS and not include_cross_platform:
            continue
        if entry.variant in _VITPOSE_VARIANTS and not include_vitpose:
            continue
        selected.append(entry)
    return selected


def download_models(
    output_dir: str = ".",
    force: bool = False,
    include_vitpose: bool = False,
    include_cross_platform: bool = False,
    include_legacy: bool = False,
    download_all: bool = False,
    verify_checksums: bool = True,
) -> bool:
    """Download selected PrimateFace models to output_dir and verify SHA-256 digests."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print(
            "ERROR: huggingface_hub is required to download models.\n"
            "Install with:  uv pip install huggingface-hub\n"
            "  or:          pip install huggingface-hub",
            file=sys.stderr,
        )
        return False

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    entries: Iterable[ModelEntry] = select_entries(
        include_vitpose=include_vitpose,
        include_cross_platform=include_cross_platform,
        include_legacy=include_legacy,
        download_all=download_all,
    )

    print(f"Downloading PrimateFace v{LIBRARY_VERSION} models to: {output_path.absolute()}")
    print(f"Source: {HF_REPO_URL}\n")

    downloaded: List[Path] = []
    for entry in entries:
        output_file = output_path / entry.local_name

        if output_file.exists() and not force:
            if verify_checksums and entry.sha256:
                verify_sha256(output_file, entry.sha256)
            size_mb = output_file.stat().st_size / (1024 * 1024)
            print(f"  Already exists (verified): [{entry.task}] {entry.local_name} ({size_mb:.1f} MB)")
            downloaded.append(output_file)
            continue

        print(f"  Downloading [{entry.task}/{entry.file_type}]: {entry.local_name} ...")
        cached_path = Path(
            hf_hub_download(
                repo_id=HF_REPO_ID,
                filename=entry.hf_filename,
                subfolder=entry.hf_subfolder,
                library_name=LIBRARY_NAME,
                library_version=LIBRARY_VERSION,
            )
        )
        if verify_checksums and entry.sha256:
            verify_sha256(cached_path, entry.sha256)

        shutil.copy2(str(cached_path), str(output_file))
        size_mb = output_file.stat().st_size / (1024 * 1024)
        print(f"    Saved & verified: {entry.local_name} ({size_mb:.1f} MB)")
        downloaded.append(output_file)

    print("\nAll selected models downloaded and verified!")
    print("\nFiles:")
    for file_path in downloaded:
        if file_path.exists():
            size_mb = file_path.stat().st_size / (1024 * 1024)
            print(f"  - {file_path.name} ({size_mb:.1f} MB)")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download PrimateFace v1.0.0 models from Hugging Face Hub with SHA-256 checks"
    )
    parser.add_argument(
        "output_dir",
        nargs="?",
        default=".",
        help="Directory to save models (default: current directory)",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if files already exist")
    parser.add_argument("--include-vitpose", action="store_true", help="Include ViTPose-L (1.23 GB)")
    parser.add_argument(
        "--include-cross-platform",
        action="store_true",
        help="Include DeepLabCut 3.0.2, Lightning Pose 2.0, and SLEAP-NN companion checkpoints",
    )
    parser.add_argument(
        "--include-legacy",
        action="store_true",
        help="Include legacy v0.1.0 MMDetection Cascade R-CNN comparator",
    )
    parser.add_argument("--all", dest="download_all", action="store_true", help="Download all registered models")
    parser.add_argument("--no-verify", action="store_true", help="Skip SHA-256 verification")
    args = parser.parse_args()

    try:
        ok = download_models(
            args.output_dir,
            force=args.force,
            include_vitpose=args.include_vitpose,
            include_cross_platform=args.include_cross_platform,
            include_legacy=args.include_legacy,
            download_all=args.download_all,
            verify_checksums=not args.no_verify,
        )
        return 0 if ok else 1
    except Exception as exc:
        print(f"Error downloading models: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
