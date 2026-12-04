"""Constants and configuration for PrimateFace demos.

This module contains shared constants, default configurations, and color schemes
used across all demo scripts for consistency.
"""

from typing import Dict, Tuple, List

# Detection and tracking constants
DET_CAT_ID = 0                  # Category ID for primate detection; corresponds to "face" in COCO
DEFAULT_BBOX_THR = 0.5          # Default detection confidence threshold
DEFAULT_KPT_THR = 0.7           # Default keypoint confidence threshold
DEFAULT_NMS_THR = 0.3           # Default NMS threshold

# Visualization colors (BGR format for OpenCV)
ID_COLORS_BGR: Dict[int, Tuple[int, int, int]] = {
    1: (0, 255, 0),             # Green
    2: (255, 0, 0),             # Blue
    3: (0, 0, 255),             # Red
    4: (255, 255, 0),           # Cyan
    5: (255, 0, 255),           # Magenta
    6: (0, 255, 255),           # Yellow
    7: (128, 0, 128),           # Purple
    8: (0, 128, 255),           # Orange
}
DEFAULT_COLOR_BGR: Tuple[int, int, int] = (128, 128, 128)  # Gray
TEXT_COLOR_BGR: Tuple[int, int, int] = (255, 255, 255)  # White

# Matplotlib colors (for visualization scripts)
BBOX_COLOR_HEX = '#66B2FF'      # Sky Blue
KEYPOINT_COLOR_HEX = '#FFFF00'  # Yellow
SKELETON_COLOR_HEX = '#FF00FF'  # Magenta

# Drawing parameters
KEYPOINT_RADIUS = 3
LINE_THICKNESS = 1
BBOX_THICKNESS = 2
KEYPOINT_SIZE_MPL = 1           # Size for matplotlib scatter plot (in points)
LINE_THICKNESS_MPL = 1.5
BBOX_LINE_THICKNESS_MPL = 1.5
DEFAULT_FIG_DPI = 300

# Smoothing parameters
DEFAULT_MEDIAN_WINDOW = 5       # Window size for median filter (must be odd)
DEFAULT_SAVGOL_WINDOW = 7       # Window size for Savitzky-Golay filter (must be odd)
DEFAULT_SAVGOL_ORDER = 1        # Polynomial order for Savitzky-Golay filter (1: causal end-point estimate reduces jitter ~25-30% with no lag on constant velocity; 3 barely filters)

# File extensions
IMAGE_EXTENSIONS: List[str] = [
    "*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff"
]
VIDEO_EXTENSIONS: List[str] = [
    "*.mp4", "*.avi", "*.mov", "*.mkv", "*.webm"
]

# Canonical 69 PrimateFace v1.0.0 label-genera (alphabetically sorted; matches ConvNeXt-Small checkpoint)
PRIMATE_GENERA: List[str] = [
    "Allenopithecus", "Allocebus", "Allochrocebus", "Alouatta", "Aotus",
    "Arctocebus", "Ateles", "Avahi", "Brachyteles", "Cacajao", "Callicebus",
    "Callimico", "Callithrix", "Cebuella", "Cebus", "Cercocebus",
    "Cercopithecus", "Cheirogaleus", "Chiropotes", "Chlorocebus", "Colobus",
    "Daubentonia", "Erythrocebus", "Eulemur", "Euoticus", "Galago",
    "Gorilla", "Hapalemur", "Hoolock", "Hylobates", "Indri", "Lagothrix",
    "Lemur", "Leontopithecus", "Lepilemur", "Lophocebus", "Loris", "Macaca",
    "Mandrillus", "Mico", "Microcebus", "Miopithecus", "Mirza", "Nasalis",
    "Nomascus", "Nycticebus", "Otolemur", "Pan", "Papio", "Perodicticus",
    "Phaner", "Piliocolobus", "Pithecia", "Pongo", "Presbytis", "Procolobus",
    "Prolemur", "Propithecus", "Pygathrix", "Rhinopithecus", "Saguinus",
    "Saimiri", "Sapajus", "Semnopithecus", "Symphalangus", "Tarsius", "Theropithecus",
    "Trachypithecus", "Varecia",
]

# ---------------------------------------------------------------------------
# Face alignment constants (68-point to 5-point landmark mapping)
# ---------------------------------------------------------------------------
import numpy as np  # noqa: E402

LANDMARK_5PT_FROM_68_INDICES: Dict[str, any] = {
    "left_eye_indices": list(range(36, 42)),
    "right_eye_indices": list(range(42, 48)),
    "nose_tip_idx": 30,
    "left_mouth_corner_idx": 48,
    "right_mouth_corner_idx": 54,
}

_TARGET_REGION_SIZE = 180.0
_CANVAS_SIZE = 256.0
_REFERENCE_SIZE = 112.0
_SCALE = _TARGET_REGION_SIZE / _REFERENCE_SIZE
_OFFSET = (_CANVAS_SIZE - _TARGET_REGION_SIZE) / 2.0

TARGET_LANDMARKS_5PT_256X256: np.ndarray = np.array([
    [38.2946 * _SCALE + _OFFSET, 51.6963 * _SCALE + _OFFSET],
    [73.5318 * _SCALE + _OFFSET, 51.5014 * _SCALE + _OFFSET],
    [56.0252 * _SCALE + _OFFSET, 71.7366 * _SCALE + _OFFSET],
    [41.5493 * _SCALE + _OFFSET, 92.3655 * _SCALE + _OFFSET],
    [70.7299 * _SCALE + _OFFSET, 92.2041 * _SCALE + _OFFSET],
], dtype=np.float32)

# ArcFace-standard 112x112 target landmarks (the unscaled originals)
TARGET_LANDMARKS_5PT_112X112: np.ndarray = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)

ALIGNED_FACE_SIZE: int = 256