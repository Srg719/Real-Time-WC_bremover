"""Configuration, paths, and zero-leak tuning parameters for MatteShield."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / "assets"
BACKGROUNDS_DIR = ASSETS_DIR / "backgrounds"
ICON_PATH = ASSETS_DIR / "matteshield.ico"
MODELS_DIR = PROJECT_ROOT / "models"
CALIBRATION_DIR = PROJECT_ROOT / "calibration_profiles"
RVM_MODEL_NAME = "rvm_mobilenetv3_fp32.onnx"
RVM_MODEL_PATH = MODELS_DIR / RVM_MODEL_NAME
RVM_MODEL_URL = (
    "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/"
    "rvm_mobilenetv3_fp32.onnx"
)
YUNET_MODEL_NAME = "face_detection_yunet_2023mar.onnx"
YUNET_MODEL_PATH = MODELS_DIR / YUNET_MODEL_NAME
YUNET_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)
DEFAULT_BLUR_TRANSPARENT_STRENGTH: float = 0.55


@dataclass
class MattingConfig:
    """Zero-leak hybrid matting and calibration parameters."""

    # Camera capture
    camera_index: int = 0
    width: int = 640
    height: int = 480
    fps: int = 30
    mirror: bool = True

    # Hardware / ONNX inference
    provider_preference: str = "auto"  # "auto" | "dml" | "cuda" | "cpu"
    downsample_ratio: float = 0.375    # Fast low-latency backbone (0.375 = 240x180 internal for 640x480)

    # Zero-Leak Matte Hardening (Crisp hair edges, zero wall-colour halo, zero background bleed)
    alpha_floor: float = 0.18          # Alpha below this snaps strictly to 0.0 (kills floating hair haze)
    alpha_ceiling: float = 0.88        # Alpha above this snaps strictly to 1.0 (solid hair/clothing)
    edge_gamma: float = 1.35           # Tightens faint outer haze without clipping real hair strands
    use_guided_refine: bool = True     # Razor-tight 1px edge-aware guided filter
    guided_radius: int = 1             # 3x3 window snaps directly to individual hair boundaries
    guided_eps: float = 5e-5

    # Static Background Fusion (from Pre-Flight Step 1)
    use_bg_fusion: bool = True
    bg_diff_threshold: float = 14.0    # Lab colour distance below which pixel matches static BG
    bg_sigma_multiplier: float = 2.6   # Adapts to per-pixel camera sensor noise
    bg_suppress_strength: float = 0.90 # Only applied to uncertain/background pixels (pha < 0.55)

    # Face/Body Connected-Component Anchor (from Pre-Flight Steps 2 & 3)
    use_component_anchor: bool = True
    single_person_only: bool = True    # Hide any second human walking/standing behind the front user
    min_component_area_ratio: float = 0.015  # Drop stray blobs < 1.5% of frame

    # Fail-Closed Privacy Guard
    fail_closed: bool = True
    empty_frame_alpha_threshold: float = 0.012  # <1.2% foreground => person left => full curtain
    empty_frame_grace: int = 4                  # Frames before engaging full privacy curtain

    # Foreground/Background Realism Match (looks like a real physical room!)
    webcam_match: bool = True                   # Match BG optical sharpness, grain & exposure to webcam
    color_match_strength: float = 0.22          # Ambient white-balance & light-wrap realism (0.0..0.45)

    # Background selection
    background_preset: str = "office"
    custom_background_path: str = ""
    background_blur: float = 0.0  # 0.0..1.0 slideable background blur strength

    # Calibration frame budgets
    bg_calib_frames: int = 40
    face_calib_frames: int = 25
    body_calib_frames: int = 25

    # Virtual camera
    enable_virtual_cam: bool = False


@dataclass
class HardwareProfile:
    """Result of local CPU/GPU/ONNX micro-benchmark."""

    selected_provider: str
    available_providers: Tuple[str, ...]
    gpu_name: str
    cpu_cores: int
    recommended_width: int
    recommended_height: int
    recommended_downsample: float
    dml_ms: float | None = None
    cpu_ms: float | None = None
    profile_tier: str = "BALANCED"
    notes: list[str] = field(default_factory=list)
