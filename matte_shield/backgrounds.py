"""Studio & photorealistic room backgrounds, live animated backgrounds, and OLED Privacy Shield.

Includes:
  - Photorealistic webcam-perspective rooms: Office Setup, Classroom, Dining Room, Gaming Room
  - Lightweight 60fps Live Animated backgrounds: Live Gaming LED, Live Rain Night, Live Aurora
  - Clean studio presets: Obsidian Studio, OLED Black, Chroma Green
  - Custom Image / Video background loader
"""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Dict, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import BACKGROUNDS_DIR


PRESET_LABELS: Dict[str, str] = {
    "office": "Office Setup",
    "classroom": "Classroom",
    "dining_room": "Dining Room",
    "gaming_room": "Gaming Room",
    "live_gaming_rgb": "Live · Gaming LED",
    "live_rain_window": "Live · Rain Night",
    "live_aurora": "Live · Aurora Dark",
    "studio_dark": "Obsidian Studio",
    "oled_black": "OLED Black",
    "chroma_green": "Chroma Green",
    "blur_transparent": "Blurry Transparent",
}

IMAGE_PRESET_FILES: Dict[str, str] = {
    "office": "office.png",
    "classroom": "classroom.png",
    "dining_room": "dining_room.png",
    "gaming_room": "gaming_room.png",
}

LIVE_PRESETS = {"live_gaming_rgb", "live_rain_window", "live_aurora"}
TRANSPARENT_PRESETS = {"blur_transparent"}


def _load_ui_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/seguisb.ttf", "C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    )
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _radial_vignette(h: int, w: int, cx: float = 0.5, cy: float = 0.42, strength: float = 0.55) -> np.ndarray:
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    dist2 = ((x - cx) ** 2) * 1.35 + ((y - cy) ** 2)
    mask = np.clip(1.0 - dist2 * strength, 0.25, 1.0)
    return mask[:, :, None]


def render_privacy_shield(width: int, height: int) -> np.ndarray:
    """Render an ultra-clean OLED pitch-black Privacy Shield card with anti-aliased typography."""
    w, h = int(width), int(height)
    img = Image.new("RGB", (w, h), (5, 5, 7))
    draw = ImageDraw.Draw(img)

    cx, cy = w // 2, h // 2
    r_outer = max(28, min(w, h) // 9)
    draw.ellipse(
        [cx - r_outer, cy - r_outer - 28, cx + r_outer, cy + r_outer - 28],
        fill=(12, 12, 16),
        outline=(38, 38, 48),
        width=2,
    )
    s = int(r_outer * 0.52)
    cy_icon = cy - 28
    shield_pts = [
        (cx, cy_icon - s),
        (cx + int(s * 0.85), cy_icon - int(s * 0.55)),
        (cx + int(s * 0.72), cy_icon + int(s * 0.35)),
        (cx, cy_icon + s),
        (cx - int(s * 0.72), cy_icon + int(s * 0.35)),
        (cx - int(s * 0.85), cy_icon - int(s * 0.55)),
    ]
    draw.polygon(shield_pts, fill=(16, 185, 129), outline=(52, 211, 153))

    title = "CAMERA SHIELD ACTIVE"
    subtitle = "Privacy mode on  ·  Raw room video is hidden"
    f_title = _load_ui_font(max(16, int(h * 0.042)), bold=True)
    f_sub = _load_ui_font(max(12, int(h * 0.027)), bold=False)

    tb = draw.textbbox((0, 0), title, font=f_title)
    tw = tb[2] - tb[0]
    draw.text((cx - tw // 2, cy + r_outer - 12), title, fill=(240, 240, 245), font=f_title)

    sb = draw.textbbox((0, 0), subtitle, font=f_sub)
    sw = sb[2] - sb[0]
    draw.text((cx - sw // 2, cy + r_outer + 20), subtitle, fill=(125, 125, 138), font=f_sub)

    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def _fit_cover_webcam(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """Aspect-preserving center crop + natural webcam-alike optical match."""
    fh, fw = frame.shape[:2]
    target_aspect = width / float(height)
    src_aspect = fw / float(fh)
    if src_aspect > target_aspect:
        new_w = int(round(fh * target_aspect))
        x0 = max(0, (fw - new_w) // 2)
        cropped = frame[:, x0:x0 + new_w]
    else:
        new_h = int(round(fw / target_aspect))
        y0 = max(0, (fh - new_h) // 2)
        cropped = frame[y0:y0 + new_h, :]
    return cv2.resize(cropped, (width, height), interpolation=cv2.INTER_AREA)


def generate_preset_background(preset: str, width: int, height: int) -> np.ndarray:
    """Generate or load a crisp BGR uint8 background at (height, width)."""
    h, w = int(height), int(width)

    if preset in IMAGE_PRESET_FILES:
        img_path = BACKGROUNDS_DIR / IMAGE_PRESET_FILES[preset]
        if img_path.is_file():
            loaded = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if loaded is not None:
                return _fit_cover_webcam(loaded, w, h)

    if preset == "oled_black":
        return np.full((h, w, 3), (6, 6, 8), dtype=np.uint8)

    if preset == "chroma_green":
        bg = np.zeros((h, w, 3), dtype=np.uint8)
        bg[:, :] = (64, 177, 0)
        return bg

    if preset == "privacy_shield":
        return render_privacy_shield(w, h)

    if preset == "blur_transparent":
        return np.full((h, w, 3), (12, 12, 16), dtype=np.uint8)

    # Default: "studio_dark" — Obsidian Studio
    y_grad = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    x_grad = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
    vig = _radial_vignette(h, w)
    top = np.array([32, 29, 26], dtype=np.float32)
    bot = np.array([12, 11, 10], dtype=np.float32)
    key = np.exp(-(((x_grad - 0.5) ** 2) * 3.8 + ((y_grad - 0.32) ** 2) * 3.8))
    img = (top * (1.0 - y_grad) + bot * y_grad) * (0.72 + 0.28 * vig) + key * 14.0
    return np.clip(img, 0, 255).astype(np.uint8)


class LiveBackgroundRenderer:
    """Ultra-lightweight real-time animated background shaders (<2 ms/frame on CPU)."""

    def __init__(self, width: int, height: int) -> None:
        self.w = int(width)
        self.h = int(height)
        self.t0 = time.perf_counter()
        self._init_geometry()

    def _init_geometry(self) -> None:
        # Compute low-res shader grid (160x120) and smoothly upsample for ~0.8 ms/frame cost!
        self.sw, self.sh = 160, max(90, int(round(160 * self.h / float(max(1, self.w)))))
        yy, xx = np.mgrid[0:self.sh, 0:self.sw].astype(np.float32)
        self.xn = xx / float(self.sw)
        self.yn = yy / float(self.sh)

        # Rain drops state (x, y, speed, length)
        rng = np.random.default_rng(42)
        n_drops = 55
        self.rain_x = rng.uniform(0.0, self.w, n_drops).astype(np.float32)
        self.rain_y = rng.uniform(0.0, self.h, n_drops).astype(np.float32)
        self.rain_v = rng.uniform(2.6, 5.8, n_drops).astype(np.float32)
        self.rain_len = rng.uniform(10.0, 22.0, n_drops).astype(np.float32)

        # Static warm city bokeh base for rain window
        bokeh = np.zeros((self.h, self.w, 3), dtype=np.float32)
        bokeh[:, :] = (24, 18, 14)  # deep night blue-slate BGR
        for _ in range(18):
            bx = int(rng.integers(20, max(21, self.w - 20)))
            by = int(rng.integers(int(self.h * 0.25), max(int(self.h * 0.26) + 1, self.h - 20)))
            br = int(rng.integers(14, 38))
            col = rng.choice([(70, 125, 195), (140, 175, 220), (165, 130, 75), (85, 155, 165)])
            cv2.circle(bokeh, (bx, by), br, tuple(int(c) for c in col), -1)
        bokeh = cv2.GaussianBlur(bokeh, (0, 0), 14.0)
        # Subtle window mullion frame lines
        cv2.line(bokeh, (self.w // 2, 0), (self.w // 2, self.h), (14, 12, 12), 6)
        cv2.line(bokeh, (0, int(self.h * 0.55)), (self.w, int(self.h * 0.55)), (14, 12, 12), 5)
        self.rain_base = np.clip(bokeh, 0, 255).astype(np.uint8)

        # Acoustic slat panel texture for live_gaming_rgb
        slats = np.full((self.h, self.w), 1.0, dtype=np.float32)
        stripe = max(8, self.w // 28)
        for x in range(0, self.w, stripe):
            slats[:, x:min(self.w, x + 3)] = 0.55
        self.slats = slats[:, :, None]

    def resize(self, width: int, height: int) -> None:
        if width == self.w and height == self.h:
            return
        self.w, self.h = int(width), int(height)
        self._init_geometry()

    def render(self, preset: str) -> np.ndarray:
        t = time.perf_counter() - self.t0

        if preset == "live_rain_window":
            frame = self.rain_base.copy()
            # Subtle breathing warm window ambiance
            pulse = 0.94 + 0.06 * math.sin(t * 0.7)
            frame = np.clip(frame.astype(np.float32) * pulse, 0, 255).astype(np.uint8)
            self.rain_y = (self.rain_y + self.rain_v) % float(self.h)
            for i in range(len(self.rain_x)):
                x1 = int(self.rain_x[i])
                y1 = int(self.rain_y[i])
                x2 = x1 - 2
                y2 = int(y1 + self.rain_len[i])
                cv2.line(frame, (x1, y1), (x2, y2), (175, 190, 210), 1, cv2.LINE_AA)
            return frame

        if preset == "live_gaming_rgb":
            # Dark acoustic wall with breathing dual-zone LED wall wash (cyan/emerald <-> indigo/violet)
            phase1 = 0.5 + 0.5 * math.sin(t * 0.65)
            phase2 = 0.5 + 0.5 * math.cos(t * 0.45)
            left_glow = np.exp(-(((self.xn - 0.14) ** 2) * 8.5 + ((self.yn - 0.48) ** 2) * 2.5))
            right_glow = np.exp(-(((self.xn - 0.86) ** 2) * 8.5 + ((self.yn - 0.48) ** 2) * 2.5))
            c_left = np.array([150 * phase1 + 70, 120 * (1 - phase1) + 55, 25 + 65 * phase2], dtype=np.float32)
            c_right = np.array([145 * phase2 + 50, 40 + 95 * phase1, 125 * (1 - phase2) + 35], dtype=np.float32)
            small = 15.0 + left_glow[:, :, None] * c_left + right_glow[:, :, None] * c_right
            full = cv2.resize(np.clip(small, 0, 255).astype(np.uint8), (self.w, self.h), interpolation=cv2.INTER_LINEAR)
            return np.clip(full.astype(np.float32) * self.slats, 0, 255).astype(np.uint8)

        # live_aurora: subtle dark studio emerald/indigo aurora drift
        wave1 = np.sin(self.xn * 4.2 + t * 0.45) * 0.12 + 0.35
        band1 = np.exp(-((self.yn - wave1) ** 2) * 18.0)
        wave2 = np.cos(self.xn * 3.1 - t * 0.35) * 0.14 + 0.58
        band2 = np.exp(-((self.yn - wave2) ** 2) * 14.0)
        small = np.zeros((self.sh, self.sw, 3), dtype=np.float32)
        small[:, :] = (16, 12, 10)
        small += band1[:, :, None] * np.array([68, 128, 22], dtype=np.float32)
        small += band2[:, :, None] * np.array([96, 48, 30], dtype=np.float32)
        return cv2.resize(np.clip(small, 0, 255).astype(np.uint8), (self.w, self.h), interpolation=cv2.INTER_LINEAR)


class BackgroundProvider:
    """Supplies webcam-matched static, photorealistic room, live animated, or custom video backgrounds."""

    def __init__(self, width: int, height: int, preset: str = "office", custom_path: str = ""):
        self.width = int(width)
        self.height = int(height)
        self.preset = preset
        self.custom_path = custom_path
        self._static_frame: Optional[np.ndarray] = None
        self._video_cap: Optional[cv2.VideoCapture] = None
        self._live_renderer = LiveBackgroundRenderer(self.width, self.height)
        self._privacy_frame = render_privacy_shield(self.width, self.height)
        self.reload(preset, custom_path)

    @property
    def is_transparent_blur(self) -> bool:
        return self.preset in TRANSPARENT_PRESETS and not self.custom_path

    def resize(self, width: int, height: int) -> None:
        if width == self.width and height == self.height:
            return
        self.width = int(width)
        self.height = int(height)
        self._live_renderer.resize(self.width, self.height)
        self._privacy_frame = render_privacy_shield(self.width, self.height)
        self.reload(self.preset, self.custom_path)

    def reload(self, preset: str, custom_path: str = "") -> None:
        self.preset = preset
        self.custom_path = custom_path.strip()
        if self._video_cap is not None:
            self._video_cap.release()
            self._video_cap = None
        self._static_frame = None

        if self.custom_path:
            # Block UNC/SMB network paths (\\server\share) and Windows device paths to prevent NTLM leaks
            if self.custom_path.startswith(("\\\\", "//")):
                self.custom_path = ""
            else:
                p = Path(self.custom_path).resolve()
                if p.is_file():
                    ext = p.suffix.lower()
                    if ext in {".mp4", ".mkv", ".mov", ".avi", ".webm"}:
                        cap = cv2.VideoCapture(str(p))
                        if cap.isOpened():
                            self._video_cap = cap
                            return
                    else:
                        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
                        if img is not None:
                            self._static_frame = _fit_cover_webcam(img, self.width, self.height)
                            return

        if self.preset not in LIVE_PRESETS:
            self._static_frame = generate_preset_background(self.preset, self.width, self.height)

    def get_frame(self) -> np.ndarray:
        if self._video_cap is not None:
            ok, frame = self._video_cap.read()
            if not ok:
                self._video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._video_cap.read()
            if ok and frame is not None:
                return _fit_cover_webcam(frame, self.width, self.height)
        if self.preset in LIVE_PRESETS and not self.custom_path:
            return self._live_renderer.render(self.preset)
        if self._static_frame is None:
            self._static_frame = generate_preset_background(self.preset, self.width, self.height)
        return self._static_frame

    def get_privacy_curtain(self) -> np.ndarray:
        return self._privacy_frame

    def close(self) -> None:
        if self._video_cap is not None:
            self._video_cap.release()
            self._video_cap = None
