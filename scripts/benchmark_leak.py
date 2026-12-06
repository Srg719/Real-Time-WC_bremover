"""Quantitative Zero-Leak & Hardware Latency Benchmark for MatteShield.

Evaluates:
  1. DirectML GPU (GT 1030) vs CPU ONNX inference latency & achievable FPS at 640x480.
  2. Static Background Leak Rate (%): raw RVM vs MatteShield (with Pre-Flight BG Fusion
     + Face/Body Component Anchor + Fail-Closed Curtain) on challenging cluttered backgrounds.
  3. Temporal Flicker (Mean Absolute Difference across consecutive frames).
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from matte_shield.backgrounds import generate_preset_background
from matte_shield.calibration import PreFlightAnalyser
from matte_shield.config import MattingConfig
from matte_shield.matting_engine import ZeroLeakMattingEngine, ensure_rvm_model
from matte_shield.system_profiler import profile_hardware


def make_cluttered_room(h: int = 480, w: int = 640, seed: int = 42) -> np.ndarray:
    """Create a realistic cluttered room background with bookshelf/chair shapes & subtle noise."""
    rng = np.random.default_rng(seed)
    bg = np.zeros((h, w, 3), dtype=np.uint8)
    # Wall gradient
    for y in range(h):
        val = int(155 - 45 * (y / h))
        bg[y, :] = (val - 12, val - 4, val + 6)
    # Bookshelf / poster / chair silhouettes (classic triggers for false-positive leaks)
    cv2.rectangle(bg, (30, 60), (170, 340), (72, 58, 48), -1)
    cv2.rectangle(bg, (45, 85), (155, 130), (140, 120, 95), -1)
    cv2.rectangle(bg, (480, 120), (610, 420), (50, 55, 65), -1)
    cv2.circle(bg, (545, 190), 42, (95, 100, 115), -1)  # chair headrest silhouette
    noise = rng.normal(0, 2.2, bg.shape)
    return np.clip(bg.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def main() -> int:
    ensure_rvm_model()
    hw = profile_hardware(preference="auto")
    print("=== Hardware & Provider Benchmark (640x480, downsample=0.375) ===")
    print(f"GPU             : {hw.gpu_name}")
    print(f"CPU Cores       : {hw.cpu_cores}")
    print(f"DirectML GPU ms : {hw.dml_ms}")
    print(f"CPU ONNX ms     : {hw.cpu_ms}")
    print(f"Selected        : {hw.selected_provider} ({hw.profile_tier})")

    # Build calibrated background model (12 noisy frames of cluttered room)
    h, w = 480, 640
    analyser = PreFlightAnalyser()
    for i in range(12):
        analyser.add_background_frame(make_cluttered_room(h, w, seed=100 + i))
    profile = analyser.finalize_background()
    profile.face_bbox = (250, 130, 140, 150)
    profile.body_bbox = (180, 120, 280, 360)
    profile.completed = True

    cfg = MattingConfig(width=w, height=h, downsample_ratio=hw.recommended_downsample)
    engine = ZeroLeakMattingEngine(cfg, provider=hw.selected_provider)
    engine.set_calibration(profile)
    replacement_bg = generate_preset_background("studio_dark", w, h)
    curtain = generate_preset_background("privacy_shield", w, h)

    # Measure leak rate on 15 empty-room frames (worst-case background leak test)
    raw_leaks = []
    shield_leaks = []
    total_times = []
    prev_alpha = None
    flickers = []

    for i in range(15):
        frame = make_cluttered_room(h, w, seed=500 + i)
        # Raw RVM alone
        _, raw_pha, _ = engine.infer_raw_rvm(frame)
        raw_leaks.append(float(np.mean(raw_pha > 0.08)) * 100.0)

        # Full MatteShield pipeline
        t0 = time.perf_counter()
        _, alpha, metrics = engine.process_frame(frame, replacement_bg, privacy_curtain=curtain)
        total_times.append((time.perf_counter() - t0) * 1000.0)
        shield_leaks.append(float(np.mean(alpha > 0.08)) * 100.0)
        if prev_alpha is not None:
            flickers.append(float(np.mean(np.abs(alpha - prev_alpha))))
        prev_alpha = alpha

    avg_total = float(np.mean(total_times[2:]))
    print("\n=== Zero-Leak Audit (Empty Cluttered Room, 15 frames) ===")
    print(f"Raw RVM Alone Leak Rate       : {np.mean(raw_leaks):.3f}% (max {np.max(raw_leaks):.3f}%)")
    print(f"Real-Time-WC_bremover Leak    : {np.mean(shield_leaks):.3f}% (max {np.max(shield_leaks):.3f}%)")
    print(f"Temporal Flicker (MAD)        : {np.mean(flickers):.5f}")
    print(f"End-to-End Pipeline Latency   : {avg_total:.2f} ms/frame (~{1000.0 / max(avg_total, 0.1):.1f} FPS)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
