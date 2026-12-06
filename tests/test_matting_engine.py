"""Unit tests for Zero-Leak Hybrid Matting Engine & Fail-Closed Privacy Curtain."""

import numpy as np

from matte_shield.backgrounds import generate_preset_background
from matte_shield.calibration import PreFlightAnalyser
from matte_shield.config import MattingConfig
from matte_shield.matting_engine import ZeroLeakMattingEngine, fast_guided_filter


def test_fast_guided_filter_preserves_sharp_edge() -> None:
    guide = np.zeros((64, 64), dtype=np.float32)
    guide[:, 32:] = 1.0
    alpha = guide.copy()
    refined = fast_guided_filter(guide, alpha, radius=3, eps=1e-3)
    assert refined[:, :26].mean() < 0.02
    assert refined[:, 38:].mean() > 0.98


def test_zero_leak_static_bg_suppression_and_component_anchor() -> None:
    h, w = 240, 320
    rng = np.random.default_rng(123)
    room = np.full((h, w, 3), (120, 130, 140), dtype=np.uint8)

    analyser = PreFlightAnalyser()
    for _ in range(8):
        noisy = np.clip(room.astype(np.float32) + rng.normal(0, 1.5, room.shape), 0, 255).astype(np.uint8)
        analyser.add_background_frame(noisy)
    prof = analyser.finalize_background()
    prof.face_bbox = (120, 60, 80, 80)
    prof.completed = True

    cfg = MattingConfig(width=w, height=h, provider_preference="cpu", empty_frame_grace=1)
    engine = ZeroLeakMattingEngine(cfg, provider="CPUExecutionProvider")
    engine.set_calibration(prof)

    # Synthetic raw alpha containing BOTH main center person AND a stray corner background leak
    fake_raw = np.zeros((h, w), dtype=np.float32)
    fake_raw[50:220, 100:220] = 0.95  # center subject
    fake_raw[10:45, 10:45] = 0.85     # stray background object leak in top-left corner

    anchored = engine._apply_component_anchor(fake_raw)
    assert anchored[10:45, 10:45].max() == 0.0, "Stray corner background blob must be completely removed"
    assert anchored[100:180, 130:190].mean() > 0.9, "Primary anchored subject must be preserved"

    # Full end-to-end process on empty room must engage fail-closed curtain (0% leak)
    bg = generate_preset_background("studio_dark", w, h)
    curtain = generate_preset_background("privacy_shield", w, h)
    out, alpha, metrics = engine.process_frame(room, bg, privacy_curtain=curtain)
    assert out.shape == (h, w, 3)
    assert float(np.mean(alpha > 0.08)) == 0.0
    assert metrics.privacy_curtain_active is True


def test_single_person_guard_hides_second_human() -> None:
    h, w = 240, 320
    cfg = MattingConfig(width=w, height=h, provider_preference="cpu", single_person_only=True)
    engine = ZeroLeakMattingEngine(cfg, provider="CPUExecutionProvider")
    # Primary seated human centered in frame
    engine._primary_face = (130.0, 60.0, 60.0, 70.0)
    # Second human detected standing off to the right background
    engine._secondary_faces = [(250, 50, 42, 48)]
    engine._secondary_hold = 10
    engine._frame_counter = 2  # skip live detector overwrite

    pha = np.zeros((h, w), dtype=np.float32)
    pha[50:235, 110:210] = 1.0  # front seated human
    pha[40:235, 235:305] = 1.0  # second person in background

    dummy_bgr = np.zeros((h, w, 3), dtype=np.uint8)
    filtered, blocked = engine._apply_single_person_guard(dummy_bgr, pha)
    assert blocked is True
    assert filtered[70:200, 130:190].mean() > 0.90, "Primary seated human must remain intact"
    assert filtered[50:220, 245:300].mean() < 0.05, "Second human in background must be hidden"

