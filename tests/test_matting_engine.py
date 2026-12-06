"""Unit tests for Zero-Leak Hybrid Matting Engine & Fail-Closed Privacy Curtain."""

import numpy as np

from matte_shield.backgrounds import BackgroundProvider, PRESET_LABELS, generate_preset_background
from matte_shield.calibration import PreFlightAnalyser
from matte_shield.cli import build_parser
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


def test_blur_transparent_preset_and_halo_free_blur() -> None:
    assert "blur_transparent" in PRESET_LABELS
    provider = BackgroundProvider(320, 240, preset="blur_transparent")
    assert provider.is_transparent_blur is True
    provider.close()

    h, w = 240, 320
    cfg = MattingConfig(width=w, height=h, provider_preference="cpu", background_preset="blur_transparent")
    engine = ZeroLeakMattingEngine(cfg, provider="CPUExecutionProvider")

    # High-frequency checkerboard background + bright red foreground box
    orig_f = np.zeros((h, w, 3), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    checker = (((xx // 12) + (yy // 12)) % 2).astype(np.float32)
    orig_f[:, :, 0] = 40.0 + checker * 140.0
    orig_f[:, :, 1] = 30.0 + checker * 30.0
    orig_f[:, :, 2] = 20.0
    orig_f[70:190, 110:210] = (0.0, 0.0, 255.0)

    alpha = np.zeros((h, w), dtype=np.float32)
    alpha[70:190, 110:210] = 1.0

    # 0% blur -> exact transparent pass-through
    out0 = engine._build_blur_transparent_bg(orig_f, alpha, blur_strength=0.0)
    assert np.allclose(out0, orig_f)

    # Increasing blur monotonically smooths background contrast
    out_mid = engine._build_blur_transparent_bg(orig_f, alpha, blur_strength=0.35)
    out_hi = engine._build_blur_transparent_bg(orig_f, alpha, blur_strength=0.90)
    bg_region = (yy < 50)
    assert out_hi[bg_region].std() < out_mid[bg_region].std() < out0[bg_region].std()

    # Halo-free check: bright red foreground must NOT bleed into adjacent background ring
    ring = (yy >= 62) & (yy <= 69) & (xx >= 110) & (xx <= 210)
    assert float(out_hi[ring, 2].mean()) < 25.0


def test_opaque_background_blur_slider() -> None:
    h, w = 120, 160
    yy, xx = np.mgrid[0:h, 0:w]
    frame = np.zeros((h, w, 3), dtype=np.float32)
    frame[:, :, 1] = (((xx // 8) + (yy // 8)) % 2).astype(np.float32) * 200.0

    b0 = ZeroLeakMattingEngine._blur_frame_fast(frame, 0.0)
    assert np.array_equal(b0, frame)

    b_low = ZeroLeakMattingEngine._blur_frame_fast(frame, 0.30)
    b_high = ZeroLeakMattingEngine._blur_frame_fast(frame, 0.80)
    grad0 = float(np.mean(np.abs(np.diff(b0[:, :, 1], axis=1))))
    grad_low = float(np.mean(np.abs(np.diff(b_low[:, :, 1], axis=1))))
    grad_high = float(np.mean(np.abs(np.diff(b_high[:, :, 1], axis=1))))
    assert grad_high < grad_low < grad0


def test_cli_blur_transparent_args() -> None:
    parser = build_parser()
    args = parser.parse_args(["video", "in.mp4", "out.mp4", "--preset", "blur_transparent", "--blur", "0.75"])
    assert args.preset == "blur_transparent"
    assert args.blur == 0.75

