"""Unit tests for the 3-step Pre-Flight Background / Face / Body Analyser."""

from pathlib import Path
import numpy as np

from matte_shield.calibration import CalibrationProfile, PreFlightAnalyser


def test_background_calibration_and_persistence(tmp_path: Path) -> None:
    analyser = PreFlightAnalyser()
    rng = np.random.default_rng(7)
    base = np.full((120, 160, 3), (110, 120, 130), dtype=np.float32)

    for _ in range(10):
        noisy = np.clip(base + rng.normal(0, 1.5, base.shape), 0, 255).astype(np.uint8)
        analyser.add_background_frame(noisy)

    prof = analyser.finalize_background()
    assert prof.has_background_model
    assert prof.bg_lab.shape == (120, 160, 3)
    assert prof.bg_sigma.shape == (120, 160)
    assert prof.bg_stability_score > 80.0

    # Body finalization with synthetic central foreground mask
    mask = np.zeros((120, 160), dtype=np.float32)
    mask[30:120, 50:110] = 1.0
    user_frame = base.astype(np.uint8).copy()
    user_frame[30:120, 50:110] = (30, 40, 180)  # contrasting clothing colour
    analyser.add_body_frame(user_frame, mask)
    prof = analyser.finalize_body((120, 160))

    assert prof.completed is True
    assert prof.body_bbox == (50, 30, 60, 90)
    assert prof.separation_score > 60.0

    # Save & reload roundtrip
    prof.save(tmp_path, "room_test")
    loaded = CalibrationProfile.load(tmp_path, "room_test")
    assert loaded is not None
    assert loaded.completed is True
    assert loaded.body_bbox == prof.body_bbox
    assert loaded.has_background_model
