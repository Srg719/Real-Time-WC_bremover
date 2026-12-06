"""Fail-closed webcam capture, 3-step pre-flight calibration state machine, and virtual cam output."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import threading
import time
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

from .backgrounds import BackgroundProvider
from .calibration import CalibrationProfile, PreFlightAnalyser
from .config import CALIBRATION_DIR, MattingConfig
from .matting_engine import FrameMetrics, ZeroLeakMattingEngine


class PipelineMode(str, Enum):
    STANDBY = "STANDBY"          # Privacy shield before calibration
    WAIT_BG = "WAIT_BG"          # 3s countdown: step out of frame
    CALIB_BG = "CALIB_BG"        # Step 1: Analysing empty static background
    WAIT_USER = "WAIT_USER"      # 3s countdown: sit back in front of camera
    CALIB_FACE = "CALIB_FACE"    # Step 2: Analysing user's face & lighting
    CALIB_BODY = "CALIB_BODY"    # Step 3: Analysing body silhouette & separation
    LIVE = "LIVE"                # Live zero-leak compositing


@dataclass
class PipelineSnapshot:
    preview_bgr: np.ndarray
    mode: PipelineMode
    fps: float
    metrics: Optional[FrameMetrics]
    calib_progress: float        # 0..1 during calibration steps
    status_text: str
    virtual_cam_active: bool
    virtual_cam_device: str
    profile: Optional[CalibrationProfile]


def list_cameras(max_index: int = 5) -> List[int]:
    """Probe available webcam indices quickly using DirectShow on Windows."""
    found: List[int] = []
    backend = cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else cv2.CAP_ANY
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, backend)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                found.append(idx)
            cap.release()
    return found


class CameraPipeline:
    """Background-threaded real-time capture + matting + fail-closed virtual camera pipeline."""

    def __init__(
        self,
        config: MattingConfig,
        engine: ZeroLeakMattingEngine,
        on_snapshot: Optional[Callable[[PipelineSnapshot], None]] = None,
    ) -> None:
        self.config = config
        self.engine = engine
        self.on_snapshot = on_snapshot

        self.bg_provider = BackgroundProvider(
            config.width, config.height, config.background_preset, config.custom_background_path
        )
        self.analyser = PreFlightAnalyser()

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cap_thread: Optional[threading.Thread] = None
        self._raw_lock = threading.Lock()
        self._frame_event = threading.Event()
        self._latest_raw_frame: Optional[np.ndarray] = None
        self._latest_raw_seq: int = 0
        self._last_processed_seq: int = 0
        self._cap: Optional[cv2.VideoCapture] = None
        self._vcam = None
        self._vcam_device: str = ""

        self._mode: PipelineMode = PipelineMode.STANDBY
        self._view_mode: str = "composite"
        self._calib_count: int = 0
        self._calib_target: int = 1
        self._wait_until: float = 0.0
        self._status_text: str = "Privacy Shield Active · Click Start Auto-Calibration or Load Saved"
        self._fps_ema: float = 0.0
        self._latest_snapshot: Optional[PipelineSnapshot] = None

    @property
    def mode(self) -> PipelineMode:
        with self._lock:
            return self._mode

    def set_view_mode(self, view_mode: str) -> None:
        with self._lock:
            self._view_mode = view_mode

    def set_background(self, preset: str, custom_path: str = "", blur: Optional[float] = None) -> None:
        with self._lock:
            self.config.background_preset = preset
            self.config.custom_background_path = custom_path
            if blur is not None:
                self.config.background_blur = float(np.clip(blur, 0.0, 1.0))
            self.bg_provider.reload(preset, custom_path)

    def set_background_blur(self, strength: float) -> None:
        with self._lock:
            self.config.background_blur = float(np.clip(strength, 0.0, 1.0))

    def start_auto_calibration(self, countdown_sec: float = 3.0) -> None:
        """Run the full Background -> Face -> Body calibration automatically in one click."""
        with self._lock:
            self.analyser.reset()
            self._calib_count = 0
            self._calib_target = max(10, self.config.bg_calib_frames)
            self._wait_until = time.perf_counter() + countdown_sec
            self._mode = PipelineMode.WAIT_BG
            self._status_text = "Auto-Calibration: Step out of frame (starting in 3s)..."

    def start_calibration_stage(self, stage: PipelineMode) -> None:
        with self._lock:
            if stage == PipelineMode.CALIB_BG:
                self.analyser.reset()
                self._calib_target = max(10, self.config.bg_calib_frames)
                self._status_text = "Step 1/3: Step out of frame — analysing static background..."
            elif stage == PipelineMode.CALIB_FACE:
                self._calib_target = max(10, self.config.face_calib_frames)
                self._status_text = "Step 2/3: Look at the camera — analysing face & lighting..."
            elif stage == PipelineMode.CALIB_BODY:
                self._calib_target = max(10, self.config.body_calib_frames)
                self._status_text = "Step 3/3: Sit normally — analysing body silhouette & colour separation..."
            self._calib_count = 0
            self._mode = stage

    def go_live(self, allow_uncalibrated: bool = False) -> None:
        with self._lock:
            if self.analyser.profile is not None and self.analyser.profile.completed:
                self.engine.set_calibration(self.analyser.profile)
                self._mode = PipelineMode.LIVE
                self._status_text = "LIVE — Pre-Calibrated Zero-Leak Matting Active."
            elif allow_uncalibrated:
                self._mode = PipelineMode.LIVE
                self._status_text = "LIVE (Uncalibrated — RVM + Component Anchor only)."
            else:
                self._mode = PipelineMode.STANDBY
                self._status_text = "Calibration required before going live."

    def engage_privacy_curtain(self) -> None:
        with self._lock:
            self._mode = PipelineMode.STANDBY
            self._status_text = "Camera Shield Active · Raw room video hidden"

    def load_saved_profile(self, name: str = "default") -> Optional[CalibrationProfile]:
        prof = CalibrationProfile.load(CALIBRATION_DIR, name)
        if prof is not None:
            with self._lock:
                self.analyser.profile = prof
                self.engine.set_calibration(prof)
                self._mode = PipelineMode.LIVE
                self._status_text = f"Loaded saved room profile (Readiness {prof.overall_readiness:.0f}%) — LIVE."
        return prof

    def toggle_virtual_cam(self, enable: bool) -> Tuple[bool, str]:
        with self._lock:
            self.config.enable_virtual_cam = enable
            if not enable:
                self._close_vcam_locked()
                return False, "Off"
            return self._open_vcam_locked(self.config.width, self.config.height, self.config.fps)

    def _open_vcam_locked(self, width: int, height: int, fps: int) -> Tuple[bool, str]:
        self._close_vcam_locked()
        try:
            import pyvirtualcam

            # Prefer our built-in lightweight UnityCapture driver first; fall back to any available backend
            last_err = None
            for backend in ("unitycapture", None):
                try:
                    kwargs = {"width": width, "height": height, "fps": fps, "fmt": pyvirtualcam.PixelFormat.BGR}
                    if backend is not None:
                        kwargs["backend"] = backend
                    cam = pyvirtualcam.Camera(**kwargs)
                    self._vcam = cam
                    self._vcam_device = str(cam.device)
                    return True, self._vcam_device
                except Exception as exc:
                    last_err = exc
            return False, f"Unavailable ({last_err})"
        except Exception as exc:
            self._vcam = None
            self._vcam_device = ""
            return False, f"Unavailable ({exc})"

    def _close_vcam_locked(self) -> None:
        if self._vcam is not None:
            try:
                self._vcam.close()
            except Exception:
                pass
            self._vcam = None
            self._vcam_device = ""

    def start(self) -> bool:
        if self._thread is not None and self._thread.is_alive():
            return True
        backend = cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.config.camera_index, backend)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.config.camera_index)
        if not cap.isOpened():
            return False

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
        cap.set(cv2.CAP_PROP_FPS, self.config.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap = cap

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or self.config.width
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or self.config.height
        self.config.width = actual_w
        self.config.height = actual_h
        self.bg_provider.resize(actual_w, actual_h)

        self._stop_event.clear()
        self._latest_raw_frame = None
        self._latest_raw_seq = 0
        self._last_processed_seq = 0
        self._frame_event.clear()
        self._cap_thread = threading.Thread(target=self._capture_loop, name="MatteShieldGrabber", daemon=True)
        self._cap_thread.start()
        self._thread = threading.Thread(target=self._run_loop, name="MatteShieldPipeline", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop_event.set()
        self._frame_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap_thread is not None:
            self._cap_thread.join(timeout=2.0)
            self._cap_thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        with self._lock:
            self._close_vcam_locked()
        self.bg_provider.close()

    def _capture_loop(self) -> None:
        """Continuously drain DirectShow camera buffer so processing always gets the freshest frame."""
        while not self._stop_event.is_set():
            cap = self._cap
            if cap is None:
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.005)
                continue
            if self.config.mirror:
                frame = cv2.flip(frame, 1)
            with self._raw_lock:
                self._latest_raw_frame = frame
                self._latest_raw_seq += 1
                self._frame_event.set()

    def _draw_overlay(self, frame: np.ndarray, title: str, subtitle: str, progress: float,
                      box: Optional[Tuple[int, int, int, int]] = None) -> np.ndarray:
        vis = frame.copy()
        h, w = vis.shape[:2]
        if box is not None:
            x, y, bw, bh = box
            # Minimalist corner brackets instead of a clunky full rectangle
            c = max(12, min(bw, bh) // 5)
            col = (153, 211, 52)  # crisp emerald BGR
            for (px, py, dx, dy) in (
                (x, y, c, c),
                (x + bw, y, -c, c),
                (x, y + bh, c, -c),
                (x + bw, y + bh, -c, -c),
            ):
                cv2.line(vis, (px, py), (px + dx, py), col, 2, cv2.LINE_AA)
                cv2.line(vis, (px, py), (px, py + dy), col, 2, cv2.LINE_AA)

        # Clean OLED top strip with crisp Pillow text
        from PIL import Image, ImageDraw
        from .backgrounds import _load_ui_font

        bar_h = 56
        overlay = vis.copy()
        cv2.rectangle(overlay, (0, 0), (w, bar_h), (8, 8, 12), -1)
        cv2.addWeighted(overlay, 0.86, vis, 0.14, 0, vis)

        pil_strip = Image.fromarray(cv2.cvtColor(vis[:bar_h, :], cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_strip)
        draw.text((16, 8), title, fill=(244, 244, 248), font=_load_ui_font(14, bold=True))
        draw.text((16, 28), subtitle, fill=(148, 152, 166), font=_load_ui_font(12, bold=False))
        vis[:bar_h, :] = cv2.cvtColor(np.array(pil_strip), cv2.COLOR_RGB2BGR)

        # Hairline emerald progress bar
        bar_w = int(w * np.clip(progress, 0.0, 1.0))
        cv2.rectangle(vis, (0, bar_h - 3), (w, bar_h), (26, 26, 34), -1)
        cv2.rectangle(vis, (0, bar_h - 3), (bar_w, bar_h), (129, 185, 16), -1)
        return vis

    def _run_loop(self) -> None:
        last_t = time.perf_counter()
        while not self._stop_event.is_set():
            if self._cap is None:
                break
            if not self._frame_event.wait(timeout=0.05):
                continue
            with self._raw_lock:
                seq = self._latest_raw_seq
                frame = self._latest_raw_frame
                self._frame_event.clear()
            if frame is None or seq == self._last_processed_seq:
                continue
            self._last_processed_seq = seq

            h, w = frame.shape[:2]
            with self._lock:
                mode = self._mode
                view_mode = self._view_mode
                status_text = self._status_text
                bg_frame = self.bg_provider.get_frame()
                curtain = self.bg_provider.get_privacy_curtain()

            metrics: Optional[FrameMetrics] = None
            calib_progress = 0.0
            vcam_frame = curtain  # Fail-closed default: NEVER send raw camera during standby/calibration!

            if mode == PipelineMode.STANDBY:
                preview = curtain.copy()
                vcam_frame = curtain

            elif mode == PipelineMode.WAIT_BG:
                rem = max(0.0, self._wait_until - time.perf_counter())
                calib_progress = np.clip(1.0 - rem / 3.0, 0.0, 1.0)
                preview = self._draw_overlay(
                    frame,
                    f"STEP 1/3 · STEP OUT OF FRAME ({int(np.ceil(rem))}s)",
                    "Leave the camera view clear so Real-Time-WC_bremover can model your empty room",
                    calib_progress,
                )
                if rem <= 0.0:
                    with self._lock:
                        self._calib_count = 0
                        self._calib_target = max(10, self.config.bg_calib_frames)
                        self._mode = PipelineMode.CALIB_BG
                        self._status_text = "Step 1/3: Analysing empty room background..."

            elif mode == PipelineMode.CALIB_BG:
                count = self.analyser.add_background_frame(frame)
                calib_progress = min(1.0, count / float(self._calib_target))
                preview = self._draw_overlay(
                    frame,
                    "STEP 1/3 · ANALYSING ROOM BACKGROUND",
                    f"Hold still — building pixel-level noise & lighting model ({count}/{self._calib_target})",
                    calib_progress,
                )
                if count >= self._calib_target:
                    prof = self.analyser.finalize_background()
                    with self._lock:
                        self._wait_until = time.perf_counter() + 3.0
                        self._mode = PipelineMode.WAIT_USER
                        self._status_text = (
                            f"Background Locked ({prof.bg_stability_score:.0f}%) · "
                            "Step back in front of camera (3s)..."
                        )

            elif mode == PipelineMode.WAIT_USER:
                rem = max(0.0, self._wait_until - time.perf_counter())
                calib_progress = np.clip(1.0 - rem / 3.0, 0.0, 1.0)
                preview = self._draw_overlay(
                    frame,
                    f"STEP 2/3 · SIT IN FRONT OF CAMERA ({int(np.ceil(rem))}s)",
                    "Look naturally at your webcam for Face, Lighting & Body analysis",
                    calib_progress,
                )
                if rem <= 0.0:
                    with self._lock:
                        self._calib_count = 0
                        self._calib_target = max(10, self.config.face_calib_frames)
                        self._mode = PipelineMode.CALIB_FACE
                        self._status_text = "Step 2/3: Analysing face & lighting..."

            elif mode == PipelineMode.CALIB_FACE:
                box = self.analyser.add_face_frame(frame)
                self._calib_count += 1
                calib_progress = min(1.0, self._calib_count / float(self._calib_target))
                preview = self._draw_overlay(
                    frame,
                    "STEP 2/3 · ANALYSING FACE & LIGHTING",
                    f"Look naturally at webcam ({self._calib_count}/{self._calib_target})",
                    calib_progress,
                    box=box,
                )
                if self._calib_count >= self._calib_target:
                    prof = self.analyser.finalize_face((h, w))
                    with self._lock:
                        self._calib_count = 0
                        self._calib_target = max(10, self.config.body_calib_frames)
                        self._mode = PipelineMode.CALIB_BODY
                        self._status_text = (
                            f"Face Locked ({prof.face_lighting_score:.0f}%) · "
                            "Step 3/3: Analysing body & colour separation..."
                        )

            elif mode == PipelineMode.CALIB_BODY:
                _, raw_pha, _ = self.engine.infer_raw_rvm(frame)
                self.analyser.add_body_frame(frame, raw_pha)
                self._calib_count += 1
                calib_progress = min(1.0, self._calib_count / float(self._calib_target))
                vis = frame.copy()
                mask_u8 = (raw_pha > 0.5).astype(np.uint8) * 255
                contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(vis, contours, -1, (153, 211, 52), 2, cv2.LINE_AA)
                preview = self._draw_overlay(
                    vis,
                    "STEP 3/3 · ANALYSING BODY & SEPARATION",
                    f"Mapping upper-body silhouette ({self._calib_count}/{self._calib_target})",
                    calib_progress,
                )
                if self._calib_count >= self._calib_target:
                    prof = self.analyser.finalize_body((h, w))
                    prof.save(CALIBRATION_DIR, "default")
                    self.engine.set_calibration(prof)
                    with self._lock:
                        self._mode = PipelineMode.LIVE
                        self._status_text = (
                            f"LIVE · Calibrated (Readiness {prof.overall_readiness:.0f}%, "
                            f"Separation {prof.separation_score:.0f}%)"
                        )

            else:  # PipelineMode.LIVE
                comp, _, metrics = self.engine.process_frame(
                    frame, bg_frame, privacy_curtain=curtain, view_mode=view_mode
                )
                preview = comp
                # Virtual cam always gets the clean composite (only re-render if VCam is active & view != composite)
                if view_mode == "composite" or self._vcam is None:
                    vcam_frame = comp
                else:
                    clean_comp, _, _ = self.engine.process_frame(
                        frame, bg_frame, privacy_curtain=curtain, view_mode="composite"
                    )
                    vcam_frame = clean_comp

            # Push to virtual camera if active
            with self._lock:
                vcam = self._vcam
                vcam_dev = self._vcam_device
            if vcam is not None:
                try:
                    if vcam_frame.shape[1] != vcam.width or vcam_frame.shape[0] != vcam.height:
                        vcam_out = cv2.resize(vcam_frame, (vcam.width, vcam.height), interpolation=cv2.INTER_AREA)
                    else:
                        vcam_out = vcam_frame
                    vcam.send(vcam_out)
                except Exception:
                    pass

            now = time.perf_counter()
            dt = max(1e-4, now - last_t)
            last_t = now
            inst_fps = 1.0 / dt
            self._fps_ema = inst_fps if self._fps_ema == 0.0 else (0.85 * self._fps_ema + 0.15 * inst_fps)

            snap = PipelineSnapshot(
                preview_bgr=preview,
                mode=self.mode,
                fps=round(self._fps_ema, 1),
                metrics=metrics,
                calib_progress=calib_progress,
                status_text=self._status_text,
                virtual_cam_active=vcam is not None,
                virtual_cam_device=vcam_dev,
                profile=self.analyser.profile,
            )
            self._latest_snapshot = snap
            if self.on_snapshot is not None:
                self.on_snapshot(snap)
