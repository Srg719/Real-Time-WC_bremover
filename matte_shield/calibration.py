"""3-Step Pre-Flight Analyser: Background -> Face -> Body calibration before going live.

By analysing the static background, the user's face, and the user's upper-body silhouette
before unlocking the live stream, MatteShield eliminates static background leaks,
detects poor lighting or clothing-to-wall colour collisions, and anchors foreground
matting to the real human subject.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple
import json

import cv2
import numpy as np

from .config import MODELS_DIR, YUNET_MODEL_PATH, YUNET_MODEL_URL


@dataclass
class CalibrationProfile:
    """Stores statistical models of Background, Face, and Body from pre-flight analysis."""

    width: int
    height: int

    # Step 1: Background model
    bg_bgr: Optional[np.ndarray] = None        # (H, W, 3) uint8 median reference
    bg_lab: Optional[np.ndarray] = None        # (H, W, 3) float32 CIE Lab median
    bg_sigma: Optional[np.ndarray] = None      # (H, W) float32 per-pixel noise std in Lab
    bg_luminance: float = 0.0
    bg_stability_score: float = 0.0            # 0..100

    # Step 2: Face model
    face_bbox: Optional[Tuple[int, int, int, int]] = None  # (x, y, w, h)
    face_detected_ratio: float = 0.0           # 0..1
    skin_lab_mean: Optional[Tuple[float, float, float]] = None
    face_lighting_score: float = 0.0           # 0..100

    # Step 3: Body & separation model
    body_bbox: Optional[Tuple[int, int, int, int]] = None  # (x, y, w, h)
    body_coverage_ratio: float = 0.0           # fraction of frame occupied by user
    clothing_lab_mean: Optional[Tuple[float, float, float]] = None
    separation_score: float = 0.0              # 0..100 (higher = cleaner colour separation from BG)

    warnings: List[str] = field(default_factory=list)
    completed: bool = False

    @property
    def has_background_model(self) -> bool:
        return self.bg_lab is not None and self.bg_sigma is not None

    @property
    def overall_readiness(self) -> float:
        parts = []
        if self.has_background_model:
            parts.append(self.bg_stability_score)
        if self.face_bbox is not None:
            parts.append(self.face_lighting_score)
        if self.body_bbox is not None:
            parts.append(self.separation_score)
        return round(float(np.mean(parts)), 1) if parts else 0.0

    def summary_lines(self) -> List[str]:
        lines = []
        if self.has_background_model:
            lines.append(
                f"1. Background: Locked ({self.width}x{self.height}, "
                f"Luminance {self.bg_luminance:.0f}/255, Stability {self.bg_stability_score:.0f}%)"
            )
        else:
            lines.append("1. Background: Not calibrated")

        if self.face_bbox is not None:
            fx, fy, fw, fh = self.face_bbox
            lines.append(
                f"2. Face: Locked ({fw}x{fh}px, Lock {self.face_detected_ratio * 100:.0f}%, "
                f"Lighting {self.face_lighting_score:.0f}%)"
            )
        else:
            lines.append("2. Face: Not detected (fallback to body anchor)")

        if self.body_bbox is not None:
            lines.append(
                f"3. Body: Locked (Coverage {self.body_coverage_ratio * 100:.1f}%, "
                f"BG Separation {self.separation_score:.0f}%)"
            )
        else:
            lines.append("3. Body: Not calibrated")

        for w in self.warnings:
            lines.append(f"   [!] {w}")
        return lines

    def save(self, directory: Path, name: str = "default") -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        npz_path = directory / f"{name}.npz"
        meta_path = directory / f"{name}.json"

        arrays = {}
        if self.bg_bgr is not None:
            arrays["bg_bgr"] = self.bg_bgr
        if self.bg_lab is not None:
            arrays["bg_lab"] = self.bg_lab
        if self.bg_sigma is not None:
            arrays["bg_sigma"] = self.bg_sigma
        np.savez_compressed(npz_path, **arrays)

        meta = {
            "width": self.width,
            "height": self.height,
            "bg_luminance": self.bg_luminance,
            "bg_stability_score": self.bg_stability_score,
            "face_bbox": list(self.face_bbox) if self.face_bbox else None,
            "face_detected_ratio": self.face_detected_ratio,
            "skin_lab_mean": list(self.skin_lab_mean) if self.skin_lab_mean else None,
            "face_lighting_score": self.face_lighting_score,
            "body_bbox": list(self.body_bbox) if self.body_bbox else None,
            "body_coverage_ratio": self.body_coverage_ratio,
            "clothing_lab_mean": list(self.clothing_lab_mean) if self.clothing_lab_mean else None,
            "separation_score": self.separation_score,
            "warnings": self.warnings,
            "completed": self.completed,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta_path

    @classmethod
    def load(cls, directory: Path, name: str = "default") -> Optional["CalibrationProfile"]:
        npz_path = directory / f"{name}.npz"
        meta_path = directory / f"{name}.json"
        if not npz_path.is_file() or not meta_path.is_file():
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            # Explicit allow_pickle=False prevents CWE-502 deserialization RCE
            with np.load(npz_path, allow_pickle=False) as data:
                bg_bgr = data["bg_bgr"].copy() if "bg_bgr" in data else None
                bg_lab = data["bg_lab"].copy() if "bg_lab" in data else None
                bg_sigma = data["bg_sigma"].copy() if "bg_sigma" in data else None
            return cls(
                width=int(meta["width"]),
                height=int(meta["height"]),
                bg_bgr=bg_bgr,
                bg_lab=bg_lab,
                bg_sigma=bg_sigma,
                bg_luminance=float(meta.get("bg_luminance", 0.0)),
                bg_stability_score=float(meta.get("bg_stability_score", 0.0)),
                face_bbox=tuple(meta["face_bbox"]) if meta.get("face_bbox") else None,
                face_detected_ratio=float(meta.get("face_detected_ratio", 0.0)),
                skin_lab_mean=tuple(meta["skin_lab_mean"]) if meta.get("skin_lab_mean") else None,
                face_lighting_score=float(meta.get("face_lighting_score", 0.0)),
                body_bbox=tuple(meta["body_bbox"]) if meta.get("body_bbox") else None,
                body_coverage_ratio=float(meta.get("body_coverage_ratio", 0.0)),
                clothing_lab_mean=tuple(meta["clothing_lab_mean"]) if meta.get("clothing_lab_mean") else None,
                separation_score=float(meta.get("separation_score", 0.0)),
                warnings=list(meta.get("warnings", [])),
                completed=bool(meta.get("completed", False)),
            )
        except Exception:
            return None


class FaceDetector:
    """Lightweight neural face detector (OpenCV YuNet ~230 KB, OpenCV 4/5 compatible) with offline fallback."""

    def __init__(self, allow_download: bool = False) -> None:
        self._yunet = None
        self._cascade = None

        # 1. Preferred: OpenCV FaceDetectorYN (YuNet ONNX, ~230 KB, works on OpenCV 4.8+ and 5.x)
        if hasattr(cv2, "FaceDetectorYN"):
            model_path = YUNET_MODEL_PATH
            if not model_path.is_file() and allow_download:
                try:
                    import urllib.request

                    MODELS_DIR.mkdir(parents=True, exist_ok=True)
                    tmp = model_path.with_suffix(".onnx.part")
                    urllib.request.urlretrieve(YUNET_MODEL_URL, tmp)
                    tmp.replace(model_path)
                except Exception:
                    pass
            if model_path.is_file() and model_path.stat().st_size > 50_000:
                try:
                    self._yunet = cv2.FaceDetectorYN.create(
                        str(model_path), "", (320, 240), score_threshold=0.65, nms_threshold=0.3, top_k=5
                    )
                except Exception:
                    self._yunet = None

        # 2. Fallback for OpenCV 4.x installations without YuNet model
        if self._yunet is None and hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            if cascade_path.is_file():
                self._cascade = cv2.CascadeClassifier(str(cascade_path))

    def detect_all(self, bgr: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Return all detected faces (x, y, w, h) sorted largest-first (closest to camera first)."""
        h, w = bgr.shape[:2]
        scale = 320.0 / float(max(w, 1))
        sw, sh = 320, max(1, int(round(h * scale)))
        small = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        inv = 1.0 / scale

        if self._yunet is not None:
            self._yunet.setInputSize((sw, sh))
            _, faces = self._yunet.detect(small)
            if faces is None or len(faces) == 0:
                return []
            boxes = []
            for r in faces:
                fx, fy, fw, fh = float(r[0]), float(r[1]), float(r[2]), float(r[3])
                boxes.append((
                    max(0, int(round(fx * inv))),
                    max(0, int(round(fy * inv))),
                    max(1, int(round(fw * inv))),
                    max(1, int(round(fh * inv))),
                ))
            boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
            return boxes

        if self._cascade is not None and not self._cascade.empty():
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            faces = self._cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(36, 36))
            boxes = [
                (int(round(fx * inv)), int(round(fy * inv)), int(round(fw * inv)), int(round(fh * inv)))
                for (fx, fy, fw, fh) in faces
            ]
            boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
            return boxes

        # 3. Offline YCrCb skin-cluster fallback (upper-center region)
        ycrcb = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
        skin = cv2.inRange(ycrcb, (60, 133, 77), (245, 173, 127))
        skin[int(sh * 0.72):, :] = 0
        num, _, stats, _ = cv2.connectedComponentsWithStats(skin, connectivity=8)
        best_box = None
        best_area = int(sw * sh * 0.015)
        for lbl in range(1, num):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area > best_area:
                best_area = area
                x, y, bw, bh = (
                    stats[lbl, cv2.CC_STAT_LEFT],
                    stats[lbl, cv2.CC_STAT_TOP],
                    stats[lbl, cv2.CC_STAT_WIDTH],
                    stats[lbl, cv2.CC_STAT_HEIGHT],
                )
                best_box = (
                    int(round(x * inv)),
                    int(round(y * inv)),
                    int(round(bw * inv)),
                    int(round(bh * inv)),
                )
        return [best_box] if best_box is not None else []

    def detect_primary(self, bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """Return largest face (x, y, w, h) in original image coordinates, or None."""
        boxes = self.detect_all(bgr)
        return boxes[0] if boxes else None


def bgr_to_lab_f32(bgr: np.ndarray) -> np.ndarray:
    """Convert uint8 BGR image to float32 CIE Lab (OpenCV 0..255 scale)."""
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)


class PreFlightAnalyser:
    """Stateful 3-stage pre-flight analyser: Background -> Face -> Body."""

    def __init__(self) -> None:
        self.face_detector = FaceDetector()
        self._bg_frames: List[np.ndarray] = []
        self._face_boxes: List[Tuple[int, int, int, int]] = []
        self._face_skin_samples: List[np.ndarray] = []
        self._face_frames_seen: int = 0
        self._body_masks: List[np.ndarray] = []
        self._body_lab_samples: List[np.ndarray] = []
        self.profile: Optional[CalibrationProfile] = None

    def reset(self) -> None:
        self._bg_frames.clear()
        self._face_boxes.clear()
        self._face_skin_samples.clear()
        self._face_frames_seen = 0
        self._body_masks.clear()
        self._body_lab_samples.clear()
        self.profile = None

    # ---- Stage 1: Background Analysis ----
    def add_background_frame(self, bgr: np.ndarray) -> int:
        self._bg_frames.append(bgr.copy())
        return len(self._bg_frames)

    def finalize_background(self) -> CalibrationProfile:
        if not self._bg_frames:
            raise ValueError("No background frames captured.")
        h, w = self._bg_frames[0].shape[:2]
        stack_bgr = np.stack(self._bg_frames, axis=0)  # (N, H, W, 3)
        median_bgr = np.median(stack_bgr, axis=0).astype(np.uint8)
        median_lab = bgr_to_lab_f32(median_bgr)

        # Compute per-pixel Lab noise std across frames (subsampled if >20 frames for speed)
        sample_idx = np.linspace(0, len(self._bg_frames) - 1, min(len(self._bg_frames), 18), dtype=int)
        lab_stack = np.stack([bgr_to_lab_f32(self._bg_frames[i]) for i in sample_idx], axis=0)
        diffs = np.linalg.norm(lab_stack - median_lab[None, :, :, :], axis=3)  # (K, H, W)
        sigma = np.std(diffs, axis=0).astype(np.float32)
        sigma = np.clip(sigma, 1.2, 25.0)  # floor avoids divide-by-zero on static pixels

        mean_l = float(np.mean(median_lab[:, :, 0]))
        mean_sigma = float(np.mean(sigma))
        stability = float(np.clip(100.0 - (mean_sigma - 1.5) * 9.0, 20.0, 100.0))

        warnings: List[str] = []
        if mean_l < 55.0:
            warnings.append("Room lighting is quite dim — turn on a front light for cleaner hair edges.")
        elif mean_l > 220.0:
            warnings.append("Background is overexposed — reduce direct light behind you.")
        if mean_sigma > 6.5:
            warnings.append("Background motion or heavy camera flicker detected during capture.")

        self.profile = CalibrationProfile(
            width=w,
            height=h,
            bg_bgr=median_bgr,
            bg_lab=median_lab,
            bg_sigma=sigma,
            bg_luminance=round(mean_l, 1),
            bg_stability_score=round(stability, 1),
            warnings=warnings,
            completed=False,
        )
        self._bg_frames.clear()
        return self.profile

    # ---- Stage 2: Face Analysis ----
    def add_face_frame(self, bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        self._face_frames_seen += 1
        box = self.face_detector.detect_primary(bgr)
        if box is not None:
            self._face_boxes.append(box)
            fx, fy, fw, fh = box
            # Inner 50% crop approximates cheek/forehead skin tone
            x1 = max(0, fx + fw // 4)
            y1 = max(0, fy + fh // 4)
            x2 = min(bgr.shape[1], fx + (3 * fw) // 4)
            y2 = min(bgr.shape[0], fy + (3 * fh) // 4)
            if x2 > x1 and y2 > y1:
                lab_patch = bgr_to_lab_f32(bgr[y1:y2, x1:x2])
                self._face_skin_samples.append(np.mean(lab_patch.reshape(-1, 3), axis=0))
        return box

    def finalize_face(self, frame_shape: Tuple[int, int]) -> CalibrationProfile:
        h, w = frame_shape
        if self.profile is None:
            self.profile = CalibrationProfile(width=w, height=h)

        if self._face_boxes:
            arr = np.array(self._face_boxes, dtype=np.float32)
            med = np.median(arr, axis=0)
            self.profile.face_bbox = (int(med[0]), int(med[1]), int(med[2]), int(med[3]))
            self.profile.face_detected_ratio = round(
                len(self._face_boxes) / float(max(1, self._face_frames_seen)), 3
            )
            if self._face_skin_samples:
                skin_mean = np.mean(np.stack(self._face_skin_samples, axis=0), axis=0)
                self.profile.skin_lab_mean = (
                    round(float(skin_mean[0]), 1),
                    round(float(skin_mean[1]), 1),
                    round(float(skin_mean[2]), 1),
                )
                # Ideal face L* is roughly 110..195 in OpenCV Lab
                l_val = float(skin_mean[0])
                dist_ideal = max(0.0, 110.0 - l_val, l_val - 200.0)
                self.profile.face_lighting_score = round(float(np.clip(100.0 - dist_ideal * 1.1, 25.0, 100.0)), 1)
                if l_val < 85.0:
                    self.profile.warnings.append("Face is underlit (backlit?) — face a light source for best edges.")
        else:
            self.profile.warnings.append("Face was not clearly detected — using full-body RVM anchor.")
            self.profile.face_lighting_score = 60.0

        self._face_boxes.clear()
        self._face_skin_samples.clear()
        self._face_frames_seen = 0
        return self.profile

    # ---- Stage 3: Body & Separation Analysis ----
    def add_body_frame(self, bgr: np.ndarray, alpha_matte: np.ndarray) -> None:
        mask = (alpha_matte > 0.5).astype(np.uint8)
        self._body_masks.append(mask)
        if np.any(mask):
            lab = bgr_to_lab_f32(bgr)
            # Sample lower-half of subject mask (clothing / shoulders)
            ys, xs = np.where(mask > 0)
            y_mid = int(np.median(ys))
            torso_mask = (mask > 0)
            torso_mask[:y_mid, :] = False
            pts = lab[torso_mask] if np.any(torso_mask) else lab[mask > 0]
            if len(pts) > 0:
                self._body_lab_samples.append(np.mean(pts, axis=0))

    def finalize_body(self, frame_shape: Tuple[int, int]) -> CalibrationProfile:
        h, w = frame_shape
        if self.profile is None:
            self.profile = CalibrationProfile(width=w, height=h)

        if self._body_masks:
            avg_mask = np.mean(np.stack(self._body_masks, axis=0), axis=0)
            union_mask = (avg_mask > 0.35).astype(np.uint8)
            self.profile.body_coverage_ratio = round(float(np.mean(union_mask)), 4)

            ys, xs = np.where(union_mask > 0)
            if len(xs) > 0:
                x0, x1 = int(xs.min()), int(xs.max())
                y0, y1 = int(ys.min()), int(ys.max())
                self.profile.body_bbox = (x0, y0, x1 - x0 + 1, y1 - y0 + 1)

            if self._body_lab_samples:
                cloth_mean = np.mean(np.stack(self._body_lab_samples, axis=0), axis=0)
                self.profile.clothing_lab_mean = (
                    round(float(cloth_mean[0]), 1),
                    round(float(cloth_mean[1]), 1),
                    round(float(cloth_mean[2]), 1),
                )
                if self.profile.bg_lab is not None:
                    bg_mean = np.mean(self.profile.bg_lab.reshape(-1, 3), axis=0)
                    color_dist = float(np.linalg.norm(cloth_mean - bg_mean))
                    # Distance 15 = low contrast, 55+ = great separation
                    sep = float(np.clip((color_dist - 10.0) / 45.0 * 100.0, 15.0, 100.0))
                    self.profile.separation_score = round(sep, 1)
                    if color_dist < 22.0:
                        self.profile.warnings.append(
                            "Clothing colour is very close to the wall behind you — Zero-Leak mode tightened."
                        )
                else:
                    self.profile.separation_score = 78.0
        else:
            self.profile.warnings.append("No body silhouette captured during Stage 3.")

        self.profile.completed = True
        self._body_masks.clear()
        self._body_lab_samples.clear()
        return self.profile
