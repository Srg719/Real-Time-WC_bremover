"""Adaptive hardware profiler: detects GT 1030 / DirectML GPU vs CPU & picks optimal settings."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import onnxruntime as ort

from .config import HardwareProfile, RVM_MODEL_PATH


def detect_gpu_name() -> str:
    """Query local GPU name quickly via nvidia-smi or WMIC on Windows."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            text=True,
        ).strip()
        if out:
            return out.splitlines()[0].strip()
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["wmic", "path", "win32_VideoController", "get", "name"],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            text=True,
        )
        lines = [ln.strip() for ln in out.splitlines() if ln.strip() and ln.strip().lower() != "name"]
        if lines:
            return lines[0]
    except Exception:
        pass
    return "CPU Only / Unknown GPU"


def _benchmark_provider(model_path: Path, provider: str, height: int = 480, width: int = 640,
                        downsample_ratio: float = 0.375, iters: int = 5) -> Optional[float]:
    """Run a tiny warmup + timed loop for an ONNX Runtime execution provider. Returns avg ms."""
    try:
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if provider == "CPUExecutionProvider":
            sess_opts.intra_op_num_threads = max(1, (os.cpu_count() or 4))
            sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        else:
            # DirectML requires sequential execution & disabled mem pattern for dynamic recurrent shapes
            sess_opts.enable_mem_pattern = False
            sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        sess = ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=[provider])
        src = np.random.rand(1, 3, height, width).astype(np.float32)
        rec = [np.zeros([1, 1, 1, 1], dtype=np.float32)] * 4
        dsr = np.array([downsample_ratio], dtype=np.float32)

        # Warmup (initializes DirectML shaders / recurrent shapes)
        for _ in range(2):
            _, _, *rec = sess.run(
                None,
                {"src": src, "r1i": rec[0], "r2i": rec[1], "r3i": rec[2], "r4i": rec[3], "downsample_ratio": dsr},
            )

        t0 = time.perf_counter()
        for _ in range(iters):
            _, _, *rec = sess.run(
                None,
                {"src": src, "r1i": rec[0], "r2i": rec[1], "r3i": rec[2], "r4i": rec[3], "downsample_ratio": dsr},
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / iters
        return round(elapsed_ms, 2)
    except Exception:
        return None


def profile_hardware(model_path: Path = RVM_MODEL_PATH, preference: str = "auto") -> HardwareProfile:
    """Benchmark available ONNX providers (DirectML GPU, CUDA, CPU) and select optimal profile."""
    available = tuple(ort.get_available_providers())
    gpu_name = detect_gpu_name()
    cpu_cores = os.cpu_count() or 4
    notes: List[str] = []

    dml_ms: Optional[float] = None
    cpu_ms: Optional[float] = None
    cuda_ms: Optional[float] = None

    if model_path.is_file():
        if "CUDAExecutionProvider" in available and preference in ("auto", "cuda"):
            cuda_ms = _benchmark_provider(model_path, "CUDAExecutionProvider")
        if "DmlExecutionProvider" in available and preference in ("auto", "dml"):
            dml_ms = _benchmark_provider(model_path, "DmlExecutionProvider")
        if "CPUExecutionProvider" in available and preference in ("auto", "cpu"):
            cpu_ms = _benchmark_provider(model_path, "CPUExecutionProvider")
    else:
        notes.append(f"Model not yet downloaded at {model_path}; using heuristic defaults.")

    # Choose fastest valid provider
    candidates: List[Tuple[float, str]] = []
    if cuda_ms is not None:
        candidates.append((cuda_ms, "CUDAExecutionProvider"))
    if dml_ms is not None:
        candidates.append((dml_ms, "DmlExecutionProvider"))
    if cpu_ms is not None:
        candidates.append((cpu_ms, "CPUExecutionProvider"))

    if candidates:
        candidates.sort(key=lambda item: item[0])
        best_ms, selected = candidates[0]
    else:
        best_ms = 55.0
        if preference == "dml" and "DmlExecutionProvider" in available:
            selected = "DmlExecutionProvider"
        elif preference == "cuda" and "CUDAExecutionProvider" in available:
            selected = "CUDAExecutionProvider"
        else:
            selected = "CPUExecutionProvider"

    # Choose crisp resolution & downsample_ratio based on measured latency
    # Keep downsample_ratio >= 0.5 at 640x480 so hair/shoulder edges never look blurry!
    if best_ms <= 30.0:
        tier = "HIGH_FPS_GPU"
        rec_w, rec_h, rec_dsr = 960, 540, 0.5
        notes.append(f"Fast local acceleration ({best_ms:.1f} ms/frame on {selected}).")
    elif best_ms <= 65.0:
        tier = "BALANCED"
        rec_w, rec_h, rec_dsr = 640, 480, 0.5
        notes.append(f"Crisp real-time matting ({best_ms:.1f} ms/frame on {selected}).")
    else:
        tier = "LIGHTWEIGHT"
        rec_w, rec_h, rec_dsr = 640, 480, 0.375
        notes.append(f"Low-spec tuning active ({best_ms:.1f} ms/frame on {selected}).")

    return HardwareProfile(
        selected_provider=selected,
        available_providers=available,
        gpu_name=gpu_name,
        cpu_cores=cpu_cores,
        recommended_width=rec_w,
        recommended_height=rec_h,
        recommended_downsample=rec_dsr,
        dml_ms=dml_ms,
        cpu_ms=cpu_ms,
        profile_tier=tier,
        notes=notes,
    )
