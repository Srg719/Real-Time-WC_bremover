"""CLI entry point for MatteShield: gui, sysinfo, cameras, video."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2

from . import __app_name__, __version__
from .backgrounds import BackgroundProvider, PRESET_LABELS
from .camera_pipeline import list_cameras
from .config import DEFAULT_BLUR_TRANSPARENT_STRENGTH, MattingConfig
from .matting_engine import ZeroLeakMattingEngine, ensure_rvm_model
from .system_profiler import profile_hardware


def cmd_sysinfo(args: argparse.Namespace) -> int:
    ensure_rvm_model()
    hw = profile_hardware(preference=args.provider)
    print(f"=== {__app_name__} v{__version__} Hardware & AI Profiler ===")
    print(f"GPU Detected         : {hw.gpu_name}")
    print(f"CPU Cores            : {hw.cpu_cores}")
    print(f"Available Providers  : {', '.join(hw.available_providers)}")
    print(f"DirectML GPU Latency : {hw.dml_ms} ms/frame" if hw.dml_ms is not None else "DirectML GPU Latency : N/A")
    print(f"CPU ONNX Latency     : {hw.cpu_ms} ms/frame" if hw.cpu_ms is not None else "CPU ONNX Latency     : N/A")
    print(f"Selected Backend     : {hw.selected_provider} ({hw.profile_tier})")
    print(f"Recommended Mode     : {hw.recommended_width}x{hw.recommended_height} (downsample={hw.recommended_downsample})")
    for note in hw.notes:
        print(f"  - {note}")
    return 0


def cmd_cameras(_args: argparse.Namespace) -> int:
    cams = list_cameras()
    if not cams:
        print("No active webcams detected.")
        return 1
    print(f"Detected webcam indices: {cams}")
    return 0


def cmd_video(args: argparse.Namespace) -> int:
    src_path = Path(args.input)
    out_path = Path(args.output)
    if not src_path.is_file():
        print(f"Input video not found: {src_path}", file=sys.stderr)
        return 1

    cap = cv2.VideoCapture(str(src_path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    blur = (
        DEFAULT_BLUR_TRANSPARENT_STRENGTH
        if (args.blur is None and args.preset == "blur_transparent")
        else float(args.blur or 0.0)
    )
    blur = max(0.0, min(1.0, blur))

    cfg = MattingConfig(
        width=w,
        height=h,
        provider_preference=args.provider,
        background_preset=args.preset,
        custom_background_path=args.bg or "",
        background_blur=blur,
    )
    engine = ZeroLeakMattingEngine(cfg)
    bg_prov = BackgroundProvider(w, h, cfg.background_preset, cfg.custom_background_path)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

    frames = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        comp, _, _ = engine.process_frame(frame, bg_prov.get_frame(), bg_prov.get_privacy_curtain())
        writer.write(comp)
        frames += 1

    cap.release()
    writer.release()
    bg_prov.close()
    print(f"Processed {frames} frames -> {out_path} using {engine.provider}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="real-time-wc-bremover", description=f"{__app_name__} v{__version__} — Zero-Leak AI Webcam Background Studio")
    sub = p.add_subparsers(dest="command")

    p_gui = sub.add_parser("gui", help="Launch Real-Time-WC_bremover Studio GUI (default)")
    p_gui.add_argument("--camera", type=int, default=0)
    p_gui.add_argument("--provider", choices=["auto", "dml", "cuda", "cpu"], default="auto")

    p_sys = sub.add_parser("sysinfo", help="Benchmark local GPU (DirectML) vs CPU ONNX latency")
    p_sys.add_argument("--provider", choices=["auto", "dml", "cuda", "cpu"], default="auto")

    sub.add_parser("cameras", help="List available local webcams")

    p_vid = sub.add_parser("video", help="Process an offline video file with Zero-Leak matting")
    p_vid.add_argument("input", help="Input video path")
    p_vid.add_argument("output", help="Output video path (.mp4)")
    p_vid.add_argument("--preset", choices=list(PRESET_LABELS.keys()), default="studio_dark")
    p_vid.add_argument("--bg", default="", help="Optional custom image/video background path")
    p_vid.add_argument("--blur", type=float, default=None, help="Background blur strength 0.0..1.0")
    p_vid.add_argument("--provider", choices=["auto", "dml", "cuda", "cpu"], default="auto")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "sysinfo":
        return cmd_sysinfo(args)
    if args.command == "cameras":
        return cmd_cameras(args)
    if args.command == "video":
        return cmd_video(args)

    from .gui import launch_gui

    cfg = MattingConfig(
        camera_index=getattr(args, "camera", 0),
        provider_preference=getattr(args, "provider", "auto"),
    )
    launch_gui(cfg)
    return 0
