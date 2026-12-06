# Real-Time-WC_bremover — Zero-Leak, Pre-Calibrated AI Webcam Background Studio

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-38bdf8.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-10b981.svg)](LICENSE)
[![ONNX DirectML / CPU](https://img.shields.io/badge/accel-DirectML%20GPU%20%7C%20CPU-a78bfa.svg)](#benchmarks-intel-i5-3470s--nvidia-gt-1030-2-gb)

**Real-Time-WC_bremover** is a lightweight, **privacy-first** real-time AI webcam background replacement studio built in Python (`ONNX Runtime DirectML/CPU`, `OpenCV`, `NumPy`, `CustomTkinter`, `pyvirtualcam`).

Instead of cheap binary segmentation with blurry Gaussian halos—which leaks chairs, posters, and doorway motion—**Real-Time-WC_bremover** runs a **1-Click Pre-Flight Auto-Calibration (Background → Face → Body)** *before* going live, then fuses **RobustVideoMatting (RVM, MobileNetV3 ONNX)** with **calibrated static-background Lab suppression**, **Face/Body connected-component anchoring**, **1px edge-aware guided hair snapping**, and **exact background-colour unmixing (de-spill)**.

![Real-Time-WC_bremover Ultimate Dark OLED Studio](assets/demo_studio.png)

---

## Built-In Photorealistic Rooms & Live Backgrounds

Includes **4 webcam-perspective photorealistic rooms** (*Office Setup*, *Classroom*, *Dining Room*, *Gaming Room*), **3 lightweight real-time animated live backgrounds** (*Live · Gaming LED*, *Live · Rain Night*, *Live · Aurora Dark*), *Obsidian Studio*, *OLED Black*, *Chroma Green*, and **Custom Image/Video** loading — all matched to your webcam's optical texture, exposure, white-balance, and edge light-wrap so you look physically present in the room.

![Built-In Photorealistic Rooms Showcase](assets/demo_backgrounds.png)

---

## Why Real-Time-WC_bremover Beats Similar GitHub Projects

| Project | Core Model / Approach | Pre-Flight BG/Face/Body Analysis | Zero-Leak Guard & Camera Shield | Crisp Non-Blurry Hair & Edges | Runs Lightly on Low-Spec Windows GPU/CPU |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`fangfufu/Linux-Fake-Background-Webcam`** | MediaPipe / BodyPix binary segmentation | No | No (can leak background) | No (halo/blur) | Linux-only (`v4l2loopback`) |
| **`royshil/obs-backgroundremoval`** | OBS plugin (SINet / RVM / MediaPipe ONNX) | No | No | Partial | Requires full OBS Studio overhead |
| **`PeterL1n/RobustVideoMatting`** | Recurrent neural alpha matting (`fgr`, `pha`) | No | No (static room objects can leak) | Yes | PyTorch stack is heavy for 2 GB GPU |
| **`PeterL1n/BackgroundMattingV2`** | Neural matting + clean BG plate | BG only | Breaks on lighting drift | Yes | Requires heavy PyTorch + CUDA |
| **Real-Time-WC_bremover (This Project)** | **RVM ONNX (14.3 MB) + YuNet Face (230 KB) + Static BG Lab Fusion + Exact BG-Colour Hair Unmixing** | **Yes (1-Click Auto: BG → Face → Body)** | **Yes (Camera Shield Privacy Curtain)** | **Yes (1px Guided Snap + Unmixed Hair, No Blur)** | **Yes (DirectML GPU on GT 1030 + CPU fallback)** |

---

## Architecture

```mermaid
flowchart LR
    Cam["Webcam Frame"] --> Pre{"Pre-Flight Calibrated?"}
    Pre -->|Standby| Curtain["OLED Camera Shield (0% Raw Room Output)"]
    Pre -->|1-Click Auto| Cal["Auto-Calibration: 1. Room Median/Sigma -> 2. YuNet Face & Skin -> 3. Body & Separation"]
    Cal --> Live["Live Frame"]
    Pre -->|Yes| Live
    Live --> RVM["RVM MobileNetV3 ONNX (DirectML GPU / CPU) -> fgr + Hair Alpha pha + r1..r4"]
    RVM --> Fusion["Static BG Lab Fusion (Noise + Exposure Drift Compensated)"]
    Fusion --> Anchor["Face/Body Connected-Component Anchor (Drops Stray BG Objects)"]
    Anchor --> Edge["1px Guided Hair Snap + Exact BG-Colour Unmixing + Light Wrap"]
    Edge --> Guard{"Subject Present?"}
    Guard -->|Yes| Out["Webcam-Matched Room / Live Shader -> OLED Preview + Virtual Cam"]
    Guard -->|No| Curtain
```

---

## Key Capabilities

1. **1-Click Pre-Flight Auto-Calibration:**
   - **Step 1 — Room Background Analysis:** Captures empty-room frames to compute a per-pixel median reference $B_{\text{ref}}$, per-pixel sensor noise map $\sigma_B$, and lighting stability score.
   - **Step 2 — Face & Lighting Analysis:** Uses OpenCV's lightweight **YuNet neural face detector** (~230 KB ONNX) to lock onto your face box, skin-tone Lab profile, and lighting quality.
   - **Step 3 — Body & Separation Analysis:** Maps your upper-body silhouette and computes a **Clothing-to-Background Separation Score (0–100%)**. Profiles save locally and reload in `<0.2s`.
2. **Zero-Leak Multi-Layer Protection:**
   - **Static BG Fusion** suppresses uncertain pixels matching your calibrated room (with automatic exposure-drift compensation) without ever eating into your solid foreground.
   - **Subject Anchor Filter** removes detached background objects (chairs, posters, people walking in the background).
   - **Exact Background-Colour Unmixing (Hair De-Spill)** mathematically subtracts bright wall bleed out of semi-transparent dark hair strands.
   - **Camera Shield Privacy Curtain** covers the stream on standby, calibration, or whenever you step out of frame (`Space` shortcut).
3. **Real-Scene Optical & Lighting Match:**
   - Matches background resolution & subtle lens softness to your webcam, adapts room exposure toward your face, harmonises white-balance, and applies subtle physical **Edge Light Wrap** around hair and shoulders.
4. **Live Diagnostic Views (`1–4` keys):**
   - Switch between **`Live`**, **`Split`**, **`Matte`**, and **`Leak Map`**.

---

## Benchmarks (Intel i5-3470S, 8 GB RAM, NVIDIA GT 1030 2 GB)

Measured with `python scripts/benchmark_leak.py` at `640×480` (`downsample_ratio = 0.375`):

| Backend / Configuration | Avg Inference | Speedup vs CPU | Empty-Room BG Leak Rate | Temporal Flicker (MAD) |
| :--- | :---: | :---: | :---: | :---: |
| `CPUExecutionProvider` (i5-3470S, 4 cores) | **60.96–87.34 ms** | 1.00× | — | — |
| `DmlExecutionProvider` (NVIDIA GT 1030 2 GB) | **50.38 ms** | **Up to 1.71×** | **0.000%** | **0.00000** |

---

## Quick Start (Windows PowerShell)

```powershell
# Build & launch native Windows Real-Time-WC_bremover.exe
.\scripts\build_exe.ps1
.\Real-Time-WC_bremover.exe

# Or launch directly via PowerShell
.\run_matteshield.ps1

# Benchmark local GPU (DirectML) vs CPU
.\run_matteshield.ps1 sysinfo

# Run unit tests & quantitative leak benchmark
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe scripts\benchmark_leak.py
```

### Virtual Webcam for Zoom / Discord / Google Meet
1. Install **OBS Studio** (includes **OBS Virtual Camera**) or **Unity Capture**.
2. Toggle **`Virtual Webcam Output`** inside Real-Time-WC_bremover.
3. Select **OBS Virtual Camera** inside Zoom, Discord, or Google Meet.

---

## Security & References
- See [SECURITY.md](SECURITY.md) for CWE-502 (`allow_pickle=False`), UNC/SMB NTLM leak prevention, and local-only privacy guarantees.
- S. Lin et al., *"Robust High-Resolution Video Matting with Temporal Guidance,"* **IEEE/CVF WACV 2022**.
- K. He et al., *"Guided Image Filtering,"* **ECCV 2010 / IEEE TPAMI 2013**.

## License
Released under the [MIT License](LICENSE).
