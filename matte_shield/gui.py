"""Ultimate Dark OLED Professional Studio GUI for MatteShield."""

from __future__ import annotations

import ctypes
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox
from typing import Dict, Optional

import cv2
import customtkinter as ctk
from PIL import Image, ImageTk

from . import __app_name__, __version__
from .backgrounds import PRESET_LABELS
from .camera_pipeline import CameraPipeline, PipelineMode, PipelineSnapshot
from .config import DEFAULT_BLUR_TRANSPARENT_STRENGTH, ICON_PATH, MattingConfig
from .matting_engine import ZeroLeakMattingEngine
from .system_profiler import profile_hardware
from .vcam_driver import install_builtin_vcam, is_builtin_vcam_installed


# ---- Ultimate Dark OLED Palette (inspired by DaVinci Resolve / Ultimate-Alarm OLED) ----
BG_OLED = "#000000"         # Pure pitch-black window canvas
SURFACE_1 = "#09090C"       # Stealth card surface
SURFACE_2 = "#111116"       # Interactive control / pill surface
SURFACE_HOVER = "#1A1A22"   # Subtle hover state
BORDER = "#1C1C24"          # 1px precision hairline border
TEXT_PRIMARY = "#F4F4F6"
TEXT_MUTED = "#8A8A98"
TEXT_DIM = "#585866"
ACCENT_LIVE = "#10B981"     # Disciplined emerald ONLY for live/active confirmation
ACCENT_LIVE_HOVER = "#059669"
ACCENT_DANGER = "#991B1B"   # Muted studio crimson for shield/panic
ACCENT_DANGER_HOVER = "#B91C1C"
ACCENT_ACTIVE = "#E4E4E7"   # Crisp off-white active pill


class MatteShieldApp(ctk.CTk):
    """Ultimate Dark OLED Professional Webcam Background Studio."""

    def __init__(self, config: Optional[MattingConfig] = None) -> None:
        # Set explicit Windows AppUserModelID BEFORE creating window so Taskbar uses MatteShield icon (not Python!)
        if sys.platform == "win32":
            try:
                ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Srg719.Real-Time-WC_bremover.1")
            except Exception:
                pass

        super().__init__()
        ctk.set_appearance_mode("dark")

        self.config_obj = config or MattingConfig()
        self.title(f"{__app_name__}  ·  v{__version__}")
        self.geometry("1240x760")
        self.minsize(1020, 640)
        self.configure(fg_color=BG_OLED)
        self._apply_window_icon()
        self.after(250, self._apply_window_icon)

        self.engine: Optional[ZeroLeakMattingEngine] = None
        self.pipeline: Optional[CameraPipeline] = None
        self._latest_snap: Optional[PipelineSnapshot] = None
        self._snap_lock = threading.Lock()
        self._photo_ref: Optional[ImageTk.PhotoImage] = None
        self._preset_buttons: Dict[str, ctk.CTkButton] = {}
        self._view_buttons: Dict[str, ctk.CTkButton] = {}
        self._sharp_buttons: Dict[str, ctk.CTkButton] = {}
        self._ui_cache: Dict[str, object] = {}
        self._blur_transparent_mem: float = (
            self.config_obj.background_blur
            if self.config_obj.background_preset == "blur_transparent"
            else DEFAULT_BLUR_TRANSPARENT_STRENGTH
        )
        self._opaque_bg_blur_mem: float = (
            0.0 if self.config_obj.background_preset == "blur_transparent" else self.config_obj.background_blur
        )

        self._build_layout()
        self._bind_shortcuts()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(100, self._bootstrap_async)

    def _apply_window_icon(self) -> None:
        if ICON_PATH.is_file():
            try:
                self.iconbitmap(default=str(ICON_PATH))
                self.iconbitmap(str(ICON_PATH))
            except Exception:
                pass

    def _font(self, size: int, weight: str = "normal", family: str = "Segoe UI") -> ctk.CTkFont:
        return ctk.CTkFont(family=family, size=size, weight=weight)

    def _section_label(self, parent, text: str) -> None:
        ctk.CTkLabel(
            parent,
            text=text.upper(),
            font=self._font(10, "bold"),
            text_color=TEXT_DIM,
            anchor="w",
        ).pack(fill="x", padx=14, pady=(12, 6))

    def _build_layout(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=0, minsize=330)
        self.grid_rowconfigure(0, weight=1)

        # ==================== LEFT: OLED VIDEO STAGE ====================
        stage = ctk.CTkFrame(self, fg_color=BG_OLED, corner_radius=0)
        stage.grid(row=0, column=0, padx=(14, 8), pady=14, sticky="nsew")
        stage.grid_rowconfigure(1, weight=1)
        stage.grid_columnconfigure(0, weight=1)

        # Minimalist Top Bar
        topbar = ctk.CTkFrame(stage, fg_color=SURFACE_1, corner_radius=8, border_width=1, border_color=BORDER)
        topbar.grid(row=0, column=0, pady=(0, 10), sticky="ew")

        left_status = ctk.CTkFrame(topbar, fg_color="transparent")
        left_status.pack(side="left", padx=12, pady=8, fill="x", expand=True)

        self.pill_state = ctk.CTkLabel(
            left_status,
            text="● SHIELD",
            font=self._font(11, "bold"),
            text_color=TEXT_MUTED,
            fg_color=SURFACE_2,
            corner_radius=5,
            padx=8,
            pady=2,
        )
        self.pill_state.pack(side="left", padx=(0, 10))

        self.lbl_status = ctk.CTkLabel(
            left_status,
            text="Initialising local GPU & camera profiler...",
            font=self._font(12),
            text_color=TEXT_PRIMARY,
            anchor="w",
        )
        self.lbl_status.pack(side="left", fill="x", expand=True)

        # Clean View Mode Pills
        view_bar = ctk.CTkFrame(topbar, fg_color=SURFACE_2, corner_radius=6, border_width=1, border_color=BORDER)
        view_bar.pack(side="right", padx=10, pady=6)
        for key, label in (
            ("composite", "Live"),
            ("split_compare", "Split"),
            ("alpha_matte", "Matte"),
            ("leak_heatmap", "Leak Map"),
        ):
            btn = ctk.CTkButton(
                view_bar,
                text=label,
                width=64,
                height=26,
                corner_radius=5,
                font=self._font(11, "bold" if key == "composite" else "normal"),
                fg_color=SURFACE_HOVER if key == "composite" else "transparent",
                hover_color=SURFACE_HOVER,
                text_color=TEXT_PRIMARY if key == "composite" else TEXT_MUTED,
                command=lambda k=key: self._on_view_change(k),
            )
            btn.pack(side="left", padx=2, pady=2)
            self._view_buttons[key] = btn

        # Viewport Frame (1px hairline OLED bezel)
        viewport_wrap = ctk.CTkFrame(stage, fg_color="#050507", corner_radius=10, border_width=1, border_color=BORDER)
        viewport_wrap.grid(row=1, column=0, sticky="nsew")
        viewport_wrap.grid_rowconfigure(0, weight=1)
        viewport_wrap.grid_columnconfigure(0, weight=1)

        self.video_label = tk.Label(viewport_wrap, bg="#050507", fg=TEXT_DIM, text="Starting camera...", font=("Segoe UI", 11))
        self.video_label.grid(row=0, column=0, padx=2, pady=2, sticky="nsew")

        # Bottom Telemetry Strip (Clean individual metric cells)
        telem = ctk.CTkFrame(stage, fg_color=SURFACE_1, corner_radius=8, border_width=1, border_color=BORDER)
        telem.grid(row=2, column=0, pady=(10, 0), sticky="ew")

        self._telem_labels: Dict[str, ctk.CTkLabel] = {}
        for key, default in (
            ("fps", "FPS  --"),
            ("latency", "LATENCY  -- ms"),
            ("provider", "ENGINE  --"),
            ("leak", "BLOCKED LEAK  0.0%"),
            ("vcam", "VCAM  OFF"),
        ):
            lbl = ctk.CTkLabel(
                telem,
                text=default,
                font=self._font(11, family="Consolas"),
                text_color=TEXT_MUTED,
                padx=12,
                pady=7,
            )
            lbl.pack(side="left")
            self._telem_labels[key] = lbl

        ctk.CTkLabel(
            telem,
            text="Space: Shield  ·  1-4: Views",
            font=self._font(10),
            text_color=TEXT_DIM,
            padx=12,
        ).pack(side="right")

        # ==================== RIGHT: STEALTH CONTROL RAIL ====================
        rail = ctk.CTkScrollableFrame(
            self,
            width=324,
            fg_color=BG_OLED,
            corner_radius=0,
            scrollbar_button_color=SURFACE_2,
            scrollbar_button_hover_color=SURFACE_HOVER,
        )
        rail.grid(row=0, column=1, padx=(4, 14), pady=14, sticky="nsew")

        # ---- Card 1: Pre-Flight Calibration (Single 1-Click Auto Flow) ----
        c1 = ctk.CTkFrame(rail, fg_color=SURFACE_1, corner_radius=10, border_width=1, border_color=BORDER)
        c1.pack(fill="x", pady=(0, 10))
        self._section_label(c1, "Pre-Flight Analysis")

        self.btn_calibrate = ctk.CTkButton(
            c1,
            text="Start Auto-Calibration",
            height=38,
            corner_radius=7,
            font=self._font(12, "bold"),
            fg_color=ACCENT_LIVE,
            hover_color=ACCENT_LIVE_HOVER,
            text_color="#04150E",
            command=self._start_auto_calibration,
        )
        self.btn_calibrate.pack(fill="x", padx=14, pady=(2, 6))

        # Compact 3-pill calibration status grid (replaces ugly textbox!)
        stat_row = ctk.CTkFrame(c1, fg_color="transparent")
        stat_row.pack(fill="x", padx=14, pady=(6, 4))
        stat_row.grid_columnconfigure((0, 1, 2), weight=1)

        self.pill_bg = self._mini_stat(stat_row, 0, "BG", "Pending")
        self.pill_face = self._mini_stat(stat_row, 1, "FACE", "Pending")
        self.pill_body = self._mini_stat(stat_row, 2, "BODY", "Pending")

        self.lbl_calib_hint = ctk.CTkLabel(
            c1, text="", font=self._font(10), text_color="#D97706", anchor="w", wraplength=280, justify="left"
        )
        self.lbl_calib_hint.pack(fill="x", padx=14, pady=(2, 2))

        quick_row = ctk.CTkFrame(c1, fg_color="transparent")
        quick_row.pack(fill="x", padx=14, pady=(2, 12))
        ctk.CTkButton(
            quick_row, text="Load Saved", height=30, corner_radius=6,
            fg_color=SURFACE_2, hover_color=SURFACE_HOVER, border_width=1, border_color=BORDER,
            font=self._font(11), text_color=TEXT_PRIMARY, command=self._load_saved
        ).pack(side="left", expand=True, fill="x", padx=(0, 4))
        ctk.CTkButton(
            quick_row, text="Quick Live", height=30, corner_radius=6,
            fg_color=SURFACE_2, hover_color=SURFACE_HOVER, border_width=1, border_color=BORDER,
            font=self._font(11), text_color=TEXT_MUTED, command=self._quick_live
        ).pack(side="right", expand=True, fill="x", padx=(4, 0))

        # ---- Card 2: Background Studio ----
        c2 = ctk.CTkFrame(rail, fg_color=SURFACE_1, corner_radius=10, border_width=1, border_color=BORDER)
        c2.pack(fill="x", pady=(0, 10))
        self._section_label(c2, "Studio Background")

        grid_bg = ctk.CTkFrame(c2, fg_color="transparent")
        grid_bg.pack(fill="x", padx=14, pady=(0, 6))
        grid_bg.grid_columnconfigure((0, 1), weight=1)

        grid_presets = [(k, v) for k, v in PRESET_LABELS.items() if k != "blur_transparent"]
        for idx, (key, label) in enumerate(grid_presets):
            r, c = divmod(idx, 2)
            active = key == self.config_obj.background_preset
            btn = ctk.CTkButton(
                grid_bg,
                text=label,
                height=30,
                corner_radius=6,
                font=self._font(11, "bold" if active else "normal"),
                fg_color=SURFACE_HOVER if active else SURFACE_2,
                hover_color=SURFACE_HOVER,
                border_width=1,
                border_color=TEXT_MUTED if active else BORDER,
                text_color=TEXT_PRIMARY if active else TEXT_MUTED,
                command=lambda k=key: self._on_bg_preset(k),
            )
            btn.grid(row=r, column=c, padx=3, pady=3, sticky="ew")
            self._preset_buttons[key] = btn

        if "blur_transparent" in PRESET_LABELS:
            active = self.config_obj.background_preset == "blur_transparent"
            trans_row = (len(grid_presets) + 1) // 2
            btn_trans = ctk.CTkButton(
                grid_bg,
                text=PRESET_LABELS["blur_transparent"],
                height=30,
                corner_radius=6,
                font=self._font(11, "bold" if active else "normal"),
                fg_color=SURFACE_HOVER if active else SURFACE_2,
                hover_color=SURFACE_HOVER,
                border_width=1,
                border_color=TEXT_MUTED if active else BORDER,
                text_color=TEXT_PRIMARY if active else TEXT_MUTED,
                command=lambda: self._on_bg_preset("blur_transparent"),
            )
            btn_trans.grid(row=trans_row, column=0, columnspan=2, padx=3, pady=(5, 3), sticky="ew")
            self._preset_buttons["blur_transparent"] = btn_trans

        is_trans_init = (
            self.config_obj.background_preset == "blur_transparent"
            and not self.config_obj.custom_background_path
        )
        self.lbl_bg_blur = ctk.CTkLabel(
            c2,
            text=self._format_blur_label(self.config_obj.background_blur, is_trans_init),
            font=self._font(11),
            text_color=TEXT_MUTED,
        )
        self.lbl_bg_blur.pack(anchor="w", padx=14, pady=(4, 0))
        self.sl_bg_blur = ctk.CTkSlider(
            c2,
            from_=0.0,
            to=1.0,
            number_of_steps=100,
            height=16,
            fg_color=SURFACE_2,
            progress_color=ACCENT_LIVE,
            button_color=TEXT_PRIMARY,
            button_hover_color="#FFFFFF",
            command=self._on_bg_blur_slide,
        )
        self.sl_bg_blur.set(self.config_obj.background_blur)
        self.sl_bg_blur.pack(fill="x", padx=14, pady=(2, 8))

        ctk.CTkButton(
            c2, text="Browse Custom Image / Video...", height=32, corner_radius=6,
            fg_color=SURFACE_2, hover_color=SURFACE_HOVER, border_width=1, border_color=BORDER,
            font=self._font(11), text_color=TEXT_PRIMARY, command=self._browse_bg
        ).pack(fill="x", padx=14, pady=(2, 12))

        # ---- Card 3: Matte Engine ----
        c3 = ctk.CTkFrame(rail, fg_color=SURFACE_1, corner_radius=10, border_width=1, border_color=BORDER)
        c3.pack(fill="x", pady=(0, 10))
        self._section_label(c3, "Matte Engine")

        # Edge Sharpness Pills
        ctk.CTkLabel(c3, text="Edge Resolution", font=self._font(11), text_color=TEXT_MUTED).pack(anchor="w", padx=14, pady=(0, 4))
        sharp_bar = ctk.CTkFrame(c3, fg_color=SURFACE_2, corner_radius=6, border_width=1, border_color=BORDER)
        sharp_bar.pack(fill="x", padx=14, pady=(0, 10))
        cur_dsr = str(self.config_obj.downsample_ratio)
        for key, label in (("0.375", "Fast"), ("0.5", "Crisp"), ("0.65", "Ultra")):
            active = key == cur_dsr
            b = ctk.CTkButton(
                sharp_bar, text=label, height=26, corner_radius=5,
                font=self._font(11, "bold" if active else "normal"),
                fg_color=SURFACE_HOVER if active else "transparent",
                hover_color=SURFACE_HOVER,
                text_color=TEXT_PRIMARY if active else TEXT_MUTED,
                command=lambda k=key: self._on_sharpness_change(k),
            )
            b.pack(side="left", expand=True, fill="x", padx=2, pady=2)
            self._sharp_buttons[key] = b

        self.sw_bg_fusion = self._toggle_row(c3, "Static Background Suppression", True)
        self.sw_anchor = self._toggle_row(c3, "Subject Anchor Filter", True)
        self.sw_single_person = self._toggle_row(c3, "Single Person Only (Hide Others)", True)
        self.sw_guided = self._toggle_row(c3, "1px Hair Edge Snap", True)
        self.sw_webcam_match = self._toggle_row(c3, "Real-Scene Optical & Light Match", True)
        self.sw_failclosed = self._toggle_row(c3, "Auto Privacy Shield on Leave", True)

        self.lbl_floor = ctk.CTkLabel(c3, text=f"Edge Cut Threshold   {self.config_obj.alpha_floor:.2f}", font=self._font(11), text_color=TEXT_MUTED)
        self.lbl_floor.pack(anchor="w", padx=14, pady=(8, 0))
        self.sl_floor = ctk.CTkSlider(
            c3, from_=0.04, to=0.30, height=16,
            fg_color=SURFACE_2, progress_color=TEXT_MUTED, button_color=TEXT_PRIMARY, button_hover_color="#FFFFFF",
            command=self._on_floor_slide,
        )
        self.sl_floor.set(self.config_obj.alpha_floor)
        self.sl_floor.pack(fill="x", padx=14, pady=(2, 8))

        self.lbl_color = ctk.CTkLabel(c3, text=f"Lighting Match   {int(self.config_obj.color_match_strength * 100)}%", font=self._font(11), text_color=TEXT_MUTED)
        self.lbl_color.pack(anchor="w", padx=14, pady=(2, 0))
        self.sl_color = ctk.CTkSlider(
            c3, from_=0.0, to=0.35, height=16,
            fg_color=SURFACE_2, progress_color=TEXT_MUTED, button_color=TEXT_PRIMARY, button_hover_color="#FFFFFF",
            command=self._on_color_slide,
        )
        self.sl_color.set(self.config_obj.color_match_strength)
        self.sl_color.pack(fill="x", padx=14, pady=(2, 12))

        # ---- Card 4: Broadcast & Privacy Shield ----
        c4 = ctk.CTkFrame(rail, fg_color=SURFACE_1, corner_radius=10, border_width=1, border_color=BORDER)
        c4.pack(fill="x", pady=(0, 6))
        self._section_label(c4, "Broadcast & Privacy")

        self.sw_vcam = ctk.CTkSwitch(
            c4, text="Virtual Webcam Output", font=self._font(12), text_color=TEXT_PRIMARY,
            progress_color=ACCENT_LIVE, fg_color=SURFACE_2, button_color=TEXT_PRIMARY,
            command=self._on_vcam_toggle,
        )
        self.sw_vcam.pack(anchor="w", padx=14, pady=(2, 6))

        self.btn_vcam_setup = ctk.CTkButton(
            c4,
            text="Virtual Cam Driver Ready" if is_builtin_vcam_installed() else "Install Built-In Virtual Cam (1-Click)",
            height=28,
            corner_radius=6,
            fg_color=SURFACE_2,
            hover_color=SURFACE_HOVER,
            border_width=1,
            border_color=BORDER,
            font=self._font(10),
            text_color=ACCENT_LIVE if is_builtin_vcam_installed() else TEXT_MUTED,
            command=self._install_vcam_driver,
        )
        self.btn_vcam_setup.pack(fill="x", padx=14, pady=(0, 8))

        self.btn_shield = ctk.CTkButton(
            c4, text="Engage Camera Shield", height=34, corner_radius=7,
            fg_color=ACCENT_DANGER, hover_color=ACCENT_DANGER_HOVER,
            font=self._font(12, "bold"), text_color="#FFFFFF",
            command=self._toggle_shield,
        )
        self.btn_shield.pack(fill="x", padx=14, pady=(0, 12))

    def _step_button(self, parent, num: str, label: str, cmd, primary: bool = False) -> ctk.CTkButton:
        btn = ctk.CTkButton(
            parent,
            text=f"  {num}   {label}",
            anchor="w",
            height=34,
            corner_radius=7,
            font=self._font(12, "bold" if primary else "normal"),
            fg_color=ACCENT_LIVE if primary else SURFACE_2,
            hover_color=ACCENT_LIVE_HOVER if primary else SURFACE_HOVER,
            border_width=0 if primary else 1,
            border_color=BORDER,
            text_color="#04150E" if primary else TEXT_PRIMARY,
            command=cmd,
        )
        btn.pack(fill="x", padx=14, pady=3)
        return btn

    def _mini_stat(self, parent, col: int, title: str, val: str) -> ctk.CTkLabel:
        box = ctk.CTkFrame(parent, fg_color=SURFACE_2, corner_radius=6, border_width=1, border_color=BORDER)
        box.grid(row=0, column=col, padx=3, sticky="ew")
        ctk.CTkLabel(box, text=title, font=self._font(9, "bold"), text_color=TEXT_DIM).pack(pady=(5, 0))
        lbl = ctk.CTkLabel(box, text=val, font=self._font(11, "bold"), text_color=TEXT_MUTED)
        lbl.pack(pady=(0, 5))
        return lbl

    def _toggle_row(self, parent, label: str, default: bool) -> ctk.CTkSwitch:
        sw = ctk.CTkSwitch(
            parent,
            text=label,
            font=self._font(11),
            text_color=TEXT_PRIMARY,
            progress_color=ACCENT_LIVE,
            fg_color=SURFACE_2,
            button_color=TEXT_PRIMARY,
            command=self._sync_toggles,
        )
        if default:
            sw.select()
        sw.pack(anchor="w", padx=14, pady=4)
        return sw

    def _bind_shortcuts(self) -> None:
        self.bind("<space>", lambda _e: self._toggle_shield())
        self.bind("1", lambda _e: self._on_view_change("composite"))
        self.bind("2", lambda _e: self._on_view_change("split_compare"))
        self.bind("3", lambda _e: self._on_view_change("alpha_matte"))
        self.bind("4", lambda _e: self._on_view_change("leak_heatmap"))

    def _bootstrap_async(self) -> None:
        def worker() -> None:
            hw = profile_hardware(preference=self.config_obj.provider_preference)
            self.config_obj.downsample_ratio = hw.recommended_downsample
            self.engine = ZeroLeakMattingEngine(self.config_obj, provider=hw.selected_provider)
            self.pipeline = CameraPipeline(self.config_obj, self.engine, on_snapshot=self._receive_snap)
            ok = self.pipeline.start()
            self.after(0, lambda: self._on_ready(ok, hw.gpu_name, hw.selected_provider))

        threading.Thread(target=worker, daemon=True).start()

    def _on_ready(self, ok: bool, gpu: str, provider: str) -> None:
        if not ok:
            self.lbl_status.configure(text="Webcam not detected — check camera connection.", text_color="#EF4444")
            return
        self._highlight_sharpness(str(self.config_obj.downsample_ratio))
        short_prov = "GPU DirectML" if "Dml" in provider else ("CUDA" if "CUDA" in provider else "CPU")
        self._telem_labels["provider"].configure(text=f"ENGINE  {short_prov}")
        self.lbl_status.configure(text=f"Ready ({gpu}) · Run Steps 1 → 2 → 3 or Load Saved Profile")
        self._schedule_ui_refresh()

    def _receive_snap(self, snap: PipelineSnapshot) -> None:
        with self._snap_lock:
            self._latest_snap = snap

    def _schedule_ui_refresh(self) -> None:
        with self._snap_lock:
            snap = self._latest_snap
            self._latest_snap = None
        if snap is not None:
            self._render_snap(snap)
        self.after(16, self._schedule_ui_refresh)

    def _set_if_changed(self, cache_key: str, widget, **kwargs) -> None:
        state = tuple(sorted(kwargs.items()))
        if self._ui_cache.get(cache_key) != state:
            self._ui_cache[cache_key] = state
            widget.configure(**kwargs)

    def _render_snap(self, snap: PipelineSnapshot) -> None:
        self._set_if_changed("status", self.lbl_status, text=snap.status_text)

        if snap.mode == PipelineMode.LIVE:
            self._set_if_changed("pill_state", self.pill_state, text="● LIVE", text_color=ACCENT_LIVE)
            self._set_if_changed(
                "btn_shield",
                self.btn_shield,
                text="Engage Camera Shield",
                fg_color=ACCENT_DANGER,
                hover_color=ACCENT_DANGER_HOVER,
            )
        elif snap.mode == PipelineMode.STANDBY:
            self._set_if_changed("pill_state", self.pill_state, text="● SHIELD", text_color=TEXT_MUTED)
            self._set_if_changed(
                "btn_shield",
                self.btn_shield,
                text="Resume Live Feed",
                fg_color=SURFACE_2,
                hover_color=SURFACE_HOVER,
            )
        else:
            self._set_if_changed("pill_state", self.pill_state, text="● CALIBRATING", text_color="#F59E0B")

        # Video viewport fit
        bgr = snap.preview_bgr
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        lw = max(320, self.video_label.winfo_width())
        lh = max(240, self.video_label.winfo_height())
        fh, fw = rgb.shape[:2]
        scale = min(lw / float(fw), lh / float(fh))
        nw, nh = max(1, int(fw * scale)), max(1, int(fh * scale))
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        img = ImageTk.PhotoImage(Image.fromarray(resized))
        self._photo_ref = img
        self.video_label.configure(image=img, text="")

        # Telemetry cells
        if snap.metrics is not None:
            m = snap.metrics
            short_prov = "GPU DirectML" if "Dml" in m.provider else ("CUDA" if "CUDA" in m.provider else "CPU")
            self._set_if_changed("fps", self._telem_labels["fps"], text=f"FPS  {snap.fps:4.1f}")
            self._set_if_changed("latency", self._telem_labels["latency"], text=f"LATENCY  {m.total_ms:4.1f} ms")
            self._set_if_changed("provider", self._telem_labels["provider"], text=f"ENGINE  {short_prov}")
            leak_txt = (
                "2ND PERSON HIDDEN"
                if m.second_person_blocked
                else f"BLOCKED LEAK  {m.suppressed_bg_ratio * 100:4.1f}%"
            )
            self._set_if_changed(
                "leak",
                self._telem_labels["leak"],
                text=leak_txt,
                text_color="#F59E0B" if m.second_person_blocked else TEXT_MUTED,
            )
            self._set_if_changed(
                "vcam",
                self._telem_labels["vcam"],
                text=f"VCAM  {snap.virtual_cam_device}" if snap.virtual_cam_active else "VCAM  OFF",
                text_color=ACCENT_LIVE if snap.virtual_cam_active else TEXT_MUTED,
            )

        # Calibration mini-pills
        if snap.profile is not None:
            p = snap.profile
            if p.has_background_model:
                self._set_if_changed("pill_bg", self.pill_bg, text=f"{p.bg_stability_score:.0f}%", text_color=ACCENT_LIVE)
            if p.face_bbox is not None:
                self._set_if_changed("pill_face", self.pill_face, text=f"{p.face_lighting_score:.0f}%", text_color=ACCENT_LIVE)
            if p.body_bbox is not None:
                self._set_if_changed(
                    "pill_body",
                    self.pill_body,
                    text=f"{p.separation_score:.0f}%",
                    text_color=ACCENT_LIVE if p.separation_score >= 45 else "#F59E0B",
                )
            hint = p.warnings[-1] if p.warnings else ""
            self._set_if_changed("calib_hint", self.lbl_calib_hint, text=hint)

    def _start_auto_calibration(self) -> None:
        if self.pipeline is not None:
            self.pill_bg.configure(text="...", text_color="#F59E0B")
            self.pill_face.configure(text="...", text_color=TEXT_MUTED)
            self.pill_body.configure(text="...", text_color=TEXT_MUTED)
            self.pipeline.start_auto_calibration()

    def _load_saved(self) -> None:
        if self.pipeline is None:
            return
        prof = self.pipeline.load_saved_profile()
        if prof is None:
            messagebox.showinfo("No Saved Profile", "No saved calibration profile found yet. Run Steps 1 → 2 → 3 first.")

    def _quick_live(self) -> None:
        if self.pipeline is not None:
            self.pipeline.go_live(allow_uncalibrated=True)

    def _on_view_change(self, val: str) -> None:
        for k, btn in self._view_buttons.items():
            active = k == val
            btn.configure(
                fg_color=SURFACE_HOVER if active else "transparent",
                text_color=TEXT_PRIMARY if active else TEXT_MUTED,
                font=self._font(11, "bold" if active else "normal"),
            )
        if self.pipeline is not None:
            self.pipeline.set_view_mode(val)

    @staticmethod
    def _format_blur_label(val: float, is_transparent: bool) -> str:
        if val <= 0.005 and is_transparent:
            return "Background Blur   0% (Clear)"
        return f"Background Blur   {int(round(val * 100))}%"

    def _on_bg_preset(self, key: str) -> None:
        for k, btn in self._preset_buttons.items():
            active = k == key
            btn.configure(
                fg_color=SURFACE_HOVER if active else SURFACE_2,
                border_color=TEXT_MUTED if active else BORDER,
                text_color=TEXT_PRIMARY if active else TEXT_MUTED,
                font=self._font(11, "bold" if active else "normal"),
            )
        blur_val = self._blur_transparent_mem if key == "blur_transparent" else self._opaque_bg_blur_mem
        self.config_obj.background_preset = key
        self.config_obj.custom_background_path = ""
        self.config_obj.background_blur = blur_val
        self.sl_bg_blur.set(blur_val)
        self.lbl_bg_blur.configure(text=self._format_blur_label(blur_val, key == "blur_transparent"))
        if self.pipeline is not None:
            self.pipeline.set_background(key, "", blur=blur_val)

    def _browse_bg(self) -> None:
        path = filedialog.askopenfilename(
            title="Select Crisp Background Image or Video",
            filetypes=[("Media", "*.png *.jpg *.jpeg *.webp *.mp4 *.mkv *.mov"), ("All files", "*.*")],
        )
        if path:
            blur_val = self._opaque_bg_blur_mem
            self.config_obj.background_preset = "custom"
            self.config_obj.custom_background_path = path
            self.config_obj.background_blur = blur_val
            self.sl_bg_blur.set(blur_val)
            self.lbl_bg_blur.configure(text=self._format_blur_label(blur_val, False))
            for btn in self._preset_buttons.values():
                btn.configure(fg_color=SURFACE_2, border_color=BORDER, text_color=TEXT_MUTED, font=self._font(11))
            if self.pipeline is not None:
                self.pipeline.set_background("custom", path, blur=blur_val)

    def _on_bg_blur_slide(self, val: float) -> None:
        v = round(float(val), 2)
        is_trans = (
            self.config_obj.background_preset == "blur_transparent"
            and not self.config_obj.custom_background_path
        )
        if is_trans:
            self._blur_transparent_mem = v
        else:
            self._opaque_bg_blur_mem = v
        self.config_obj.background_blur = v
        self.lbl_bg_blur.configure(text=self._format_blur_label(v, is_trans))
        if self.pipeline is not None:
            self.pipeline.set_background_blur(v)

    def _highlight_sharpness(self, key: str) -> None:
        for k, btn in self._sharp_buttons.items():
            active = k == key
            btn.configure(
                fg_color=SURFACE_HOVER if active else "transparent",
                text_color=TEXT_PRIMARY if active else TEXT_MUTED,
                font=self._font(11, "bold" if active else "normal"),
            )

    def _on_sharpness_change(self, key: str) -> None:
        self._highlight_sharpness(key)
        self.config_obj.downsample_ratio = float(key)
        if self.engine is not None:
            self.engine.reset_temporal_state()

    def _sync_toggles(self) -> None:
        self.config_obj.use_bg_fusion = bool(self.sw_bg_fusion.get())
        self.config_obj.use_component_anchor = bool(self.sw_anchor.get())
        self.config_obj.single_person_only = bool(self.sw_single_person.get())
        self.config_obj.use_guided_refine = bool(self.sw_guided.get())
        self.config_obj.webcam_match = bool(self.sw_webcam_match.get())
        self.config_obj.fail_closed = bool(self.sw_failclosed.get())

    def _on_floor_slide(self, val: float) -> None:
        v = round(float(val), 2)
        self.config_obj.alpha_floor = v
        self.lbl_floor.configure(text=f"Edge Cut Threshold   {v:.2f}")

    def _on_color_slide(self, val: float) -> None:
        v = round(float(val), 2)
        self.config_obj.color_match_strength = v
        self.lbl_color.configure(text=f"Lighting Match   {int(v * 100)}%")

    def _install_vcam_driver(self) -> None:
        self.btn_vcam_setup.configure(text="Installing built-in driver...")
        self.update_idletasks()
        ok, msg = install_builtin_vcam()
        if ok:
            self.btn_vcam_setup.configure(text="Virtual Cam Driver Ready", text_color=ACCENT_LIVE)
            messagebox.showinfo("Virtual Camera Ready", msg)
        else:
            self.btn_vcam_setup.configure(text="Install Built-In Virtual Cam (1-Click)", text_color=TEXT_MUTED)
            messagebox.showwarning("Virtual Camera Setup", msg)

    def _on_vcam_toggle(self) -> None:
        if self.pipeline is None:
            return
        want = bool(self.sw_vcam.get())
        ok, msg = self.pipeline.toggle_virtual_cam(want)
        if want and not ok:
            self.sw_vcam.deselect()
            if messagebox.askyesno(
                "One-Time Built-In Virtual Cam Setup",
                "No virtual camera driver is registered yet.\n\n"
                "Install the lightweight built-in virtual camera driver (~200 KB, no OBS needed) right now?",
            ):
                ok_inst, inst_msg = install_builtin_vcam()
                if ok_inst:
                    self.btn_vcam_setup.configure(text="Virtual Cam Driver Ready", text_color=ACCENT_LIVE)
                    ok2, _ = self.pipeline.toggle_virtual_cam(True)
                    if ok2:
                        self.sw_vcam.select()
                    messagebox.showinfo("Virtual Camera Ready", inst_msg)
                else:
                    messagebox.showwarning("Virtual Camera Setup", inst_msg)

    def _toggle_shield(self) -> None:
        if self.pipeline is None:
            return
        if self.pipeline.mode == PipelineMode.LIVE:
            self.pipeline.engage_privacy_curtain()
        else:
            self.pipeline.go_live(allow_uncalibrated=True)

    def _on_close(self) -> None:
        if self.pipeline is not None:
            self.pipeline.stop()
        self.destroy()


def launch_gui(config: Optional[MattingConfig] = None) -> None:
    app = MatteShieldApp(config=config)
    app.mainloop()
