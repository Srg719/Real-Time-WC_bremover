"""Built-in lightweight Windows Virtual Camera driver manager (UnityCapture DirectShow filter).

Eliminates any requirement to install OBS Studio: downloads the ~200 KB open-source
UnityCapture DirectShow filter DLLs (64-bit + 32-bit) into local `drivers/` on E:
and registers them via pinned System32/SysWOW64 `regsvr32.exe`.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import urllib.request
from typing import Tuple

from .config import PROJECT_ROOT


DRIVERS_DIR = PROJECT_ROOT / "drivers"
DLL_64_PATH = DRIVERS_DIR / "UnityCaptureFilter64.dll"
DLL_32_PATH = DRIVERS_DIR / "UnityCaptureFilter32.dll"

DLL_64_URL = "https://raw.githubusercontent.com/schellingb/UnityCapture/master/Install/UnityCaptureFilter64.dll"
DLL_32_URL = "https://raw.githubusercontent.com/schellingb/UnityCapture/master/Install/UnityCaptureFilter32.dll"

# UnityCapture CLSID registered under HKCR\CLSID when installed
UNITY_CAPTURE_CLSID = "{5C2CD55C-92AD-4999-8666-912BD3E70010}"


def is_builtin_vcam_installed() -> bool:
    """Check Windows registry for the built-in UnityCapture DirectShow filter."""
    if sys.platform != "win32":
        return False
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, f"CLSID\\{UNITY_CAPTURE_CLSID}"):
            return True
    except OSError:
        return False


def ensure_driver_files() -> Tuple[Path, Path]:
    """Download the lightweight (~200 KB) UnityCapture 64-bit & 32-bit filter DLLs into E: drivers/."""
    DRIVERS_DIR.mkdir(parents=True, exist_ok=True)
    for url, dst in ((DLL_64_URL, DLL_64_PATH), (DLL_32_URL, DLL_32_PATH)):
        if not dst.is_file() or dst.stat().st_size < 30_000:
            tmp = dst.with_suffix(".dll.part")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(dst)
    return DLL_64_PATH, DLL_32_PATH


def install_builtin_vcam() -> Tuple[bool, str]:
    """Download (if needed) and register the built-in Virtual Camera filter with a single UAC prompt."""
    if sys.platform != "win32":
        return False, "Built-in DirectShow driver is Windows-only."

    try:
        dll64, dll32 = ensure_driver_files()
    except Exception as exc:
        return False, f"Failed to download virtual camera driver: {exc}"

    sys_root = os.environ.get("SystemRoot", r"C:\Windows")
    reg64 = Path(sys_root) / "System32" / "regsvr32.exe"
    reg32 = Path(sys_root) / "SysWOW64" / "regsvr32.exe"

    # Run both 64-bit and 32-bit registration in a single elevated PowerShell command
    ps_cmd = (
        f"& '{reg64}' /s '{dll64}'; "
        + (f"if (Test-Path '{reg32}') {{ & '{reg32}' /s '{dll32}' }}" if dll32.is_file() else "")
    )
    try:
        res = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-Command",
                f"Start-Process powershell.exe -Verb RunAs -Wait -WindowStyle Hidden -ArgumentList '-NoProfile','-Command',\"{ps_cmd}\"",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if res.returncode != 0:
            return False, "UAC prompt was cancelled or registration failed."
    except Exception as exc:
        return False, f"Registration failed: {exc}"

    if is_builtin_vcam_installed():
        return True, "Built-in Virtual Camera installed! Select 'Unity Video Capture' in Zoom, Meet, or Discord."
    return False, "Driver registration did not complete (check UAC approval)."


def uninstall_builtin_vcam() -> Tuple[bool, str]:
    """Unregister the built-in Virtual Camera filter cleanly."""
    if sys.platform != "win32":
        return False, "Windows-only."
    sys_root = os.environ.get("SystemRoot", r"C:\Windows")
    reg64 = Path(sys_root) / "System32" / "regsvr32.exe"
    reg32 = Path(sys_root) / "SysWOW64" / "regsvr32.exe"
    ps_cmd = (
        f"if (Test-Path '{DLL_64_PATH}') {{ & '{reg64}' /u /s '{DLL_64_PATH}' }}; "
        f"if ((Test-Path '{reg32}') -and (Test-Path '{DLL_32_PATH}')) {{ & '{reg32}' /u /s '{DLL_32_PATH}' }}"
    )
    try:
        subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-Command",
                f"Start-Process powershell.exe -Verb RunAs -Wait -WindowStyle Hidden -ArgumentList '-NoProfile','-Command',\"{ps_cmd}\"",
            ],
            timeout=30,
        )
        return True, "Built-in Virtual Camera uninstalled."
    except Exception as exc:
        return False, str(exc)
