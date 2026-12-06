<#
.SYNOPSIS
    Install or uninstall the built-in lightweight Virtual Camera driver (no OBS needed).
.EXAMPLE
    .\scripts\install_vcam.ps1
    .\scripts\install_vcam.ps1 -Uninstall
#>
param(
    [switch]$Uninstall
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Python = Join-Path $Root ".venv\Scripts\python.exe"

if ($Uninstall) {
    & $Python -c "from matte_shield.vcam_driver import uninstall_builtin_vcam; ok, msg = uninstall_builtin_vcam(); print(msg); raise SystemExit(0 if ok else 1)"
} else {
    & $Python -c "from matte_shield.vcam_driver import install_builtin_vcam; ok, msg = install_builtin_vcam(); print(msg); raise SystemExit(0 if ok else 1)"
}
