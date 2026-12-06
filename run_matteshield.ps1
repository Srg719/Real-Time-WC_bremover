<#
.SYNOPSIS
    Launch MatteShield using the local E: virtual environment.
.EXAMPLE
    .\run_matteshield.ps1
    .\run_matteshield.ps1 sysinfo
    .\run_matteshield.ps1 cameras
#>
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ArgsList
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root ".venv\Scripts\python.exe"

if (-not (Test-Path $Python)) {
    Write-Host "Creating virtual environment on E:..." -ForegroundColor Cyan
    $env:PIP_CACHE_DIR = Join-Path $Root ".pip_cache"
    python -m venv (Join-Path $Root ".venv")
    & $Python -m pip install --upgrade pip
    & $Python -m pip install -r (Join-Path $Root "requirements.txt")
}

& $Python -m matte_shield @ArgsList
