<#
.SYNOPSIS
    Build MatteShield.exe (fast native launcher in root, or standalone PyInstaller bundle).
.EXAMPLE
    .\scripts\build_exe.ps1
    .\scripts\build_exe.ps1 -Mode onedir
    .\scripts\build_exe.ps1 -Mode onefile
#>
param(
    [ValidateSet("launcher", "onedir", "onefile")]
    [string]$Mode = "launcher"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$IconPath = Join-Path $Root "assets\matteshield.ico"

if (-not (Test-Path $IconPath)) {
    & $Python (Join-Path $Root "scripts\generate_icon.py")
}

if ($Mode -eq "launcher") {
    $csc = @(
        "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe",
        "$env:WINDIR\Microsoft.NET\Framework\v4.0.30319\csc.exe"
    ) | Where-Object { Test-Path $_ } | Select-Object -First 1

    if (-not $csc) {
        throw "Could not find .NET Framework csc.exe"
    }

    $csPath = Join-Path $Root "build_launcher.cs"
    $exePath = Join-Path $Root "Real-Time-WC_bremover.exe"

    $csCode = @'
using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

static class RealTimeWcbRemoverLauncher {
    [STAThread]
    static int Main(string[] args) {
        string root = AppDomain.CurrentDomain.BaseDirectory;
        string pyw = Path.Combine(root, ".venv", "Scripts", "pythonw.exe");
        string py = Path.Combine(root, ".venv", "Scripts", "python.exe");
        string exe = File.Exists(pyw) ? pyw : py;

        if (!File.Exists(exe)) {
            MessageBox.Show(
                "Real-Time-WC_bremover virtual environment (.venv) not found in:\n" + root +
                "\n\nRun run_matteshield.ps1 once to set up dependencies on E:.",
                "Real-Time-WC_bremover",
                MessageBoxButtons.OK,
                MessageBoxIcon.Warning
            );
            return 1;
        }

        string extra = args.Length > 0 ? " " + string.Join(" ", args) : "";
        var psi = new ProcessStartInfo {
            FileName = exe,
            Arguments = "-m matte_shield" + extra,
            WorkingDirectory = root,
            UseShellExecute = false,
            CreateNoWindow = true
        };
        try {
            Process.Start(psi);
            return 0;
        } catch (Exception ex) {
            MessageBox.Show("Failed to launch Real-Time-WC_bremover:\n" + ex.Message, "Real-Time-WC_bremover", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
'@
    Set-Content -Path $csPath -Value $csCode -Encoding UTF8
    try {
        & $csc /nologo /target:winexe /optimize+ /out:$exePath /win32icon:$IconPath /reference:System.Windows.Forms.dll $csPath
        if ($LASTEXITCODE -ne 0) { throw "csc.exe failed with exit code $LASTEXITCODE" }
    } finally {
        Remove-Item $csPath -Force -ErrorAction SilentlyContinue
    }
    Write-Host "Built native launcher: $exePath" -ForegroundColor Green
    Get-Item $exePath | Select-Object Name, Length
    exit 0
}

# Standalone PyInstaller build (kept strictly on E:)
$env:PIP_CACHE_DIR = Join-Path $Root ".pip_cache"
$env:TEMP = Join-Path $Root ".pip_cache"
$env:TMP = Join-Path $Root ".pip_cache"
& $Python -m pip install --quiet pyinstaller

$entry = Join-Path $Root "matteshield_app.py"
Set-Content -Path $entry -Value "from matte_shield.cli import main`nraise SystemExit(main())`n" -Encoding UTF8

$pyiArgs = @(
    "-m", "PyInstaller",
    "--noconfirm",
    "--windowed",
    "--name", "Real-Time-WC_bremover",
    "--icon", $IconPath,
    "--collect-all", "customtkinter",
    "--collect-all", "onnxruntime",
    "--distpath", (Join-Path $Root "dist"),
    "--workpath", (Join-Path $Root "build")
)
if ($Mode -eq "onefile") { $pyiArgs += "--onefile" } else { $pyiArgs += "--onedir" }
$pyiArgs += $entry

& $Python @pyiArgs
Write-Host "Standalone build complete under $(Join-Path $Root 'dist')" -ForegroundColor Green
