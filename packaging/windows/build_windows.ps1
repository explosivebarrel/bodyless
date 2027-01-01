# Build thin windowed BodyLess.exe (no console, WebView2 + tray).
# Usage: .\packaging\windows\build_windows.ps1
$ErrorActionPreference = "Stop"

$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $Root

Write-Host "==> Building frontend (web/dist)..."
npm --prefix web run build
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) { $Python = "python" }

Write-Host "==> Checking packaging extras (pywebview, pystray, pyinstaller)..."
& $Python -c "import webview, pystray, PyInstaller" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Install packaging dependencies first:"
    Write-Host "  $Python -m pip install pywebview pystray pyinstaller Pillow"
    exit 1
}

Write-Host "==> Running PyInstaller..."
& $Python -m PyInstaller --noconfirm packaging\windows\bodyless.spec
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "==> Done: $Root\dist\BodyLess\BodyLess.exe"
