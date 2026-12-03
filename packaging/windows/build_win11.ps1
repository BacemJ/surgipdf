# Build standalone Windows 11 distribution (dist\surgipdf\surgipdf.exe)
$ErrorActionPreference = "Stop"

$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $Root

$PyInstaller = Join-Path $Root ".venv\Scripts\pyinstaller.exe"
if (-not (Test-Path $PyInstaller)) {
    Write-Host "Installing PyInstaller into .venv..."
    & (Join-Path $Root ".venv\Scripts\pip.exe") install pyinstaller
}

& $PyInstaller `
    --noconfirm `
    --clean `
    --name surgipdf `
    --onedir `
    --console `
    --paths "$Root" `
    --collect-all surgipdf `
    --collect-all pikepdf `
    --collect-all pymupdf `
    --collect-all PIL `
    --collect-all cv2 `
    --collect-all zopfli `
    --collect-all fontTools `
    --exclude-module skimage `
    --exclude-module scipy `
    --exclude-module tkinter `
    --exclude-module onnxruntime `
    --exclude-module pymupdf4llm `
    --exclude-module pymupdf_layout `
    --exclude-module pytest `
    packaging\windows\entrypoint.py

Write-Host "`nBuilt Windows 11 bundle at: $Root\dist\surgipdf\surgipdf.exe"
