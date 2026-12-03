# Build standalone Windows 11 portable app at dist\Windows\surgiPDF-Prtable\surgipdf.exe
$ErrorActionPreference = "Stop"

$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $Root

$PyInstaller = Join-Path $Root ".venv\Scripts\pyinstaller.exe"
if (-not (Test-Path $PyInstaller)) {
    Write-Host "Installing PyInstaller into .venv..."
    & (Join-Path $Root ".venv\Scripts\pip.exe") install pyinstaller
}

$WindowsDist = Join-Path $Root "dist\Windows"
$StageOut = Join-Path $WindowsDist "surgipdf"
$FinalOut = Join-Path $WindowsDist "surgiPDF-Prtable"

if (Test-Path $StageOut) { Remove-Item -Recurse -Force $StageOut }
if (Test-Path $FinalOut) { Remove-Item -Recurse -Force $FinalOut }

& $PyInstaller `
    --noconfirm `
    --clean `
    --name surgipdf `
    --distpath "$WindowsDist" `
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

Move-Item -Path $StageOut -Destination $FinalOut

Write-Host "`nBuilt Windows 11 portable app at: $FinalOut\surgipdf.exe"
