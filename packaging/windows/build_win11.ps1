# Build standalone Windows 11 portable app at dist\Windows\surgiPDF-Prtable\surgipdf.exe
# and package it as dist\Windows\surgiPDF-Prtable-win11.zip
$ErrorActionPreference = "Stop"

$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $Root

$VenvPyInstaller = Join-Path $Root ".venv\Scripts\pyinstaller.exe"
$VenvPip = Join-Path $Root ".venv\Scripts\pip.exe"

if (Test-Path $VenvPyInstaller) {
    $PyInstaller = $VenvPyInstaller
} elseif (Get-Command pyinstaller -ErrorAction SilentlyContinue) {
    $PyInstaller = "pyinstaller"
} elseif (Test-Path $VenvPip) {
    Write-Host "Installing PyInstaller into .venv..."
    & $VenvPip install pyinstaller
    $PyInstaller = $VenvPyInstaller
} else {
    throw "PyInstaller not found. Create .venv and install dependencies or install pyinstaller on PATH."
}

$WindowsDist = Join-Path $Root "dist\Windows"
$StageOut = Join-Path $WindowsDist "surgipdf"
$FinalOut = Join-Path $WindowsDist "surgiPDF-Prtable"
$ZipOut = Join-Path $WindowsDist "surgiPDF-Prtable-win11.zip"

if (Test-Path $StageOut) { Remove-Item -Recurse -Force $StageOut }
if (Test-Path $FinalOut) { Remove-Item -Recurse -Force $FinalOut }
if (Test-Path $ZipOut) { Remove-Item -Force $ZipOut }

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

Write-Host "`nCompressing $FinalOut -> $ZipOut..."
Compress-Archive -Path $FinalOut -DestinationPath $ZipOut -CompressionLevel Optimal -Force

Write-Host "`nBuilt Windows 11 portable app at: $FinalOut\surgipdf.exe"
Write-Host "Created downloadable zip at:      $ZipOut"
