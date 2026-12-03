# Register SurgiPDF > max, balanced in Windows 11 right-click menu (HKCU)
$ErrorActionPreference = "Stop"

$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$DistExe = Join-Path $Root "dist\surgipdf\surgipdf.exe"
$VenvExe = Join-Path $Root ".venv\Scripts\surgipdf.exe"

if (Test-Path $DistExe) {
    & $DistExe --install-context-menu
} elseif (Test-Path $VenvExe) {
    & $VenvExe --install-context-menu
} else {
    throw "Could not find surgipdf.exe in dist\surgipdf or .venv\Scripts. Run build_win11.ps1 first."
}
