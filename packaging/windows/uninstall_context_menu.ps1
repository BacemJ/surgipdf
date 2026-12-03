# Remove SurgiPDF entries from Windows 11 right-click menu (HKCU)
$ErrorActionPreference = "Stop"

$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$DistExe = Join-Path $Root "dist\Windows\surgiPDF-Prtable\surgipdf.exe"
$VenvExe = Join-Path $Root ".venv\Scripts\surgipdf.exe"

if (Test-Path $DistExe) {
    & $DistExe --uninstall-context-menu
} elseif (Test-Path $VenvExe) {
    & $VenvExe --uninstall-context-menu
} else {
    & (Join-Path $Root ".venv\Scripts\python.exe") -m surgipdf.cli --uninstall-context-menu
}
