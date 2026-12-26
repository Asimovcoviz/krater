# Starts the Krater server in this window. Stop it with krater\stop.ps1 from another one.
#   powershell -ExecutionPolicy Bypass -File krater\start.ps1 [-Config FILE] [-Rocm DIR] [-Device N]
param([string]$Config = "", [string]$Rocm = "", [int]$Device = -1)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
if (-not $Rocm) { $Rocm = Join-Path $repo ".rocm" }
if (-not $Config) { $Config = Join-Path $PSScriptRoot "config.json" }
$sdk = Join-Path $Rocm "Lib\site-packages\_rocm_sdk_devel"
$exe = Join-Path $repo "bin\basalt.exe"
if (-not (Test-Path $exe)) { throw "$exe is missing. Run krater\install.ps1 first." }
if (-not (Test-Path $Config)) { throw "$Config is missing. Run krater\models.py first." }

# HIP counts every AMD GPU, and a Ryzen's integrated one often comes first. Pick the gfx1100 card and show HIP only that.
if ($Device -lt 0) {
    Remove-Item env:HIP_VISIBLE_DEVICES -ErrorAction SilentlyContinue
    $at = -1
    foreach ($line in (& "$sdk\bin\hipInfo.exe")) {
        if ($line -match "^device#\s+(\d+)") { $at = [int]$Matches[1] }
        if ($line -match "^gcnArchName:\s+gfx1100\s*$" -and $Device -lt 0) { $Device = $at }
    }
    if ($Device -lt 0) { throw "HIP sees no gfx1100 card (RX 7900 XTX, XT or GRE). Update the AMD driver, or pass -Device N." }
}
$env:HIP_VISIBLE_DEVICES = "$Device"
$env:ROCM_PATH = $sdk
$env:PATH = "$sdk\bin;$repo\bin;$env:PATH"
Set-Location $repo
Write-Host "Krater on HIP device $Device. Models load on their first request."
$ErrorActionPreference = "Continue"
& $exe serve --config $Config --python (Join-Path $repo ".venv\Scripts\python.exe")
exit $LASTEXITCODE
