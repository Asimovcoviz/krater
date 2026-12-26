# Stops the Krater server of this folder. It unloads the model first, so that open conversations reach the disk cache.
param([int]$Port = 0)
$repo = Split-Path -Parent $PSScriptRoot
if ($Port -eq 0) {
    $config = Join-Path $PSScriptRoot "config.json"
    $Port = if (Test-Path $config) { (Get-Content $config -Raw | ConvertFrom-Json).server.port } else { 8085 }
}
try {
    Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:$Port/v1/unload" -ContentType "application/json" -Body "{}" -TimeoutSec 60 | Out-Null
} catch { Write-Host "The server did not answer on port $Port." }
$mine = Get-CimInstance Win32_Process | Where-Object {
    $_.CommandLine -and $_.CommandLine.IndexOf($repo, [StringComparison]::OrdinalIgnoreCase) -ge 0 -and
    ($_.Name -like "basalt*.exe" -or ($_.Name -like "python*.exe" -and $_.CommandLine -notmatch "krater[\\/](models|bench|\w+_drafter)\.py"))
}
foreach ($p in $mine) { Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue }
Write-Host "Krater stopped ($(@($mine).Count) processes)."
