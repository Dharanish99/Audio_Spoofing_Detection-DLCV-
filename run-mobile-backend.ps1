param(
    [int]$Port = 8000
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $projectRoot

$activeNetwork = Get-NetIPConfiguration |
    Where-Object { $_.IPv4DefaultGateway -and $_.NetAdapter.Status -eq 'Up' } |
    Select-Object -First 1
$laptopIp = $activeNetwork.IPv4Address.IPAddress
if (-not $laptopIp) {
    throw 'Could not find an active network IPv4 address. Connect the laptop to Wi-Fi and try again.'
}

$venvPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
$pythonExe = if (Test-Path $venvPython) { $venvPython } else { 'python' }

Write-Host "Phone API: http://${laptopIp}:${Port}"
Write-Host 'Keep this terminal open. Connect the phone to the same Wi-Fi network.'
& $pythonExe -m uvicorn backend.main:app --host $laptopIp --port $Port
