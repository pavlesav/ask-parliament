# Start the public demo on this PC: Qdrant, the API (with a daily question limit) and the UI.
# The API and UI each get a minimised window; close those windows to stop the demo.
# The public address is a Tailscale Funnel to port 8501, set up once and kept across restarts:
#   tailscale funnel --bg http://127.0.0.1:8501        (off: tailscale funnel --https=443 off)
#
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\serve_demo.ps1 [-DailyLimit 100]
param([int]$DailyLimit = 100)

$repo = Split-Path $PSScriptRoot -Parent
$python = Join-Path $repo ".venv\Scripts\python.exe"

if (Get-NetTCPConnection -State Listen -LocalPort 8000, 8501 -ErrorAction SilentlyContinue) {
    Write-Host "Port 8000 or 8501 is already in use: the demo is probably running."
    exit 1
}

docker info *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Starting Docker Desktop..."
    Start-Process "$env:ProgramFiles\Docker\Docker\Docker Desktop.exe"
    $tries = 0
    do { Start-Sleep 3; docker info *> $null; $tries++ } while ($LASTEXITCODE -ne 0 -and $tries -lt 60)
}
docker start qdrant | Out-Null
if ($LASTEXITCODE -ne 0) { Write-Host "Could not start the qdrant container."; exit 1 }

$env:QDRANT_URL = "http://localhost:6333"
$env:ASK_PARLIAMENT_DAILY_LIMIT = "$DailyLimit"
$env:API_URL = "http://localhost:8000"
$env:PYTHONUTF8 = "1"

Start-Process $python -WorkingDirectory $repo -WindowStyle Minimized -ArgumentList `
    "-m uvicorn ask_parliament.api:app --host 127.0.0.1 --port 8000"
Start-Process $python -WorkingDirectory $repo -WindowStyle Minimized -ArgumentList `
    "-m streamlit run app.py --server.port 8501 --server.address 127.0.0.1 --server.headless true --client.toolbarMode viewer --client.showErrorDetails none --browser.gatherUsageStats false"

Write-Host "Loading the models (up to a minute or two)..."
foreach ($i in 1..90) {
    try {
        Invoke-RestMethod http://127.0.0.1:8000/health -TimeoutSec 2 | Out-Null
        Write-Host "Ready: http://localhost:8501 (limit: $DailyLimit questions a day)"
        exit 0
    } catch { Start-Sleep 2 }
}
Write-Host "The API did not come up. Look at its window for the error."
exit 1
