# Starts the local OneJev1.6-0.8B decision server for Benson on Windows.
# First run creates .venv, installs onnxruntime/tokenizers/numpy and downloads the ~1 GB ONNX model.
#
#   .\start.ps1                 # http://127.0.0.1:8000/v1/systemone
#   .\start.ps1 -Port 8010
param(
    [int]$Port = 8000,
    [string]$HostAddress = "127.0.0.1",
    [int]$Threads = 0,
    [switch]$SkipDownload
)

$ErrorActionPreference = "Stop"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Here

$Venv = Join-Path $Here ".venv"
$Python = Join-Path $Venv "Scripts\python.exe"
if (-not (Test-Path $Python)) {
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        Write-Host "Creating .venv with uv..." -ForegroundColor Cyan
        uv venv $Venv
        uv pip install --python $Python -r (Join-Path $Here "requirements.txt")
    }
    elseif (Get-Command python -ErrorAction SilentlyContinue) {
        Write-Host "Creating .venv with python..." -ForegroundColor Cyan
        python -m venv $Venv
        & $Python -m pip install --upgrade pip
        & $Python -m pip install -r (Join-Path $Here "requirements.txt")
    }
    else {
        throw "Neither uv nor python was found on PATH. Install Python 3.10+ or uv first."
    }
}

$ModelOnnx = Join-Path $Here "model\model.onnx"
if (-not $SkipDownload -and -not (Test-Path $ModelOnnx)) {
    Write-Host "Downloading the OneJev1.6-0.8B ONNX int8 model (~1 GB)..." -ForegroundColor Cyan
    & $Python (Join-Path $Here "download_model.py")
}

$ServerArgs = @((Join-Path $Here "server.py"), "--host", $HostAddress, "--port", "$Port")
if ($Threads -gt 0) { $ServerArgs += @("--threads", "$Threads") }
Write-Host "Starting OneJev local server on http://${HostAddress}:${Port}/v1/systemone" -ForegroundColor Green
Write-Host "Keep this window open while Benson uses the OneJev (local) helper model. Press Ctrl+C to stop."
& $Python @ServerArgs
