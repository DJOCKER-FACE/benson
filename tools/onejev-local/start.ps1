# Starts the local OneJev1.6-0.8B decision server by hand (Benson starts and stops it by itself when
# Settings -> Helper model -> OneJev (local) is selected; this script is for testing or for another client).
#
# Runs the OFFICIAL OmniJev/OneJev1.6-0.8B checkpoint (full multimodal model, ~1.7 GB, BF16) on the CPU through
# Transformers. First run creates the shared runtime venv, installs torch/transformers and downloads the model into
# %LOCALAPPDATA%\Benson\Models\OneJev\OneJev1.6-0.8B - the same places the Benson app uses.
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

$LocalAppData = [Environment]::GetFolderPath("LocalApplicationData")
$RuntimeRoot = Join-Path $LocalAppData "Benson\Runtime\onejev"
$Venv = Join-Path $RuntimeRoot "venv"
$ModelDir = Join-Path $LocalAppData "Benson\Models\OneJev\OneJev1.6-0.8B"
$Python = Join-Path $Venv "Scripts\python.exe"

if (-not (Test-Path $Python)) {
    New-Item -ItemType Directory -Force -Path $RuntimeRoot | Out-Null
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        Write-Host "Creating the OneJev runtime venv with uv..." -ForegroundColor Cyan
        uv venv $Venv --python 3.12
        uv pip install --python $Python -r (Join-Path $Here "requirements.txt")
    }
    elseif (Get-Command python -ErrorAction SilentlyContinue) {
        Write-Host "Creating the OneJev runtime venv with python..." -ForegroundColor Cyan
        python -m venv $Venv
        & $Python -m pip install --upgrade pip
        & $Python -m pip install -r (Join-Path $Here "requirements.txt")
    }
    else {
        throw "Neither uv nor python was found on PATH. Install Python 3.10+ or uv first."
    }
}

$Weight = Join-Path $ModelDir "model.safetensors"
if (-not $SkipDownload -and -not (Test-Path $Weight)) {
    Write-Host "Downloading the official OmniJev/OneJev1.6-0.8B model (~1.7 GB) into $ModelDir..." -ForegroundColor Cyan
    & $Python (Join-Path $Here "download_model.py") --model-dir $ModelDir
}

$ServerArgs = @((Join-Path $Here "server.py"), "--host", $HostAddress, "--port", "$Port", "--model-dir", $ModelDir)
if ($Threads -gt 0) { $ServerArgs += @("--threads", "$Threads") }
Write-Host "Starting OneJev local server on http://${HostAddress}:${Port}/v1/systemone" -ForegroundColor Green
Write-Host "Keep this window open while it runs. Press Ctrl+C to stop."
& $Python @ServerArgs
