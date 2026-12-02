# VR180Conv setup for Windows (NVIDIA GPU).
#
#   powershell -ExecutionPolicy Bypass -File setup.ps1
#   powershell -ExecutionPolicy Bypass -File setup.ps1 -Python py -TorchIndex https://download.pytorch.org/whl/cu126
#   powershell -ExecutionPolicy Bypass -File setup.ps1 -SkipModels
#
# Safe to run again: finished steps are skipped by pip and git.

param(
    [string]$Python = "python",
    [string]$TorchIndex = "https://download.pytorch.org/whl/cu128",
    [switch]$SkipModels
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# pip fails with an OSError when a PATH entry is on a drive that cannot be read (for example a
# locked BitLocker drive or a disconnected network drive), which breaks `python -m venv`.
# Drop such entries for this session only.
$env:PATH = (($env:PATH -split ";") | Where-Object {
    $_ -and (Test-Path -LiteralPath $_ -ErrorAction SilentlyContinue)
}) -join ";"

# Pinned sources (keep in step with setup.sh).
$MogeRepo = "https://github.com/microsoft/MoGe"
$MogeCommit = "74fbce054ebed49800de42d0ad0e83495065719a"
# MoGe is installed without its dependencies (it would replace the CUDA torch); utils3d_moge
# is the one it needs that requirements.txt does not bring, at the commit MoGe's pyproject.toml pins.
$Utils3d = "utils3d_moge @ git+https://github.com/EasternJournalist/utils3d-moge.git@62f09d58509485564e24d5d9f6aac9ee9ebc0c37"
$Sam2 = "git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4"
# MoGe-3's sparse refiner: FlexGEMM (pure Python on Triton) at the commit MoGe's pyproject.toml pins.
$FlexGemmRepo = "https://github.com/JeffreyXiang/FlexGEMM.git"
$FlexGemmCommit = "b2fadb29d41846c7981ade6801ffc689fae119cf"

function Invoke-Checked([string]$Exe, [string[]]$Arguments) {
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "failed (exit code $LASTEXITCODE): $Exe $($Arguments -join ' ')"
    }
}

function Write-Step([string]$Text) {
    Write-Host ""
    Write-Host "==> $Text" -ForegroundColor Cyan
}

foreach ($tool in @($Python, "git")) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "$tool was not found. Install it and add it to PATH."
    }
}

$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Step "Creating the virtual environment (.venv)"
    Invoke-Checked $Python @("-m", "venv", ".venv")
}

Write-Step "Upgrading pip"
Invoke-Checked $venvPython @("-m", "pip", "install", "--upgrade", "pip")

Write-Step "Installing torch and torchvision from $TorchIndex"
Invoke-Checked $venvPython @("-m", "pip", "install", "torch", "torchvision", "--index-url", $TorchIndex)

Write-Step "Installing requirements.txt"
Invoke-Checked $venvPython @("-m", "pip", "install", "-r", "requirements.txt")

Write-Step "Installing MoGe-3 from source ($($MogeCommit.Substring(0, 8)))"
$mogeDir = Join-Path $PSScriptRoot "third_party\MoGe"
if (-not (Test-Path (Join-Path $mogeDir ".git"))) {
    Invoke-Checked "git" @("clone", $MogeRepo, $mogeDir)
}
& git -C $mogeDir cat-file -e "$MogeCommit^{commit}" 2>$null
if ($LASTEXITCODE -ne 0) {
    Invoke-Checked "git" @("-C", $mogeDir, "fetch", "origin")
}
Invoke-Checked "git" @("-C", $mogeDir, "-c", "advice.detachedHead=false", "checkout", $MogeCommit)
Invoke-Checked $venvPython @("-m", "pip", "install", "--no-deps", "-e", $mogeDir)
Invoke-Checked $venvPython @("-m", "pip", "install", $Utils3d)

Write-Step "Installing triton-windows and FlexGEMM ($($FlexGemmCommit.Substring(0, 8)))"
Invoke-Checked $venvPython @("-m", "pip", "install", "triton-windows<3.7")
$flexDir = Join-Path $PSScriptRoot "third_party\FlexGEMM"
if (-not (Test-Path (Join-Path $flexDir ".git"))) {
    Invoke-Checked "git" @("clone", $FlexGemmRepo, $flexDir)
}
Invoke-Checked "git" @("-C", $flexDir, "-c", "advice.detachedHead=false", "checkout", $FlexGemmCommit)
Invoke-Checked $venvPython @("-m", "pip", "install", "--no-deps", "--no-build-isolation", $flexDir)

Write-Step "Installing SAM 2 without its dependencies (keeps the CUDA torch)"
$env:SAM2_BUILD_CUDA = "0"
Invoke-Checked $venvPython @("-m", "pip", "install", "--no-deps", $Sam2)

if (-not $SkipModels) {
    Write-Step "Downloading the models into models\"
    Invoke-Checked $venvPython @("-m", "tools.download_models")
}

Write-Step "Checking the GPU"
& $venvPython -c "import torch; ok = torch.cuda.is_available(); print('CUDA:', torch.cuda.get_device_name(0) if ok else 'not available'); raise SystemExit(0 if ok else 3)"
if ($LASTEXITCODE -ne 0) {
    Write-Warning "torch cannot see the GPU. Check the NVIDIA driver and -TorchIndex."
}

Write-Step "Checking OpenGL"
Invoke-Checked $venvPython @("-c", "from vr180conv import render; print('OpenGL:', render._context().info['GL_RENDERER'])")

Write-Host ""
Write-Host "Setup finished. Start the GUI with: .\.venv\Scripts\python.exe app.py" -ForegroundColor Green
