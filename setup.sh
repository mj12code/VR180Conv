#!/usr/bin/env bash
# VR180Conv setup for Linux (NVIDIA GPU).
#
#   bash setup.sh
#   PYTHON=python3.12 TORCH_INDEX=https://download.pytorch.org/whl/cu126 bash setup.sh
#   bash setup.sh --skip-models
#
# Needs: python3 with venv, git, and the OpenGL / OpenCV libraries, e.g. on Ubuntu:
#   sudo apt install python3-venv git libgl1 libegl1 libglib2.0-0
#
# Safe to run again: finished steps are skipped by pip and git.

set -euo pipefail

PYTHON="${PYTHON:-python3}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
SKIP_MODELS=0
for arg in "$@"; do
    case "$arg" in
        --skip-models) SKIP_MODELS=1 ;;
        -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
        *) echo "unknown option: $arg" >&2; exit 2 ;;
    esac
done

cd "$(dirname "$(readlink -f "$0")")"
ROOT="$(pwd)"

# Pinned sources (keep in step with setup.ps1).
MOGE_REPO="https://github.com/microsoft/MoGe"
MOGE_COMMIT="74fbce054ebed49800de42d0ad0e83495065719a"
# MoGe is installed without its dependencies (it would replace the CUDA torch); utils3d_moge
# is the one it needs that requirements.txt does not bring, at the commit MoGe's pyproject.toml pins.
UTILS3D="utils3d_moge @ git+https://github.com/EasternJournalist/utils3d-moge.git@62f09d58509485564e24d5d9f6aac9ee9ebc0c37"
SAM2="git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4"
# MoGe-3's sparse refiner: FlexGEMM (pure Python on Triton) at the commit MoGe's pyproject.toml pins.
FLEX_GEMM_REPO="https://github.com/JeffreyXiang/FlexGEMM.git"
FLEX_GEMM_COMMIT="b2fadb29d41846c7981ade6801ffc689fae119cf"

step() { printf '\n==> %s\n' "$1"; }

for tool in "$PYTHON" git; do
    command -v "$tool" >/dev/null || { echo "$tool was not found. Install it first." >&2; exit 1; }
done

if command -v ldconfig >/dev/null; then
    for lib in libEGL.so.1 libGL.so.1 libglib-2.0.so.0; do
        ldconfig -p | grep -q "$lib" || echo "warning: $lib was not found (Ubuntu: sudo apt install libgl1 libegl1 libglib2.0-0)" >&2
    done
fi

VENV_PY="$ROOT/.venv/bin/python"
if [ ! -x "$VENV_PY" ]; then
    step "Creating the virtual environment (.venv)"
    "$PYTHON" -m venv .venv || { echo "venv failed (Ubuntu: sudo apt install python3-venv)" >&2; exit 1; }
fi

step "Upgrading pip"
"$VENV_PY" -m pip install --upgrade pip

step "Installing torch and torchvision from $TORCH_INDEX"
"$VENV_PY" -m pip install torch torchvision --index-url "$TORCH_INDEX"

step "Installing requirements.txt"
"$VENV_PY" -m pip install -r requirements.txt

step "Installing MoGe-3 from source (${MOGE_COMMIT:0:8})"
MOGE_DIR="$ROOT/third_party/MoGe"
if [ ! -d "$MOGE_DIR/.git" ]; then
    git clone "$MOGE_REPO" "$MOGE_DIR"
fi
git -C "$MOGE_DIR" cat-file -e "$MOGE_COMMIT^{commit}" 2>/dev/null || git -C "$MOGE_DIR" fetch origin
git -C "$MOGE_DIR" -c advice.detachedHead=false checkout "$MOGE_COMMIT"
"$VENV_PY" -m pip install --no-deps -e "$MOGE_DIR"
"$VENV_PY" -m pip install "$UTILS3D"

step "Installing FlexGEMM (${FLEX_GEMM_COMMIT:0:8}); triton comes with torch"
FLEX_DIR="$ROOT/third_party/FlexGEMM"
if [ ! -d "$FLEX_DIR/.git" ]; then
    git clone "$FLEX_GEMM_REPO" "$FLEX_DIR"
fi
git -C "$FLEX_DIR" -c advice.detachedHead=false checkout "$FLEX_GEMM_COMMIT"
"$VENV_PY" -m pip install --no-deps --no-build-isolation "$FLEX_DIR"

step "Installing SAM 2 without its dependencies (keeps the CUDA torch)"
SAM2_BUILD_CUDA=0 "$VENV_PY" -m pip install --no-deps "$SAM2"

if [ "$SKIP_MODELS" -eq 0 ]; then
    step "Downloading the models into models/"
    "$VENV_PY" -m tools.download_models
fi

step "Checking the GPU"
"$VENV_PY" -c "import torch; ok = torch.cuda.is_available(); print('CUDA:', torch.cuda.get_device_name(0) if ok else 'not available'); raise SystemExit(0 if ok else 3)" \
    || echo "warning: torch cannot see the GPU. Check the NVIDIA driver and TORCH_INDEX." >&2

step "Checking OpenGL"
"$VENV_PY" -c "from vr180conv import render; print('OpenGL:', render._context().info['GL_RENDERER'])"

printf '\nSetup finished. Start the GUI with: bash run.sh\n'
