#!/usr/bin/env bash
# One-time setup (needs network): GPU libraries TensorFlow 2.15 lacks in this venv.
# They go in vendor/tf-cuda, NOT into the venv: installing cuDNN 8 there would
# replace the cuDNN 9 that PyTorch/Demucs needs.
set -euo pipefail
cd "$(dirname "$0")/.."
uv pip install --python .venv/bin/python --target vendor/tf-cuda --no-deps \
  "nvidia-cudnn-cu12==8.9.2.26" "nvidia-cuda-nvcc-cu12==12.3.107"
