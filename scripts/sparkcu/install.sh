#!/usr/bin/env bash
# Build spark.cu at the pinned commit and fetch its EAGLE-3 drafter (~209 MB).
# Needs CUDA 13 (nvcc), g++, git, and either `hf` CLI or `curl`.
#   SPARKCU_HOME=~/sparkcu ./scripts/sparkcu/install.sh
set -euo pipefail
R=${SPARKCU_HOME:-$HOME/sparkcu}; C=81b3420689d0e4945040058adf6470c7bc81ddcb
export PATH=${CUDA_BIN:-/usr/local/cuda-13.0/bin}:$PATH
mkdir -p "$R/models" "$R/logs"
[ -d "$R/src/.git" ] || git clone https://github.com/andginja/spark.cu.git "$R/src"
git -C "$R/src" fetch origin
git -C "$R/src" checkout -q "$C"
make -C "$R/src" -j"${JOBS:-2}"          # low JOBS on purpose: safe to build while another model is serving
if command -v hf >/dev/null 2>&1; then
  hf download andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap eagle3_v10_crown.safetensors --revision e325da65 --local-dir "$R/models"
else
  curl -fL -C - "https://huggingface.co/andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap/resolve/e325da65/eagle3_v10_crown.safetensors" \
    -o "$R/models/eagle3_v10_crown.safetensors"
fi
echo "760af9a92dc1ac49bbf34ac25b2d731f22c55d23125049b877b6d2e655bd19d3  $R/models/eagle3_v10_crown.safetensors" | sha256sum -c
echo "done. Next: ./scripts/sparkcu/start.sh"
