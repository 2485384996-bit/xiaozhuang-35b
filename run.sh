#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUTF8=1
if [[ "${1:-}" == "install" ]]; then
  python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
  python -m pip install -r requirements.txt
  exit 0
fi
exec python -u train.py "$@"
