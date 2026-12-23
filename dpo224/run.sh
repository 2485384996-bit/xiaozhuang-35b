#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
PY="${XZ_PYTHON:-/root/xz-sft/bin/python}"
case "${1:-check}" in
 check) "$PY" -u prepare.py && CUDA_VISIBLE_DEVICES="" "$PY" -u smoke.py ;;
 probe|train|resume) exec "$PY" -u dpo.py "$@" ;;
 *) exit 2 ;;
esac
