#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/xz109
source /root/xz-sft/bin/activate
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 HF_HUB_DISABLE_TELEMETRY=1
MODEL=$PWD/Qwen3.5-35B-A3B-Base
mode=${1:-status}
if [ "$#" -gt 0 ]; then shift; fi
case "$mode" in
  status)
    date
    du -sh "$MODEL" /root/xz-shards /root/xz-sft
    df -h . /
    tail -n 3 download.log
    tail -n 3 setup.log | cut -c1-160
    if [ -e READY ]; then cat READY; fi
    ;;
  audit)
    python xz_sft/train.py audit --model "$MODEL" "$@"
    ;;
  probe|train|sample)
    if ! test -s READY; then echo 'Wait for READY, then check status.'; exit 2; fi
    if [ "${XZ_FLA:-1}" = 1 ] && [ -d /root/xz-fla ]; then export PYTHONPATH="/root/xz-fla${PYTHONPATH:+:$PYTHONPATH}"; fi
    python -u xz_sft/train.py "$mode" --model "$MODEL" --fast "$@"
    ;;
  batch)
    if ! test -s READY; then echo 'Wait for READY, then check status.'; exit 2; fi
    if [ "${XZ_FLA:-1}" = 1 ] && [ -d /root/xz-fla ]; then export PYTHONPATH="/root/xz-fla${PYTHONPATH:+:$PYTHONPATH}"; fi
    python -u xz_sft/sample_eval.py --model "$MODEL" "$@"
    ;;
  *) echo 'status | audit | probe | train | sample | batch'; exit 2;;
esac
