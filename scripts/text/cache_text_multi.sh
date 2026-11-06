#!/usr/bin/env bash
# Fill the text cache with one Qwen process per GPU: GPU k encodes every n-th unique caption
# (text_cache.shards=n text_cache.shard=k). Already-cached captions are skipped, so it can be re-run to resume.
# Only shard 0 rewrites <cache dir>/stats.safetensors; pass text_cache.stats_captions=0 to keep the existing one.
#
# Usage (from anywhere):
#   GPUS=0,1,2,3,4,5,6 bash scripts/text/cache_text_multi.sh configs/train/t2a_1b_s20_ws_cv.yaml text_cache.stats_captions=0
#   GPUS=0,1 bash scripts/text/cache_text_multi.sh configs/train/t2a_smoke.yaml
#   tail -f outputs/text_cache/logs/t2a_1b_s20_ws_cv.shard*.log      # progress
#   pkill -f "chrome.train.cli text-cache"                            # stop all shards
#
# Output: outputs/text_cache/<encoder fingerprint hash>/, logs in outputs/text_cache/logs/<config>.shard<k>.log
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/env.sh

CONFIG="${1:?usage: GPUS=0,1 bash scripts/text/cache_text_multi.sh CONFIG [overrides...]}"
shift
IFS=, read -r -a GPU_LIST <<< "${GPUS:-0}"
N=${#GPU_LIST[@]}
LOG_DIR=outputs/text_cache/logs
NAME="$(basename "${CONFIG}" .yaml)"
mkdir -p "${LOG_DIR}"

PIDS=()
for k in "${!GPU_LIST[@]}"; do
  LOG="${LOG_DIR}/${NAME}.shard${k}.log"
  CUDA_VISIBLE_DEVICES="${GPU_LIST[$k]}" "${PYTHON}" -m chrome.train.cli text-cache "${CONFIG}" \
    text_cache.shards="${N}" text_cache.shard="${k}" "$@" > "${LOG}" 2>&1 &
  PIDS+=($!)
  echo "[cache-text-multi] shard ${k}/${N} on GPU ${GPU_LIST[$k]} pid $! → ${LOG}"
done

FAILED=0
for k in "${!PIDS[@]}"; do
  wait "${PIDS[$k]}" || { echo "[cache-text-multi] shard ${k} failed, see ${LOG_DIR}/${NAME}.shard${k}.log"; FAILED=1; }
done
exit "${FAILED}"
