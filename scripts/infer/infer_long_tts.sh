#!/usr/bin/env bash
# Long-form (hour-scale) Chrome-10B TTS wrapper (Plan A: semantic chunking + locked Anchor Ref + streaming stitch).
# Zero-invasive: wraps existing T2APipeline without touching any training/model code.
#
# Executable examples:
#
# 1) Dry-run chunk & duration plan on CPU (no GPU needed):
#   bash scripts/infer/infer_long_tts.sh --plan-only \
#     --text-file novel_ch1.txt --caption-prefix "[Chinese][Mandarin]" \
#     --out outputs/infer/long_tts/ch1.wav
#
# 2) Single-GPU long TTS with locked 6s Anchor Ref + ref_rate calibration (v7 recommended):
#   bash scripts/infer/infer_long_tts.sh --gpu 0 \
#     --ckpt outputs/train/t2a_10b_s20_v7_ref_multilang \
#     --text-file novel_ch1.txt \
#     --caption-prefix "[Chinese][Mandarin]" \
#     --ref-audio ref_speaker.wav --ref-text "这是参考音频里说的话。" \
#     --cfg 2.0 --cfg-ref 3.5 --steps 50 --batch 4 \
#     --out outputs/infer/long_tts/ch1.wav
#
# 3) Multi-GPU parallel hour-scale audiobook (e.g. 4 GPUs + resume + FLAC streaming output):
#   bash scripts/infer/infer_long_tts.sh --gpus 0,1,2,3 \
#     --ckpt outputs/train/t2a_10b_s20_v7_ref_multilang \
#     --text-file book_1h.txt \
#     --caption-prefix "[Chinese][Mandarin]" \
#     --ref-audio ref_speaker.wav \
#     --cfg 2.0 --cfg-ref 3.5 --steps 50 --batch 4 --resume \
#     --out outputs/infer/long_tts/book_1h.flac
#
# 4) Pure-text (no ref) long narration (uses --cfg-no-ref 3.5 automatically):
#   bash scripts/infer/infer_long_tts.sh --gpu 0 \
#     --ckpt outputs/train/t2a_10b_s20_v7_ref_multilang \
#     --text-file story_en.txt \
#     --caption-prefix "[English][American][Male][Adult]" \
#     --cfg-no-ref 3.5 --steps 50 --batch 4 \
#     --out outputs/infer/long_tts/story_en.wav
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/env.sh

GPUS=""
ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu)
      GPUS="${2:?--gpu needs a device id}"
      shift 2
      ;;
    --gpu=*)
      GPUS="${1#*=}"
      shift
      ;;
    --gpus)
      GPUS="${2:?--gpus needs comma-separated device ids, e.g. 0,1,2,3}"
      shift 2
      ;;
    --gpus=*)
      GPUS="${1#*=}"
      shift
      ;;
    *)
      ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ ${#ARGS[@]} -eq 0 ]]; then
  "${PYTHON}" -m chrome.pipeline.long_tts --help
  exit 1
fi

# Single-GPU or CPU (--plan-only / --merge-only) path
if [[ -z "${GPUS}" || "${GPUS}" != *,* ]]; then
  if [[ -n "${GPUS}" ]]; then
    export CUDA_VISIBLE_DEVICES="${GPUS}"
  fi
  exec "${PYTHON}" -m chrome.pipeline.long_tts "${ARGS[@]}"
fi

# Multi-GPU sharded parallel inference followed by O(1)-memory streaming stitch
IFS=',' read -r -a GPU_LIST <<< "${GPUS}"
NUM_SHARDS="${#GPU_LIST[@]}"
echo "[infer_long_tts] launching ${NUM_SHARDS} shards on GPUs: ${GPUS}"

PIDS=()
for idx in "${!GPU_LIST[@]}"; do
  gpu="${GPU_LIST[$idx]}"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON}" -m chrome.pipeline.long_tts \
    "${ARGS[@]}" --shard-id "${idx}" --num-shards "${NUM_SHARDS}" --no-merge &
  PIDS+=("$!")
done

FAIL=0
for pid in "${PIDS[@]}"; do
  if ! wait "${pid}"; then
    FAIL=1
  fi
done
if [[ "${FAIL}" -ne 0 ]]; then
  echo "[infer_long_tts] ERROR: one or more GPU shards failed; re-run with --resume to continue." >&2
  exit 1
fi

echo "[infer_long_tts] all ${NUM_SHARDS} shards complete; stitching final audio..."
"${PYTHON}" -m chrome.pipeline.long_tts "${ARGS[@]}" --merge-only
