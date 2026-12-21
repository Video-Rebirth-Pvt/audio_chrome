#!/usr/bin/env bash
# One-click 8-GPU two-stage speaker-purity & Target-Guided cleaning for CoT-TTS ZH + EN refs.
#
# Phase 1   : Deduplicated 8-shard WavLM-Large + ECAPA-TDNN sliding-window scan (2s win / 1s hop)
#             over all unique `ref_path` clips (~350k unique refs, resumable).
#             Cleanly separates ~67% pure single-speaker refs from ~33% multi-speaker/non-stationary refs.
# Phase 1.5 : 8-shard Target-Guided verification over ONLY the ~33% multi-speaker refs (~114k unique
#             refs / ~410k target-ref pairs, grouped by ref_path so each ref is embedded once, ~8-10 min):
#             embeds each row's `target` audio and locates the longest contiguous pure sub-span in `ref`
#             that genuinely matches `target` (win_sim >= 0.45, mean_sim >= 0.50, intra_sim >= 0.25, >= 3.0s).
# Phase 2   : Tag both manifests into `outputs/data/ref_emo_v6/cot_{zh,en}_pure.jsonl`:
#               - clean_single / short_ok       -> kept full (ref_start=0, ref_end=0)
#               - multi + target-guided rescued -> locked to target-verified tg_span [ref_start, ref_end]
#               - multi + target-guided rejected (or silent/error) -> ref_path cleared (text-only emotion row)
# Phase 3   : Force-rebuild ONLY the 2 clean CoT indexes (`cot_zh_ref_emo_pure`, `cot_en_ref_emo_pure`)
#             for `configs/train/t2a_10b_s20_v6_ref_allmodal.yaml` (reuses all other 21 indexes).
#
# Executable commands:
#   # Full 8-GPU run on Pod (Stage 1 + Stage 1.5 Target-Guided + Tag + Rebuild 2 CoT indexes; resumable):
#   bash scripts/data/clean_cot_purity_8gpu.sh
#
#   # Skip Stage 1 (if cot_shard*.jsonl already completed) and run Target-Guided + Tag + Index:
#   bash scripts/data/clean_cot_purity_8gpu.sh --skip-stage1
#
#   # Tag + Rebuild 2 CoT indexes only (if Stage-1 & Stage-2 shards already completed):
#   bash scripts/data/clean_cot_purity_8gpu.sh --tag-only
#
#   # Custom GPU list (e.g. 4 GPUs):
#   bash scripts/data/clean_cot_purity_8gpu.sh --gpus 0,1,2,3
#
#   # Skip Phase 3 index build (scan + target-guided + tag only):
#   bash scripts/data/clean_cot_purity_8gpu.sh --skip-index
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/env.sh

count_jsonl_lines() {
  local total=0 f n
  for f in "$@"; do
    if [[ -f "${f}" ]]; then
      n=$(wc -l < "${f}" 2>/dev/null || echo 0)
      total=$((total + n))
    fi
  done
  echo "${total}"
}

GPUS="0,1,2,3,4,5,6,7"
OUT_DIR="outputs/data/ref_emo_v6"
COT_ZH="outputs/data/ref_emo_chrome/cot_zh.jsonl"
COT_EN="outputs/data/ref_emo_chrome/cot_en.jsonl"
MIN_PURE_DUR="3.0"
TG_WIN_THRESH="0.45"
TG_MEAN_THRESH="0.50"
SKIP_STAGE1=0
SKIP_TG=0
DROP_MULTI_REF=0
SKIP_INDEX=0
LIMIT=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus)           GPUS="${2:?}"; shift 2 ;;
    --out-dir)        OUT_DIR="${2:?}"; shift 2 ;;
    --min-pure-dur)   MIN_PURE_DUR="${2:?}"; shift 2 ;;
    --tg-win-thresh)  TG_WIN_THRESH="${2:?}"; shift 2 ;;
    --tg-mean-thresh) TG_MEAN_THRESH="${2:?}"; shift 2 ;;
    --limit)          LIMIT="${2:?}"; shift 2 ;;
    --skip-stage1)    SKIP_STAGE1=1; shift ;;
    --skip-tg)        SKIP_TG=1; shift ;;
    --tag-only)       SKIP_STAGE1=1; SKIP_TG=1; shift ;;
    --drop-multi-ref) DROP_MULTI_REF=1; SKIP_TG=1; shift ;;
    --skip-index)     SKIP_INDEX=1; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

IFS=',' read -r -a GPU_ARR <<< "${GPUS}"
NUM_SHARDS="${#GPU_ARR[@]}"
PURITY_DIR="${OUT_DIR}/purity"
LOG_DIR="${PURITY_DIR}/logs"
mkdir -p "${LOG_DIR}"

SIDECARS=()
for ((i = 0; i < NUM_SHARDS; i++)); do
  SIDECARS+=(--sidecar "${PURITY_DIR}/cot_shard${i}.jsonl")
done

EXTRA_ARGS=()
[[ -n "${LIMIT}" ]] && EXTRA_ARGS+=(--limit "${LIMIT}")

echo "[clean_cot_purity] GPUs=${GPUS} (${NUM_SHARDS} shards) | out=${OUT_DIR} | min_pure_dur=${MIN_PURE_DUR}s | tg=(win>=${TG_WIN_THRESH}, mean>=${TG_MEAN_THRESH})"

# ------------------------------------------------------------------------------
# Phase 1: Stage-1 Sliding-Window Self-Consistency Scan (resumable)
# ------------------------------------------------------------------------------
if [[ "${SKIP_STAGE1}" -eq 0 ]]; then
  echo "[clean_cot_purity] === Phase 1: Parallel Sliding-Window Scan (${NUM_SHARDS} GPUs, --resume) ==="
  PIDS=()
  for ((i = 0; i < NUM_SHARDS; i++)); do
    gpu="${GPU_ARR[$i]}"
    shard_out="${PURITY_DIR}/cot_shard${i}.jsonl"
    log_file="${LOG_DIR}/shard${i}_gpu${gpu}.log"
    echo "[clean_cot_purity] launching stage1 shard ${i}/${NUM_SHARDS} on GPU ${gpu} -> ${shard_out} (log: ${log_file})"
    CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON}" -m chrome.data.speaker_purity \
      --input "${COT_ZH}" \
      --input "${COT_EN}" \
      --path-field ref_path \
      --min-dur 3.0 \
      --device cuda \
      --num-shards "${NUM_SHARDS}" \
      --shard-index "${i}" \
      --resume \
      "${EXTRA_ARGS[@]}" \
      --out "${shard_out}" \
      >"${log_file}" 2>&1 &
    PIDS+=("$!")
  done

  START_TS=$(date +%s)
  BASE_LINES=$(count_jsonl_lines "${PURITY_DIR}"/cot_shard*.jsonl)
  while true; do
    alive=0
    for pid in "${PIDS[@]}"; do
      if kill -0 "${pid}" 2>/dev/null; then
        alive=$((alive + 1))
      fi
    done
    done_lines=$(count_jsonl_lines "${PURITY_DIR}"/cot_shard*.jsonl)
    delta=$((done_lines - BASE_LINES))
    [[ "${delta}" -lt 0 ]] && delta=0
    now_ts=$(date +%s)
    elapsed=$((now_ts - START_TS))
    rate=$(awk -v d="${delta}" -v e="${elapsed}" 'BEGIN { printf "%.1f", (e > 0 ? d / e : 0) }')
    echo "[clean_cot_purity] [Stage1] alive=${alive}/${NUM_SHARDS} | scanned=${done_lines} clips (+${delta} this run) | rate=${rate} clips/s | elapsed=${elapsed}s"
    if [[ "${alive}" -eq 0 ]]; then
      break
    fi
    sleep 15
  done

  FAILED=0
  for ((i = 0; i < NUM_SHARDS; i++)); do
    if ! wait "${PIDS[$i]}"; then
      echo "[clean_cot_purity] ERROR: stage1 shard ${i} failed (see ${LOG_DIR}/shard${i}_gpu${GPU_ARR[$i]}.log):" >&2
      tail -n 20 "${LOG_DIR}/shard${i}_gpu${GPU_ARR[$i]}.log" >&2 || true
      FAILED=1
    fi
  done
  [[ "${FAILED}" -ne 0 ]] && exit 1
else
  echo "[clean_cot_purity] === Phase 1 skipped (--skip-stage1); reusing existing ${PURITY_DIR}/cot_shard*.jsonl ==="
fi

# Collect all existing Stage-1 sidecars (supports differing shard counts when --skip-stage1 is used).
ALL_STAGE1_SIDECARS=()
for f in "${PURITY_DIR}"/cot_shard*.jsonl; do
  [[ -f "${f}" ]] && ALL_STAGE1_SIDECARS+=(--sidecar "${f}")
done
if [[ "${#ALL_STAGE1_SIDECARS[@]}" -eq 0 ]]; then
  echo "[clean_cot_purity] ERROR: no Stage-1 sidecar files found in ${PURITY_DIR}/cot_shard*.jsonl" >&2
  exit 1
fi

# ------------------------------------------------------------------------------
# Phase 1.5: Stage-2 Target-Guided Multi-Speaker Verification (resumable)
# ------------------------------------------------------------------------------
TG_SIDECARS=()
if [[ "${SKIP_TG}" -eq 0 ]]; then
  echo "[clean_cot_purity] === Phase 1.5: Target-Guided Multi-Speaker Span Verification (${NUM_SHARDS} GPUs, --resume) ==="
  TG_PIDS=()
  for ((i = 0; i < NUM_SHARDS; i++)); do
    gpu="${GPU_ARR[$i]}"
    tg_out="${PURITY_DIR}/cot_tg_shard${i}.jsonl"
    tg_log="${LOG_DIR}/tg_shard${i}_gpu${gpu}.log"
    TG_SIDECARS+=(--tg-sidecar "${tg_out}")
    echo "[clean_cot_purity] launching target-guided shard ${i}/${NUM_SHARDS} on GPU ${gpu} -> ${tg_out} (log: ${tg_log})"
    CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON}" -m chrome.data.speaker_purity \
      --target-guided \
      --input "${COT_ZH}" \
      --input "${COT_EN}" \
      --path-field ref_path \
      --target-field path \
      "${ALL_STAGE1_SIDECARS[@]}" \
      --tg-win-thresh "${TG_WIN_THRESH}" \
      --tg-mean-thresh "${TG_MEAN_THRESH}" \
      --min-pure-dur "${MIN_PURE_DUR}" \
      --device cuda \
      --num-shards "${NUM_SHARDS}" \
      --shard-index "${i}" \
      --resume \
      "${EXTRA_ARGS[@]}" \
      --out "${tg_out}" \
      >"${tg_log}" 2>&1 &
    TG_PIDS+=("$!")
  done

  START_TS=$(date +%s)
  BASE_TG=$(count_jsonl_lines "${PURITY_DIR}"/cot_tg_shard*.jsonl)
  while true; do
    alive=0
    for pid in "${TG_PIDS[@]}"; do
      if kill -0 "${pid}" 2>/dev/null; then
        alive=$((alive + 1))
      fi
    done
    done_tg=$(count_jsonl_lines "${PURITY_DIR}"/cot_tg_shard*.jsonl)
    delta=$((done_tg - BASE_TG))
    [[ "${delta}" -lt 0 ]] && delta=0
    now_ts=$(date +%s)
    elapsed=$((now_ts - START_TS))
    rate=$(awk -v d="${delta}" -v e="${elapsed}" 'BEGIN { printf "%.1f", (e > 0 ? d / e : 0) }')
    echo "[clean_cot_purity] [Stage2-TG] alive=${alive}/${NUM_SHARDS} | resolved=${done_tg} pairs (+${delta} this run) | rate=${rate} pairs/s | elapsed=${elapsed}s"
    if [[ "${alive}" -eq 0 ]]; then
      break
    fi
    sleep 15
  done

  FAILED=0
  for ((i = 0; i < NUM_SHARDS; i++)); do
    if ! wait "${TG_PIDS[$i]}"; then
      echo "[clean_cot_purity] ERROR: target-guided shard ${i} failed (see ${LOG_DIR}/tg_shard${i}_gpu${GPU_ARR[$i]}.log):" >&2
      tail -n 20 "${LOG_DIR}/tg_shard${i}_gpu${GPU_ARR[$i]}.log" >&2 || true
      FAILED=1
    fi
  done
  [[ "${FAILED}" -ne 0 ]] && exit 1
fi

# Collect all existing Stage-2 Target-Guided sidecars (supports --tag-only after background completion).
if [[ "${DROP_MULTI_REF}" -eq 0 ]]; then
  TG_SIDECARS=()
  for f in "${PURITY_DIR}"/cot_tg_shard*.jsonl; do
    [[ -f "${f}" ]] && TG_SIDECARS+=(--tg-sidecar "${f}")
  done
fi

# ------------------------------------------------------------------------------
# Phase 2: Tag cot_zh_pure.jsonl & cot_en_pure.jsonl
# ------------------------------------------------------------------------------
echo "[clean_cot_purity] === Phase 2: Tagging cot_zh_pure.jsonl & cot_en_pure.jsonl ==="
TAG_EXTRA=()
if [[ "${#TG_SIDECARS[@]}" -gt 0 ]]; then
  TAG_EXTRA+=("${TG_SIDECARS[@]}")
elif [[ "${DROP_MULTI_REF}" -eq 1 ]]; then
  TAG_EXTRA+=(--drop-multi-ref)
fi

"${PYTHON}" -m chrome.data.speaker_purity \
  --tag-manifest "${COT_ZH}" \
  --path-field ref_path \
  --target-field path \
  --min-pure-dur "${MIN_PURE_DUR}" \
  "${ALL_STAGE1_SIDECARS[@]}" \
  "${TAG_EXTRA[@]}" \
  --out "${OUT_DIR}/cot_zh_pure.jsonl"

"${PYTHON}" -m chrome.data.speaker_purity \
  --tag-manifest "${COT_EN}" \
  --path-field ref_path \
  --target-field path \
  --min-pure-dur "${MIN_PURE_DUR}" \
  "${ALL_STAGE1_SIDECARS[@]}" \
  "${TAG_EXTRA[@]}" \
  --out "${OUT_DIR}/cot_en_pure.jsonl"

# ------------------------------------------------------------------------------
# Phase 3: Rebuild ONLY the 2 clean CoT indexes
# ------------------------------------------------------------------------------
if [[ "${SKIP_INDEX}" -eq 0 ]]; then
  echo "[clean_cot_purity] === Phase 3: Rebuilding clean CoT indexes for v6 config ==="
  bash scripts/data/build_index.sh \
    --config configs/train/t2a_10b_s20_v6_ref_allmodal.yaml \
    data.only='[cot_zh_ref_emo_pure,cot_en_ref_emo_pure]' \
    data.build.force=true \
    data.build.workers=64
fi

echo "[clean_cot_purity] ALL DONE! Ready to launch:"
echo "  bash scripts/train/train_t2a.sh configs/train/t2a_10b_s20_v6_ref_allmodal.yaml"
