#!/usr/bin/env bash
# End-to-end Reference-Audio + Emotion + Quality + ASR preview evaluator for Chrome T2A.
#
# Runs:
#   1) Qwen3-ASR intelligibility (chrome.eval.asr_preview in qwen3-asr env, unless --no-asr)
#   2) Speaker SIM-o / SIM-gain (WavLM-SV), Prompt-Text Leak, TorchScript DNSMOS, Prosody/Cross-Emo
#      F0 & RMS disentanglement span, TensorBoard ref_eval_log.jsonl, trend plots, and interactive
#      side-by-side HTML review page (review_step_XXXXXXX.html) in the main h3-train env.
#
# Executable commands:
#   # 1. Score all existing steps of a run (one-shot, GPU 0)
#   CUDA_VISIBLE_DEVICES=0 bash scripts/eval/ref_emo_preview.sh outputs/train/t2a_10b_s20_v5_ref_emo_full
#   # 2. Live --watch daemon alongside training (auto-updates TensorBoard ref_eval/* + HTML reviews)
#   CUDA_VISIBLE_DEVICES=0 nohup bash scripts/eval/ref_emo_preview.sh outputs/train/t2a_10b_s20_v5_ref_emo_full --watch \
#     > outputs/train/t2a_10b_s20_v5_ref_emo_full/ref_eval_watch.log 2>&1 &
#   # 3. Score a read-only run dir into a separate writable report directory (CPU or GPU)
#   bash scripts/eval/ref_emo_preview.sh outputs/train/t2a_10b_s20_ref_emo_full/20261202_081356 \
#     --no-asr --out-dir outputs/eval/ref_emo_v4_1k --device cpu
#   # 4. Custom speaker / emotion models
#   SV_MODEL=/path/to/wavlm-base-plus-sv EMO_MODEL=/path/to/emo_ckpt \
#     CUDA_VISIBLE_DEVICES=0 bash scripts/eval/ref_emo_preview.sh outputs/train/t2a_10b_s20_v5_ref_emo_full
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/env.sh

RUN="${1:?usage: ref_emo_preview.sh <run_dir|family_dir> [--watch] [--no-asr] [--steps N ...] [--out-dir DIR] [args...]}"
shift

RUN_ASR=1
WATCH=0
INTERVAL=120
PASSTHRU=()
ASR_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-asr)
      RUN_ASR=0
      shift
      ;;
    --watch)
      WATCH=1
      shift
      ;;
    --interval)
      INTERVAL="${2:?--interval needs a value}"
      PASSTHRU+=("$1" "$2")
      shift 2
      ;;
    --steps)
      PASSTHRU+=("$1")
      ASR_ARGS+=("$1")
      shift
      while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do
        PASSTHRU+=("$1")
        ASR_ARGS+=("$1")
        shift
      done
      ;;
    --force)
      PASSTHRU+=("$1")
      ASR_ARGS+=("$1")
      shift
      ;;
    *)
      PASSTHRU+=("$1")
      shift
      ;;
  esac
done

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
ASR_PYTHON="${ASR_PYTHON:-$(resolve_env_python qwen3-asr || true)}"
ASR_MODEL="$(resolve_user_path "${ASR_MODEL:-${USER_ROOT}/1_CODE/ASR/QWEN3ASR/Qwen3-ASR/Qwen3-ASR-1.7B}")"
SV_MODEL="${SV_MODEL:-microsoft/wavlm-base-plus-sv}"
EMO_MODEL="${EMO_MODEL:-}"

run_once() {
  if [[ "${RUN_ASR}" -eq 1 && -n "${ASR_PYTHON}" && -x "${ASR_PYTHON}" ]]; then
    echo "[ref_emo_preview] step 1/2: Qwen3-ASR preview scoring..."
    "${ASR_PYTHON}" -m chrome.eval.asr_preview "${RUN}" --model "${ASR_MODEL}" "${ASR_ARGS[@]}" || \
      echo "[ref_emo_preview] WARN: Qwen3-ASR step failed; continuing with acoustic/SIM/DNSMOS scoring" >&2
  elif [[ "${RUN_ASR}" -eq 1 ]]; then
    echo "[ref_emo_preview] WARN: qwen3-asr python not found; skipping ASR step (pass --no-asr to silence)" >&2
  fi

  echo "[ref_emo_preview] step 2/2: SIM-o / Prompt-Leak / DNSMOS / Prosody / HTML review..."
  EXTRA=()
  [[ -n "${SV_MODEL}" ]] && EXTRA+=(--sv-model "${SV_MODEL}")
  [[ -n "${EMO_MODEL}" ]] && EXTRA+=(--emo-model "${EMO_MODEL}")
  "${PYTHON}" -m chrome.eval.ref_emo_preview "${RUN}" "${EXTRA[@]}" "${PASSTHRU[@]}"
}

if [[ "${WATCH}" -eq 1 ]]; then
  echo "[ref_emo_preview] watch mode enabled (interval=${INTERVAL}s) on ${RUN}"
  while true; do
    run_once || true
    sleep "${INTERVAL}"
  done
else
  run_once
fi
