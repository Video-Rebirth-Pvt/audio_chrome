#!/usr/bin/env bash
# One-click 8-GPU Flash20 multi-language YouTube Ref extraction + intra-video speaker clustering & pairing.
#
# Phase 1 (8 GPUs, resumable):
#   Shards Flash20 HQ manifests by YouTube video `id` across GPUs, decodes audio in parallel threads,
#   extracts 4.0 s active-window BF16 WavLM-Large+ECAPA speaker embeddings (+ optional DNSMOS OVRL/BAK),
#   and writes crash-safe resumable sidecars under `<out-dir>/sidecars/flash_shard{0..N-1}.jsonl`.
# Phase 2 (CPU, ~1-2 min):
#   Runs intra-video speaker clustering (separating multi-speaker podcasts/debates into pure clusters),
#   caps large clusters at 150 rows, and outputs high-purity `flash20_<lang>_ref.jsonl` manifests.
#
# Executable commands:
#   # 1. Fast 30-second smoke test on 1 GPU (200 clips from zh,ja):
#   bash scripts/data/prepare_flash_ref_8gpu.sh --gpus 0 --langs zh,ja --limit 200 --out-dir outputs/data/ref_emo_v7/flash_smoke
#
#   # 2. Pilot run on zh, ja, yue (~630k clips, ~15-25 min on 8 GPUs):
#   bash scripts/data/prepare_flash_ref_8gpu.sh --langs zh,ja,yue --with-dnsmos
#
#   # 3. Full 5-language run (zh, ja, ko, ar, yue; 2.14M clips, ~1-1.5 h on 8 GPUs, resumable):
#   bash scripts/data/prepare_flash_ref_8gpu.sh --langs zh,ja,ko,ar,yue --with-dnsmos
#
#   # 4. Re-pair only with adjusted thresholds (skips GPU Phase 1):
#   bash scripts/data/prepare_flash_ref_8gpu.sh --pair-only --langs zh,ja,ko,ar,yue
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
LANGS="zh,ja,ko,ar,yue"
OUT_DIR="outputs/data/ref_emo_v7/flash_ref"
BATCH_SIZE="96"
IO_WORKERS="8"
WITH_DNSMOS=0
PAIR_ONLY=0
LIMIT=""
MIN_REF_SIM="0.68"
CLUSTER_SIM="0.65"
MAX_PER_CLUSTER="150"
DEDUP_TEXT_OVERLAP="0.35"
MAX_PAIR_TEXT_OVERLAP="0.25"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus)                  GPUS="${2:?}"; shift 2 ;;
    --langs)                 LANGS="${2:?}"; shift 2 ;;
    --out-dir)               OUT_DIR="${2:?}"; shift 2 ;;
    --batch-size)            BATCH_SIZE="${2:?}"; shift 2 ;;
    --io-workers)            IO_WORKERS="${2:?}"; shift 2 ;;
    --limit)                 LIMIT="${2:?}"; shift 2 ;;
    --min-ref-sim)           MIN_REF_SIM="${2:?}"; shift 2 ;;
    --cluster-sim)           CLUSTER_SIM="${2:?}"; shift 2 ;;
    --max-per-cluster)       MAX_PER_CLUSTER="${2:?}"; shift 2 ;;
    --dedup-text-overlap)    DEDUP_TEXT_OVERLAP="${2:?}"; shift 2 ;;
    --max-pair-text-overlap) MAX_PAIR_TEXT_OVERLAP="${2:?}"; shift 2 ;;
    --with-dnsmos)           WITH_DNSMOS=1; shift ;;
    --no-dnsmos)             WITH_DNSMOS=0; shift ;;
    --pair-only)             PAIR_ONLY=1; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

manifest_for_lang() {
  case "$1" in
    zh)  echo "outputs/data/flash_v4_chrome/flash20_zh.resp.jsonl" ;;
    ja)  echo "outputs/data/flash_v4_chrome/flash20_ja.resp.jsonl" ;;
    ko)  echo "outputs/data/flash_v4_chrome/flash20_ko.resp.jsonl" ;;
    ar)  echo "outputs/data/flash_v5_chrome/flash20_ar.resp.jsonl" ;;
    yue) echo "outputs/data/flash_v5_chrome/flash20_yue.resp.jsonl" ;;
    *)   echo "Unsupported Flash20 language: $1 (expected zh|ja|ko|ar|yue)" >&2; exit 1 ;;
  esac
}

IFS=',' read -r -a GPU_ARR <<< "${GPUS}"
IFS=',' read -r -a LANG_ARR <<< "${LANGS}"
NUM_SHARDS="${#GPU_ARR[@]}"

SIDECAR_DIR="${OUT_DIR}/sidecars"
MERGED_SIDECAR="${SIDECAR_DIR}/flash_sidecar.jsonl"
LOG_DIR="${OUT_DIR}/logs"
mkdir -p "${SIDECAR_DIR}" "${LOG_DIR}"

INPUT_MANIFESTS=()
for lg in "${LANG_ARR[@]}"; do
  m="$(manifest_for_lang "${lg}")"
  if [[ ! -f "${m}" ]]; then
    echo "Missing input manifest for ${lg}: ${m}" >&2
    exit 1
  fi
  INPUT_MANIFESTS+=("${m}")
done

SHARD_SIDECARS=()
for ((i = 0; i < NUM_SHARDS; i++)); do
  SHARD_SIDECARS+=("${SIDECAR_DIR}/flash_shard${i}.jsonl")
done

echo "[prepare_flash_ref] GPUs=${GPUS} (${NUM_SHARDS} shards) | langs=${LANGS} | out=${OUT_DIR} | dnsmos=${WITH_DNSMOS}"

# ------------------------------------------------------------------------------
# Phase 1: Parallel GPU WavLM (+ optional DNSMOS) Extraction -> Single Merged Sidecar
# ------------------------------------------------------------------------------
if [[ "${PAIR_ONLY}" -eq 0 ]]; then
  echo "[prepare_flash_ref] === Phase 1: GPU Extraction (${NUM_SHARDS} shards, --resume) ==="
  PIDS=()
  EXTRA_ARGS=()
  [[ "${WITH_DNSMOS}" -eq 1 ]] && EXTRA_ARGS+=(--with-dnsmos)
  [[ -n "${LIMIT}" ]] && EXTRA_ARGS+=(--limit "${LIMIT}")
  [[ -f "${MERGED_SIDECAR}" ]] && EXTRA_ARGS+=(--resume-from "${MERGED_SIDECAR}")

  for ((i = 0; i < NUM_SHARDS; i++)); do
    gpu="${GPU_ARR[$i]}"
    log="${LOG_DIR}/extract_shard${i}.log"
    CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON}" -m chrome.data.flash_ref extract \
      --input "${INPUT_MANIFESTS[@]}" \
      --out "${SIDECAR_DIR}/flash_shard${i}.jsonl" \
      --device cuda \
      --num-shards "${NUM_SHARDS}" \
      --shard-index "${i}" \
      --batch-size "${BATCH_SIZE}" \
      --io-workers "${IO_WORKERS}" \
      --resume \
      "${EXTRA_ARGS[@]}" > "${log}" 2>&1 &
    PIDS+=($!)
    echo "  launched shard ${i} on GPU ${gpu} (pid=${PIDS[-1]}, log=${log})"
  done

  while true; do
    alive=0
    for pid in "${PIDS[@]}"; do
      kill -0 "${pid}" 2>/dev/null && alive=$((alive + 1)) || true
    done
    done_lines=$(count_jsonl_lines "${SHARD_SIDECARS[@]}")
    echo "  [$(date +%H:%M:%S)] active_shards=${alive}/${NUM_SHARDS} | new_shard_rows=${done_lines}"
    [[ "${alive}" -eq 0 ]] && break
    sleep 30
  done

  failed=0
  for ((i = 0; i < NUM_SHARDS; i++)); do
    if ! wait "${PIDS[$i]}"; then
      echo "ERROR: extract shard ${i} failed! Tail of ${LOG_DIR}/extract_shard${i}.log:" >&2
      tail -n 30 "${LOG_DIR}/extract_shard${i}.log" >&2 || true
      failed=1
    fi
  done
  [[ "${failed}" -eq 0 ]] || exit 1

  echo "[prepare_flash_ref] === Phase 1b: Merging shards into single ${MERGED_SIDECAR} ==="
  "${PYTHON}" -m chrome.data.flash_ref merge-sidecars \
    --inputs "${SHARD_SIDECARS[@]}" \
    --out "${MERGED_SIDECAR}" \
    --remove-inputs
fi

# Collect sidecars for Phase 2 (prefer single merged file; auto-merge or include any leftover shards)
PAIR_SIDECARS=()
if [[ -f "${MERGED_SIDECAR}" ]]; then
  PAIR_SIDECARS+=("${MERGED_SIDECAR}")
fi
for f in "${SIDECAR_DIR}"/flash_shard*.jsonl; do
  [[ -f "${f}" ]] && PAIR_SIDECARS+=("${f}")
done
if [[ "${#PAIR_SIDECARS[@]}" -eq 0 ]]; then
  echo "ERROR: no sidecar files found under ${SIDECAR_DIR}" >&2
  exit 1
fi

# ------------------------------------------------------------------------------
# Phase 2: Intra-Video Speaker Clustering & High-Purity Pairing (per language)
# ------------------------------------------------------------------------------
echo "[prepare_flash_ref] === Phase 2: Intra-Video Clustering & Pairing ==="
for lg in "${LANG_ARR[@]}"; do
  m="$(manifest_for_lang "${lg}")"
  out_jsonl="${OUT_DIR}/flash20_${lg}_ref.jsonl"
  echo "  pairing ${lg} -> ${out_jsonl}"
  "${PYTHON}" -m chrome.data.flash_ref pair \
    --input "${m}" \
    --sidecar "${PAIR_SIDECARS[@]}" \
    --out "${out_jsonl}" \
    --cluster-sim "${CLUSTER_SIM}" \
    --min-ref-sim "${MIN_REF_SIM}" \
    --max-per-cluster "${MAX_PER_CLUSTER}" \
    --dedup-text-overlap "${DEDUP_TEXT_OVERLAP}" \
    --max-pair-text-overlap "${MAX_PAIR_TEXT_OVERLAP}"
done

echo "[prepare_flash_ref] ALL DONE -> ${OUT_DIR}"
