#!/usr/bin/env bash
# Dual-threshold acoustic cleaner for freesound_ref & music_ref (CPU-only, 64 workers, atomic shard resume).
# Outputs under outputs/data/ref_emo_v8/:
#   - freesound_ref_clean.jsonl  (recommended: cos in [0.45, 0.88] -> drops ~53% stationary copy pairs)
#   - music_ref_clean.jsonl      (recommended: cos in [0.45, 0.92] -> drops ~26% cross-movement bleed pairs)
#   - *_scored.jsonl             (full scored archive for instant 10s re-filtering with --refilter-only)
#   - *_audit.json               (negative-calibrated distribution report)
#
# Executable commands:
#
# 1) Clean freesound_ref (~12-18 min on 64 CPU cores):
#   bash scripts/data/clean_non_speech_ref.sh freesound
#
# 2) Clean music_ref (~1.5-2h on 64 CPU cores; supports automatic resume if interrupted):
#   bash scripts/data/clean_non_speech_ref.sh music
#
# 3) Clean BOTH sequentially inside a detached tmux session (recommended):
#   tmux new-session -d -s clean_v8_ref \
#     "cd /mnt/data04/480634/728342682@qq.com/1_CODE/AUDIO/PreTrain/Chrome-10B && bash scripts/data/clean_non_speech_ref.sh all 2>&1 | tee outputs/data/ref_emo_v8/clean_all.log"
#   tmux attach -t clean_v8_ref
#
# 4) Fast re-filter an already-scored JSONL with custom bounds (takes ~10s, no audio decoding):
#   bash scripts/data/clean_non_speech_ref.sh freesound --refilter-only --cos-min 0.50 --cos-max 0.85
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/env.sh

TARGET="${1:-all}"
shift || true

WORKERS="${WORKERS:-64}"
OUT_DIR="${OUT_DIR:-outputs/data/ref_emo_v8}"
mkdir -p "${OUT_DIR}"

run_freesound() {
  echo "[clean_non_speech_ref] === freesound_ref (default cos in [0.45, 0.88], workers=${WORKERS}) ==="
  "${PYTHON}" -m chrome.data.clean_non_speech_ref \
    --input outputs/data/ref_emo_v6/freesound_ref.jsonl \
    --out-dir "${OUT_DIR}" \
    --name freesound_ref \
    --cos-min 0.45 --cos-max 0.88 \
    --workers "${WORKERS}" "$@"
}

run_music() {
  echo "[clean_non_speech_ref] === music_ref (default cos in [0.45, 0.92], workers=${WORKERS}) ==="
  "${PYTHON}" -m chrome.data.clean_non_speech_ref \
    --input outputs/data/ref_emo_v6/music_ref.jsonl \
    --out-dir "${OUT_DIR}" \
    --name music_ref \
    --cos-min 0.45 --cos-max 0.92 \
    --workers "${WORKERS}" "$@"
}

case "${TARGET}" in
  freesound) run_freesound "$@" ;;
  music)     run_music "$@" ;;
  all)
    run_freesound "$@"
    run_music "$@"
    ;;
  *)
    echo "usage: clean_non_speech_ref.sh [freesound|music|all] [extra python args...]" >&2
    exit 1
    ;;
esac
