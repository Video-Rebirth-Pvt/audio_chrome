#!/usr/bin/env bash
# Build an interactive HTML listening page for training preview samples (samples/ref vs step_*).
#
# Executable commands:
#   # 1. Single-file offline HTML comparing Training Ref vs step_0015000
#   bash scripts/eval/preview_html.sh \
#     --run-dir outputs/train/t2a_10b_s20_v5_ref_emo_full/20261204_100608 \
#     --eval-dir outputs/eval/v5_ref_emo_full_20261204 \
#     --steps step_0015000 --embed-mp3 \
#     --out outputs/eval/v5_ref_emo_full_20261204/preview_ref_vs_step15000_standalone.html
#
#   # 2. Multi-step offline HTML (Ref vs 1k vs 6k vs 15k vs 20k)
#   bash scripts/eval/preview_html.sh \
#     --run-dir outputs/train/t2a_10b_s20_v5_ref_emo_full/20261204_100608 \
#     --eval-dir outputs/eval/v5_ref_emo_full_20261204 \
#     --steps step_0001000,step_0006000,step_0015000,step_0020000 --embed-mp3 \
#     --out outputs/eval/v5_ref_emo_full_20261204/preview_ref_multi_step_standalone.html
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
exec python3 chrome/eval/preview_html.py "$@"
