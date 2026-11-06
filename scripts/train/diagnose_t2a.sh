#!/usr/bin/env bash
# S2/S3: training-stability report of a T2A run, CPU only, reads weights straight from the checkpoint (no
# data, no text encoder): grad-norm trend from log.jsonl, AdaLN modulation magnitude per t = 1 − σ (time
# embedding, final layer, every block) for model / ema weights, and optionally where the Adam second moment
# (≈ recent clipped grad²) sits. Background: docs/training_stability.html.
#
# Usage (from anywhere):
#   bash scripts/train/diagnose_t2a.sh outputs/train/t2a_1b
#   bash scripts/train/diagnose_t2a.sh outputs/train/t2a_1b --optimizer --weights model
#   bash scripts/train/diagnose_t2a.sh outputs/train/t2a_1b/20261102_155825/checkpoints/step_0100000 --optimizer
#   bash scripts/train/diagnose_t2a.sh outputs/train/t2a_10b --checkpoint 100000 --no-blocks
#   bash scripts/train/diagnose_t2a.sh outputs/train/t2a_10b_s20_ws_cv --t 0 0.02 0.1 0.2 0.5 1 --json /tmp/cv.json
# Family dir resolves to the newest timestamped experiment (or a legacy flat run). Sharded checkpoints
# (state/ only) need bash scripts/train/export_t2a.sh first.
#
# Warning signs: final max|shift| at t=0 far above t=0.5 (1B diverged at ~160×; healthy 10B@100k ~6×),
# grad_norm more than 3× its post-warmup minimum, optimizer share concentrated in final_layer.audio_out.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/env.sh

RUN="${1:?usage: diagnose_t2a.sh <run_dir|step_dir> [--checkpoint latest] [--weights model ema] [--optimizer] [--json file]}"
shift
CUDA_VISIBLE_DEVICES= "${PYTHON}" -m chrome.eval.stability "${RUN}" "$@"
