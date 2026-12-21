#!/usr/bin/env bash
# Dual-scale (cfg_scale, cfg_ref) Pareto grid sweep for Chrome T2A voice cloning + emotion control.
#
# Executable commands:
#   # 1. Default 3x5 Pareto sweep (cfg_scale in {3.5,4.0,5.0} x cfg_ref in {1.0,1.5,2.0,2.5,3.0})
#   CUDA_VISIBLE_DEVICES=0 bash scripts/eval/sweep_cfg_ref.sh \
#     --ckpt outputs/train/t2a_10b_s20_v5_ref_emo_full/checkpoints/step_0005000 \
#     --out outputs/eval/sweep_v5_5k
#   # 2. Quick 2x3 sweep
#   CUDA_VISIBLE_DEVICES=0 bash scripts/eval/sweep_cfg_ref.sh \
#     --ckpt outputs/train/t2a_10b_s20_v5_ref_emo_full/checkpoints/step_0005000 \
#     --cfg-grid 3.5,4.5 --cfg-ref-grid 1.5,2.5,3.5 --out outputs/eval/sweep_v5_5k_fast
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/env.sh
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

"${PYTHON}" -m chrome.eval.sweep_cfg_ref "$@"
