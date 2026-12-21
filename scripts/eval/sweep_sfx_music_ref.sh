#!/usr/bin/env bash
# SFX & Music Ref-vs-Text balance sweep (static CFG grid + Timestep-Scheduled CFG + offline A/B HTML).
#
# Executable commands (run on GPU pod; takes ~2 min on 1 GPU):
#   # 1. Default sweep on v7 step_0007000 (#18 sfx rain+thunder & #17 music solo piano)
#   bash scripts/eval/sweep_sfx_music_ref.sh --gpu 0 \
#     --ckpt outputs/train/t2a_10b_s20_v7_ref_multilang/20261209_072818/checkpoints/step_0007000 \
#     --out outputs/eval/sfx_music_ref_balance_v7_7k
#
#   # 2. Only test #18 SFX rain+thunder
#   bash scripts/eval/sweep_sfx_music_ref.sh --gpu 0 \
#     --ckpt outputs/train/t2a_10b_s20_v7_ref_multilang/20261209_072818/checkpoints/step_0007000 \
#     --domains clone_sfx --out outputs/eval/sfx_only_v7_7k
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/env.sh

ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu)
      export CUDA_VISIBLE_DEVICES="${2:?--gpu needs a device id}"
      shift 2
      ;;
    --gpu=*)
      export CUDA_VISIBLE_DEVICES="${1#*=}"
      shift
      ;;
    *)
      ARGS+=("$1")
      shift
      ;;
  esac
done

exec "${PYTHON}" scripts/eval/sweep_sfx_music_ref.py "${ARGS[@]}"
