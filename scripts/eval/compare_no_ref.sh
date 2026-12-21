#!/usr/bin/env bash
# Controlled A/B ablation on the 20 ref preview prompts: same ckpt/caption/seed, No-Ref pure TTS vs With-Ref cloning.
#
# Executable commands:
#   # 1. Fast mode: generate only No-Ref on GPU 0, reuse existing samples/step_0015000 With-Ref wavs (~1 min)
#   CUDA_VISIBLE_DEVICES=0 bash scripts/eval/compare_no_ref.sh \
#     --ckpt outputs/train/t2a_10b_s20_v5_ref_emo_full/20261204_100608/checkpoints/step_0015000 \
#     --reuse-with-ref outputs/train/t2a_10b_s20_v5_ref_emo_full/20261204_100608/samples/step_0015000 \
#     --out outputs/eval/ablation_step15000_noref_vs_ref
#
#   # 2. Custom cfg mode: generate both No-Ref and With-Ref fresh at cfg=3.0, cfg_ref=2.0
#   CUDA_VISIBLE_DEVICES=0 bash scripts/eval/compare_no_ref.sh \
#     --ckpt outputs/train/t2a_10b_s20_v5_ref_emo_full/20261204_100608/checkpoints/step_0015000 \
#     --cfg 3.0 --cfg-ref 2.0 \
#     --out outputs/eval/ablation_step15000_cfg30_noref_vs_ref
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/env.sh
exec "${PYTHON}" -m chrome.eval.compare_no_ref "$@"
