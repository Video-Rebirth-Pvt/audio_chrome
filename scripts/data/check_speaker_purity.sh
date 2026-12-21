#!/usr/bin/env bash
# Sliding-window multi-speaker detector & JSONL manifest tagger (WavLM-Large + ECAPA-TDNN).
#
# Executable commands:
#   # 1. Check all reference clips in preview_set_ref_emo.json + standalone offline HTML review
#   bash scripts/data/check_speaker_purity.sh \
#     --input configs/eval/preview_set_ref_emo.json --path-field ref_audio \
#     --out outputs/eval/speaker_purity_demo/preview_purity.jsonl \
#     --html outputs/eval/speaker_purity_demo/review_preview.html
#
#   # 2. Sample 30 ref clips from cot_zh.jsonl + offline HTML review
#   bash scripts/data/check_speaker_purity.sh \
#     --input outputs/data/ref_emo_chrome/cot_zh.jsonl --path-field ref_path --limit 30 \
#     --out outputs/eval/speaker_purity_demo/cot_zh_sample.jsonl \
#     --html outputs/eval/speaker_purity_demo/review_cot_zh.html
#
#   # 3. Full GPU sharded scan of unique ref_path clips in cot_zh.jsonl (8-GPU Pod)
#   for i in 0 1 2 3 4 5 6 7; do
#     CUDA_VISIBLE_DEVICES=$i bash scripts/data/check_speaker_purity.sh \
#       --input outputs/data/ref_emo_chrome/cot_zh.jsonl --path-field ref_path \
#       --device cuda --num-shards 8 --shard-index $i --resume \
#       --out outputs/data/ref_emo_chrome/purity_cot_zh.shard${i}.jsonl &
#   done; wait
#
#   # 4. Tag manifest rows with is_multi_speaker / sp_flag from sidecar JSONL(s)
#   bash scripts/data/check_speaker_purity.sh \
#     --tag-manifest outputs/data/ref_emo_chrome/cot_zh.jsonl --path-field ref_path \
#     --sidecar outputs/data/ref_emo_chrome/purity_cot_zh.jsonl \
#     --out outputs/data/ref_emo_chrome/cot_zh.tagged.jsonl
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/env.sh

exec "${PYTHON}" -m chrome.data.speaker_purity "$@"
