#!/usr/bin/env bash
# WorldSpeech → one CommonVoice-style JSONL per locale (path = <blob>.arrow#<row>, no audio decoded or copied).
# Only writes manifests; training still reads qa_sidecar parquet + blobs until the ws_* sources are switched.
#
#   bash scripts/data/export_worldspeech_jsonl.sh                                        # all 128 locales
#   bash scripts/data/export_worldspeech_jsonl.sh --locales en_us zh_tw --workers 16
#   bash scripts/data/export_worldspeech_jsonl.sh --out /tmp/ws_jsonl --locales ar_bh
#   bash scripts/data/export_worldspeech_jsonl.sh --check ws_ar_bh ws_en_us              # rebuild those indexes from the JSONL and compare with index_s20
#   bash scripts/data/export_worldspeech_jsonl.sh --decimals -1 --out /tmp/ws_jsonl_full   # full precision: --check then matches index_s20 row for row
#
# Floats are rounded to 3 places by default. cer / snr / dnsmos_ovr then cross the keep thresholds differently, so
# an index built from this JSONL differs from index_s20 in ~0.4% of the ws_* rows (2026-11-05: +6225 / -3195 of 2.22M).
#
# Output: /mnt/data04/480634/public/0_DATA/1_AUDIO/SPEECH/WorldSpeech/jsonl_chrome/
#         {worldspeech_<locale>.jsonl, report.json}
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/env.sh

if [[ "${1:-}" == "--check" ]]; then
  shift
  "${PYTHON}" scripts/data/check_worldspeech_jsonl.py "$@"
else
  "${PYTHON}" scripts/data/export_worldspeech_jsonl.py "$@"
fi
