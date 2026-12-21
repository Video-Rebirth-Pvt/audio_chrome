#!/usr/bin/env bash
# Prepare AudioFilter merged_flash20_clean HQ multilingual manifests for Chrome-10B training:
# wraps `text` into `[SPEECH]: <d>[Language][Dialect] ...</d>`, exports flat `asr_dist`, and drops
# positive acoustic music/noise captions. Rerun after the AudioFilter HQ export changes, then rebuild
# the flash20_* indexes.
#
# Executable commands:
#   bash scripts/data/prepare_flash20.sh
#   bash scripts/data/prepare_flash20.sh --languages Korean Japanese Arabic Cantonese
#   bash scripts/data/prepare_flash20.sh --max-dist 0.05
#
# Output: ${paths.flash20_jsonl} = outputs/data/flash20_chrome/{flash20_<locale>.resp.jsonl, report.json}
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/env.sh

"${PYTHON}" scripts/data/prepare_flash20.py "$@"
