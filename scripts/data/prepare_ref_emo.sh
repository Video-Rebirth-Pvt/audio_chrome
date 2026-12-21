#!/usr/bin/env bash
# Prepare Stage-2 emotion-tagged + reference-audio paired JSONLs under outputs/data/ref_emo_chrome/.
#
# Executable commands:
#   bash scripts/data/prepare_ref_emo.sh
#   bash scripts/data/prepare_ref_emo.sh --with-hifitts2 --with-zhizhou
#   bash scripts/data/prepare_ref_emo.sh --skip-cot --with-music --with-freesound --with-cv-en
#   bash scripts/data/prepare_ref_emo.sh --limit 5000
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/env.sh

exec "${PYTHON}" scripts/data/prepare_ref_emo.py "$@"
