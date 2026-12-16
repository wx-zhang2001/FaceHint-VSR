#!/usr/bin/env bash
# Oracle study (no training needed; run right after 01): where can GT face information enter frozen FlashVSR+?
# Answers "decoder end vs before the DiT" with numbers. Needs only the prepared cache.
set -euo pipefail
source "$(dirname "$0")/env.sh"
launch "oracle-$(date +%m%d-%H%M)" oracle.py --data-root "$DATA_ROOT" --cache "$CACHE" --flash-root "$FLASH_ROOT" \
    --weights-root "$WEIGHTS_ROOT" --split val --items "${ITEMS:-64}" --face-px 48,96,192 --out "$RESULTS" "$@"
