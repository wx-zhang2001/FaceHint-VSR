#!/usr/bin/env bash
# Held-out identities. MODE=crop (default, same protocol as validation) | full (streaming pipeline) | both.
set -euo pipefail
source "$(dirname "$0")/env.sh"
CKPT="${CKPT:-$CKPT_DIR/$E2E_RUN/last.pt}"
launch "test-$(basename "$(dirname "$CKPT")")-$(date +%m%d-%H%M)" test.py --checkpoint "$CKPT" \
    --data-root "$DATA_ROOT" --cache "$CACHE" --csv "$CSV" --flash-root "$FLASH_ROOT" --weights-root "$WEIGHTS_ROOT" \
    --mode "${MODE:-crop}" --face-px 48,96,192 --items "${ITEMS:-0}" --out "$RESULTS" "$@"
