#!/usr/bin/env bash
# Offline preparation on all GPUs: reference crops / canonical maps / ArcFace, and per-window face tracks.
# Resumable (finished parts are skipped). LIMIT=2000 prepares a small subset first for a quick end-to-end try.
set -euo pipefail
source "$(dirname "$0")/env.sh"
LIMIT="${LIMIT:-0}"
GEOMETRY="${GEOMETRY:-ddfa}"
launch "prepare-$(date +%m%d-%H%M)" prepare_data.py --data-root "$DATA_ROOT" --csv "$CSV" --cache "$CACHE" \
    --weights-root "$WEIGHTS_ROOT" --geometry "$GEOMETRY" --limit "$LIMIT" --windows-per-video 2
