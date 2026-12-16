#!/usr/bin/env bash
# Dependencies, weights, data, and real-weights consistency of the training replica (GPU 0).
set -euo pipefail
source "$(dirname "$0")/env.sh"
name="env-$(date +%m%d-%H%M)"
tools/run_and_log.sh "$name" "$PYTHON" tools/check_env.py --flash-root "$FLASH_ROOT" --weights-root "$WEIGHTS_ROOT" \
    --data-root "$DATA_ROOT" --csv "$CSV" --load --run-name "$name"
