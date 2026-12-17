#!/usr/bin/env bash
# Stage 1 (cheap): learn to predict C(GT)-C(LQ) on face tokens from the reference. No DiT backward.
# Resumes automatically (--resume auto) if the run already has a checkpoint.
set -euo pipefail
source "$(dirname "$0")/env.sh"
live_args=()
if [[ "${LIVE_DATA:-0}" == "1" ]]; then
    live_args=(--live-data --data-refresh-every "${DATA_REFRESH_EVERY:-100}" --min-live-train "${MIN_LIVE_TRAIN:-1024}")
fi
launch "$COND_RUN" train.py --stage cond --data-root "$DATA_ROOT" --cache "$CACHE" --flash-root "$FLASH_ROOT" \
    --weights-root "$WEIGHTS_ROOT" --out "$CKPT_DIR" --resume auto \
    --crop-sizes 512 --batch-size 4 --grad-accum 1 --workers 8 \
    --max-steps "${STEPS:-6000}" --lr 2e-4 --warmup 300 --neg-prob 0.15 \
    --val-every 1000 --save-every 1000 --val-items 32 "${live_args[@]}" "$@"
