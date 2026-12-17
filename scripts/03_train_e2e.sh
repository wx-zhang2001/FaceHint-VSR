#!/usr/bin/env bash
# Stage 2: end-to-end through the frozen FlashVSR+ (DiT chunk + cropped TCDecoder), pixel/ID/keep/negative losses.
# Starts from the stage-1 adapter; resumes automatically if this run already has a checkpoint.
set -euo pipefail
source "$(dirname "$0")/env.sh"
live_args=()
if [[ "${LIVE_DATA:-0}" == "1" ]]; then
    live_args=(--live-data --data-refresh-every "${DATA_REFRESH_EVERY:-100}" --min-live-train "${MIN_LIVE_TRAIN:-1024}")
fi
INIT="${INIT:-$CKPT_DIR/$COND_RUN/last.pt}"
init_args=()
[[ -f "$INIT" ]] && init_args=(--init "$INIT")
launch "$E2E_RUN" train.py --stage e2e --data-root "$DATA_ROOT" --cache "$CACHE" --flash-root "$FLASH_ROOT" \
    --weights-root "$WEIGHTS_ROOT" --out "$CKPT_DIR" --resume auto ${init_args[@]+"${init_args[@]}"} \
    --crop-sizes 384,512 --batch-size 1 --grad-accum 2 --workers 8 \
    --max-steps "${STEPS:-20000}" --lr 1e-4 --warmup 500 \
    --w-l1 1 --w-lpips 0.5 --w-id 0.2 --w-hf 0.5 --w-keep 1 --w-neg 1 --neg-prob 0.15 \
    --val-every 1000 --save-every 1000 --val-items 32 "${live_args[@]}" "$@"
