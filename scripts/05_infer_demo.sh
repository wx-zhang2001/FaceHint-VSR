#!/usr/bin/env bash
# Demo on one dataset clip: degrade the 768p video (RealBasicVSR preset), restore with FlashVSR+ and FaceHint,
# and write a side-by-side comparison. Use your own LR video by dropping --synthetic-lq.
set -euo pipefail
source "$(dirname "$0")/env.sh"
CKPT="${CKPT:-$CKPT_DIR/$E2E_RUN/last.pt}"
VIDEO="${VIDEO:-$DATA_ROOT/genvideo/FSR_081001_082000/FSR_081002.mp4}"
REF="${REF:-$DATA_ROOT/ref/00220/primary.png}"
OUT="${OUT:-$RESULTS/demo/$(basename "${VIDEO%.*}")_facehint.mp4}"
tools/run_and_log.sh "infer-$(date +%m%d-%H%M)" "$PYTHON" infer.py --input "$VIDEO" --ref "$REF" --output "$OUT" \
    --checkpoint "$CKPT" --flash-root "$FLASH_ROOT" --weights-root "$WEIGHTS_ROOT" \
    --synthetic-lq "${PRESET:-medium}" --max-frames "${FRAMES:-97}" --compare --device cuda:0 "$@"
