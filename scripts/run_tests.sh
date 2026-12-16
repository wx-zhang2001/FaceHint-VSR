#!/usr/bin/env bash
# Unit + integration tests on a tiny random FlashVSR+ (no weights, ~1-2 min). Run after every code change.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
: "${FLASH_ROOT:?set FLASH_ROOT to the FlashVSR_Plus checkout}"
FLASH_ROOT="$FLASH_ROOT" CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-}" "${PYTHON:-python}" tests/test_core_cpu.py
