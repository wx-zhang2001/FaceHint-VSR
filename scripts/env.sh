# Shared settings for scripts/*.sh. Override any variable in the environment, e.g.
#   FLASH_ROOT=/data/.../FlashVSR_Plus LIMIT=2000 bash scripts/01_prepare_data.sh
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

export DATA_ROOT="${DATA_ROOT:-/data/jingrui.song/ZWX/dataset}"
export CSV="${CSV:-$DATA_ROOT/face_ref_pairs_100k.csv}"
export WEIGHTS_ROOT="${WEIGHTS_ROOT:-/data/jingrui.song/ZWX/pretrain/TIGER}"
export WORK="${WORK:-/data/jingrui.song/ZWX/facehint}"
export CACHE="${CACHE:-$WORK/cache}"
export CKPT_DIR="${CKPT_DIR:-$WORK/ckpt}"
export RESULTS="${RESULTS:-$WORK/results}"
: "${FLASH_ROOT:?set FLASH_ROOT to the FlashVSR_Plus checkout (needs ckpts/turbo/*.safetensors and ckpts/TCDecoder.ckpt)}"
export FLASH_ROOT
export NPROC="${NPROC:-4}"
export PYTHON="${PYTHON:-python}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

COND_RUN="${COND_RUN:-cond-v1}"
E2E_RUN="${E2E_RUN:-e2e-v1}"

launch() {   # launch <run-name> <script.py> [args...]  -> torchrun on $NPROC GPUs, console kept in runlogs
    local name="$1"; shift
    tools/run_and_log.sh "$name" torchrun --standalone --nproc_per_node "$NPROC" "$@" --run-name "$name"
}
