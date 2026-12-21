#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUTF8=1
export PYTHONUNBUFFERED=1
export CUDA_CACHE_MAXSIZE=2147483648
if [[ -d /scratch && -w /scratch ]]; then
    export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-/scratch/nv-cache}"
    export OPTIX_CACHE_PATH="${OPTIX_CACHE_PATH:-/scratch/optix-cache}"
    mkdir -p "$CUDA_CACHE_PATH" "$OPTIX_CACHE_PATH"
fi
if ! command -v python3 >/dev/null; then
    SUDO=""
    [[ $UID != 0 ]] && command -v sudo >/dev/null && SUDO="sudo"
    $SUDO apt-get update -qq
    $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends python3
fi
python3 -c 'import sys; assert sys.version_info >= (3,10), "Python >=3.10 required"'
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
source amlt/install_blender.sh
if [[ -n "${OUTPUT_DIR:-}" ]]; then
    python3 assets/fetch_assets.py --cache-dir "$OUTPUT_DIR/.cache/assets"
else
    python3 assets/fetch_assets.py
fi
exec python3 tools/cloud_views.py "$@"
