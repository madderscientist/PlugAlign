#!/usr/bin/env bash
# Build lightweight Python venv on top of system site-packages (reusing preinstalled torch 2.14.1+cu126 & PIL).
set -euo pipefail

# Triton (used by fla-core Gated DeltaNet kernels) needs libc headers to compile its CUDA driver helper.
if ! echo '#include <stdlib.h>' | gcc -E -x c - > /dev/null 2>&1; then
    SUDO=$([[ $(id -u) == 0 ]] && echo "" || echo "sudo")
    $SUDO apt-get update -qq
    $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends libc6-dev
fi

VENV_RAW="${1:-/scratch/qwen-venv}"
PYTHON="$(command -v python || command -v python3)"
VENV="$("$PYTHON" -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$VENV_RAW")"
if [[ ! -x "$VENV/bin/python" ]]; then
    # Use --without-pip because the base conda env lacks ensurepip wheels while already providing pip in site-packages.
    "$PYTHON" -m venv --system-site-packages --without-pip "$VENV"
fi
source "$VENV/bin/activate"
[[ "$(python -c 'import sys; print(sys.prefix)')" == "$VENV" ]]

# Verify preinstalled torchvision (required by Qwen3VLVideoProcessor inside AutoProcessor); install matched cu126 build only if missing.
if ! python -c "import torchvision" 2>/dev/null; then
    python -m pip install --quiet --no-input --no-deps \
        --index-url https://download.pytorch.org/whl/cu126 torchvision
fi

python -m pip install --quiet --no-input \
    transformers==5.12.1 \
    peft==0.18.1 \
    accelerate \
    einops \
    "jinja2>=3.1" \
    safetensors \
    tensorboard \
    sentencepiece \
    protobuf \
    packaging

# Install matched pair so FLA's Triton Gated DeltaNet kernels (fla.modules + fla.ops) work cleanly without partial-install crashes.
python -m pip install --quiet --no-input --no-deps \
    flash-linear-attention==0.6.2 \
    fla-core==0.6.2

python - <<'EOF'
import sys, torch, torchvision, transformers, peft, accelerate, einops, jinja2
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5ForConditionalGeneration,
    chunk_gated_delta_rule,
    fused_recurrent_gated_delta_rule,
)
assert chunk_gated_delta_rule is not None and fused_recurrent_gated_delta_rule is not None
print(
    f"Env ready: python={sys.executable} torch={torch.__version__} torchvision={torchvision.__version__} "
    f"cuda={torch.version.cuda} gpus={torch.cuda.device_count()} transformers={transformers.__version__} "
    f"peft={peft.__version__} accelerate={accelerate.__version__} fla=enabled"
)
EOF
