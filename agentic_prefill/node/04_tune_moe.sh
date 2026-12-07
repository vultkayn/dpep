#!/usr/bin/env bash
# Step 4 on the node (recommended, once per model): the fused MoE's tuned Triton config at EP 8 (moe_tune.py),
# kept in $IV_DATA/moe_configs for every later engine. Without it SGLang falls back to its default config for
# E=16,N=768 (none ships for A100) and warns at each engine start; E2 runs either way, slower in the MoE.
# ~5-10 min on 8 GPUs (estimate: P2's 264 configs x 20 batch sizes took ~10 min on 4).
#     bash agentic_prefill/node/04_tune_moe.sh [<hugging face repo id>]
set -euo pipefail
source "$(dirname "$0")/env.sh"
MODEL=${1:-$(sed -n 's/^model_path: *\([^ #]*\).*/\1/p' "$IV_REPO/agentic_prefill/e2/e2.yaml")}
OUT=$C_RESULTS/node/moe_tuning-$(date +%Y%m%d_%H%M%S)
container_running || { echo "container $IV_CONTAINER not running: bash agentic_prefill/node/02_start_container.sh"; exit 1; }
# ray, under the image's pins (configs/pod.yaml extra_packages; needs network once).
in_container 'python -c "import ray" 2>/dev/null || uv pip install --quiet --python "$(command -v python)" \
    -c /sgl-workspace/constraints.txt ray==2.59.0'
in_container "python -m agentic_prefill.node.moe_tune $MODEL $OUT"
echo "log and config copy in $IV_DATA/results/${OUT#"$C_RESULTS"/}"
