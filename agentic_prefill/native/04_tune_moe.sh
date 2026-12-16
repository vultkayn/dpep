#!/usr/bin/env bash
# Step 4 without Docker (recommended, once per model; agentic_prefill/README.md, "Node without Docker"): the fused MoE's
# tuned Triton config at EP 8 (node/moe_tune.py with node.yaml's grid and batch sizes), kept in
# $IV_DATA/native/moe_configs for every later engine. Without it SGLang falls back to its default config for
# E=16,N=768 (none ships for A100) and warns at each engine start; E2 runs either way, slower in the MoE.
# ~25 min on the 8xA100 node (24.8 min measured, 2026-12-09: 264 configs x 11 batch sizes). The tuning script is
# the SGLang checkout's (IV_SGLANG_SRC, at the pinned commit).
# E4's servers run EP 2 and EP 4, each with a config of its own (optional too): --ep-size 2, then --ep-size 4.
#     bash agentic_prefill/native/04_tune_moe.sh [<hugging face repo id>] [--ep-size <n>]
set -euo pipefail
source "$(dirname "$0")/env.sh"
MODEL=
OPTIONS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --ep-size) OPTIONS+=("$1" "${2:?--ep-size <n>}"); shift ;;
        *) MODEL=$1 ;;
    esac
    shift
done
MODEL=${MODEL:-$(sed -n 's/^model_path: *\([^ #]*\).*/\1/p' "$IV_REPO/agentic_prefill/e2/e2.yaml")}
OUT=$IV_RESULTS/node/moe_tuning-$(date +%Y%m%d_%H%M%S)
require_pinned_sglang
require_pinned_checkout
if pgrep -u "$USER" -f 'sglang[.]launch_server|sglang::' > /dev/null; then
    echo "an SGLang server of yours is running (an E2 campaign? bash agentic_prefill/native/e2_stop.sh): stop it first"
    exit 1
fi
activate_runtime
# The tuning script's ray (node.yaml extra_packages), constrained to the installed versions, so that it changes
# none of SGLang's (as the image's constraints file does; needs network once). Without the editable ivsg, whose
# "-e file://..." line uv refuses as a constraint ("Unnamed requirements are not allowed as constraints").
if ! python -c "import ray" 2> /dev/null; then
    uv pip freeze --python "$IV_PYTHON" --exclude-editable > "$IV_NATIVE/constraints.txt"
    with_proxy uv pip install --python "$IV_PYTHON" -c "$IV_NATIVE/constraints.txt" \
        "$(sed -n 's/^ *extra_packages: *\[\([^],]*\).*/\1/p' "$IV_REPO/agentic_prefill/node/node.yaml")"
fi
cd "$IV_REPO"
python -m agentic_prefill.node.moe_tune "$MODEL" "$OUT" --moe-config-dir "$IV_MOE_CONFIGS" \
    --tuning-script "$IV_SGLANG_SRC/benchmark/kernels/fused_moe_triton/tuning_fused_moe_triton.py" \
    ${OPTIONS[@]+"${OPTIONS[@]}"}
echo "log and config copy in $OUT"
