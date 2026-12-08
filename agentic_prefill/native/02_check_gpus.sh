#!/usr/bin/env bash
# Step 2 without Docker (agentic_prefill/README.md, "Node without Docker"): can the installed SGLang's CUDA run here?
# The CUDA toolkit SGLang's JIT kernels compile with, then node/gpu_smoke.py in SGLang's Python: CUDA contexts, matmul,
# Triton JIT, NCCL all-reduce over every GPU. ~3 min (estimate).
#     bash agentic_prefill/native/02_check_gpus.sh
# Writes $IV_DATA/native/results/node/gpus-<time>/ and ends with PASSED or FAILED. The terminal's lines are the report.
set -uo pipefail
source "$(dirname "$0")/env.sh"
require_pinned_sglang || exit 1
OUT=$IV_RESULTS/node/gpus-$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT"
CUDA_RELEASE=$(cuda_toolkit_release)
if [ "$CUDA_RELEASE" != "$IV_CUDA_VERSION" ]; then
    echo "FAILED: no CUDA $IV_CUDA_VERSION toolkit at $IV_CUDA_HOME (found: ${CUDA_RELEASE:-none}); set IV_CUDA_HOME" \
         "(00_check_host.sh's warning says how to install one without root)"
    exit 1
fi
echo "CUDA toolkit $CUDA_RELEASE at $IV_CUDA_HOME; SGLang $(installed_sglang_version)"
activate_runtime
nvidia-smi > "$OUT/nvidia_smi.txt" 2>&1
echo "== GPU check (CUDA contexts, matmul, Triton, NCCL over $(nvidia-smi -L | wc -l) GPUs)"
python "$IV_REPO/agentic_prefill/node/gpu_smoke.py" "$OUT/gpu_smoke.json" 2>&1 | tee "$OUT/gpu_smoke.log"
STATUS=${PIPESTATUS[0]}
echo
if [ "$STATUS" -eq 0 ]; then
    echo "PASSED: everything in $OUT"
else
    echo "FAILED (status $STATUS): the FAIL lines above; everything in $OUT"
fi
exit "$STATUS"
