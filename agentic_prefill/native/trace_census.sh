#!/usr/bin/env bash
# The kernel names of a campaign's first trace (analysis/kernel_census.py), for configs/kernel_classes.yaml when
# e2_summarize.sh --traces reports a window "not split": its MoE gathers and combines, and the unmatched kernels
# launched at least once per layer, by count. A few lines, to type back.
#     bash agentic_prefill/native/trace_census.sh <campaign: smoke | full> [--min-count N] [--width W]
set -euo pipefail
source "$(dirname "$0")/env.sh"
CAMPAIGN=${1:?a campaign: smoke or full}
activate_runtime
cd "$IV_REPO"
python -m analysis.kernel_census "$IV_RESULTS/e2/$CAMPAIGN" "${@:2}"
