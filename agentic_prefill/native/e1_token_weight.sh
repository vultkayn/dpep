#!/usr/bin/env bash
# ATOM's per-token weight w for phase 2 of the PrefillDelayer port (--atom-prefill-delayer-balance-token-weight,
# e3.yaml's work_aware setting token_weight) from an E1 campaign, without Docker (e1/token_weight.py): w = γ/δ of
# E1's cost fit per (batching, B, K_d), a bootstrap interval, ATOM's form fitted alone beside it; token_weight.csv and
# token_weight.txt in its results directory, token_weight.txt printed. Reads the step logs (summarize.py need not have
# run). On a copy of the results elsewhere: python3 -m agentic_prefill.e1.token_weight <dir>.
#     bash agentic_prefill/native/e1_token_weight.sh <campaign> [--resamples N] [--seed S]
set -euo pipefail
source "$(dirname "$0")/env.sh"
CAMPAIGN=${1:?a campaign: small (smoke has too few cells for the W fit)}
shift
activate_runtime
cd "$IV_REPO"
python -m agentic_prefill.e1.token_weight "$IV_RESULTS/e1/$CAMPAIGN" "$@"
echo "in $IV_RESULTS/e1/$CAMPAIGN: token_weight.csv, token_weight.txt"
echo "type back the whole of $IV_RESULTS/e1/$CAMPAIGN/token_weight.txt (printed above)"
