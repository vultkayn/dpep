#!/usr/bin/env bash
# E1b's summary of a campaign without Docker (e1b/summarize.py): chunks.csv, injections.csv, cells.csv, barrier.csv,
# fits.csv, moe.csv, moe_forwards.csv and summary.txt in its results directory; summary.txt printed. A trace window the driver did not reduce (a
# stopped driver) is reduced first. On a copy of the results elsewhere: python3 -m agentic_prefill.e1b.summarize <dir>.
#     bash agentic_prefill/native/e1b_summarize.sh <campaign>
set -euo pipefail
source "$(dirname "$0")/env.sh"
CAMPAIGN=${1:?a campaign: smoke, small, moe_smoke or moe}
activate_runtime
cd "$IV_REPO"
python -m agentic_prefill.e1b.summarize "$IV_RESULTS/e1b/$CAMPAIGN"
echo "in $IV_RESULTS/e1b/$CAMPAIGN: chunks.csv, injections.csv, cells.csv, barrier.csv, fits.csv, moe.csv, moe_forwards.csv, summary.txt"
echo "type back the whole of $IV_RESULTS/e1b/$CAMPAIGN/summary.txt (printed above)"
