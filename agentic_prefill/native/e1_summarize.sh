#!/usr/bin/env bash
# E1's summary of a campaign without Docker (e1/summarize.py): chunks.csv, injections.csv, cells.csv, phantoms.csv,
# fits.csv, h1.csv and summary.txt in its results directory; summary.txt printed. On a copy of the results elsewhere:
# python3 -m agentic_prefill.e1.summarize <dir>.
#     bash agentic_prefill/native/e1_summarize.sh <campaign>
set -euo pipefail
source "$(dirname "$0")/env.sh"
CAMPAIGN=${1:?a campaign: smoke or small}
activate_runtime
cd "$IV_REPO"
python -m agentic_prefill.e1.summarize "$IV_RESULTS/e1/$CAMPAIGN"
echo "in $IV_RESULTS/e1/$CAMPAIGN: chunks.csv, injections.csv, cells.csv, phantoms.csv, fits.csv, h1.csv, summary.txt"
echo "type back the whole of $IV_RESULTS/e1/$CAMPAIGN/summary.txt (printed above)"
