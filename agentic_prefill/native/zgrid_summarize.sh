#!/usr/bin/env bash
# The z-grid's summary of a campaign without Docker (zgrid/summarize.py): the measured CSVs, the plots (if the venv has
# matplotlib), summary.txt and grid.txt in its results directory; summary.txt printed. Windows a stopped driver left
# unreduced are reduced first. On a copy of the results elsewhere: python3 -m agentic_prefill.zgrid.summarize <dir>.
#     bash agentic_prefill/native/zgrid_summarize.sh <campaign>
set -euo pipefail
source "$(dirname "$0")/env.sh"
CAMPAIGN=${1:?a campaign: smoke or full}
activate_runtime
cd "$IV_REPO"
python -m agentic_prefill.zgrid.summarize "$IV_RESULTS/zgrid/$CAMPAIGN"
echo "in $IV_RESULTS/zgrid/$CAMPAIGN: measured*.csv, measured_*.png, summary.txt (type it back), grid.txt (the medians:"
echo "paste it back to redraw the plots on the dev box)"
