#!/usr/bin/env bash
# E2's summary of a campaign without Docker (e2/summarize.py): runs.csv, cells.csv and summary.txt in its results
# directory, printed. On a copy of the results elsewhere: python3 -m agentic_prefill.e2.summarize <dir>.
#     bash agentic_prefill/native/e2_summarize.sh <campaign> [--traces]
# --traces adds I(t) from the traced runs' kernel traces (minutes; check the smoke campaign's first: summarize.py).
set -euo pipefail
source "$(dirname "$0")/env.sh"
CAMPAIGN=${1:?a campaign: smoke or full}
activate_runtime
cd "$IV_REPO"
python -m agentic_prefill.e2.summarize "$IV_RESULTS/e2/$CAMPAIGN" ${2:+"$2"}
echo "in $IV_RESULTS/e2/$CAMPAIGN: runs.csv, cells.csv, summary.txt"
