#!/usr/bin/env bash
# E2's summary of a campaign (summarize.py): runs.csv, cells.csv and summary.txt in its results directory, printed.
# Runs in the container; on a copy of the results elsewhere: python3 -m agentic_prefill.e2.summarize <dir>.
#     bash agentic_prefill/e2/summarize_on_node.sh <campaign> [--traces]
# --traces adds I(t) from the traced runs' kernel traces (minutes; check the smoke campaign's first: summarize.py).
set -euo pipefail
source "$(dirname "$0")/../node/env.sh"
CAMPAIGN=${1:?a campaign: smoke or full}
container_running || { echo "container $IV_CONTAINER not running: bash agentic_prefill/node/02_start_container.sh"; exit 1; }
in_container "python -m agentic_prefill.e2.summarize $C_RESULTS/e2/$CAMPAIGN ${2:-}"
echo "in $IV_DATA/results/e2/$CAMPAIGN: runs.csv, cells.csv, summary.txt"
