#!/usr/bin/env bash
# E4's summary without Docker (e4/summarize.py) of one campaign, or of several read as one (small repeat): runs.csv and
# summary.txt in the first one's results directory (first's is small's); summary.txt printed. On a copy of the results elsewhere:
# python3 -m agentic_prefill.e4.summarize <dir> [<dir> ...].
#     bash agentic_prefill/native/e4_summarize.sh <campaign> [<campaign> ...]
set -euo pipefail
source "$(dirname "$0")/env.sh"
[ $# -gt 0 ] || { echo "a campaign: smoke, pilot, first, small, repeat or decode_cache (small repeat: both as one)"; exit 1; }
activate_runtime
cd "$IV_REPO"
DIRECTORIES=()
for campaign in "$@"; do
    directory=$(python -m agentic_prefill.e4.plan "$campaign" --results-name)
    DIRECTORIES+=("$IV_RESULTS/e4/$directory")
done
python -m agentic_prefill.e4.summarize "${DIRECTORIES[@]}"
echo "in ${DIRECTORIES[0]}: runs.csv, summary.txt"
echo "type back the whole of ${DIRECTORIES[0]}/summary.txt (printed above)"
