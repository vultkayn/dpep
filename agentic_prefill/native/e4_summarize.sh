#!/usr/bin/env bash
# E4's summary without Docker (e4/summarize.py) of one campaign, or of several read as one (small repeat): runs.csv and
# summary.txt in the first one's results directory; summary.txt printed. On a copy of the results elsewhere:
# python3 -m agentic_prefill.e4.summarize <dir> [<dir> ...].
#     bash agentic_prefill/native/e4_summarize.sh <campaign> [<campaign> ...]
set -euo pipefail
source "$(dirname "$0")/env.sh"
[ $# -gt 0 ] || { echo "a campaign: smoke, pilot, small, repeat or decode_cache (small repeat: both as one)"; exit 1; }
activate_runtime
cd "$IV_REPO"
python -m agentic_prefill.e4.summarize "${@/#/$IV_RESULTS/e4/}"
echo "in $IV_RESULTS/e4/$1: runs.csv, summary.txt"
echo "type back the whole of $IV_RESULTS/e4/$1/summary.txt (printed above)"
