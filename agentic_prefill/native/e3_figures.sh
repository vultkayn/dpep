#!/usr/bin/env bash
# E3's figures of a campaign, drawn on the node from its turn and step logs (e3/figures.py: what each shows), into
# <campaign>/figures/*.png. Then digest.csv, e3_summarize.sh's row per run, printed: a few KB, the part to take off the
# node. Needs matplotlib in the venv; --install-matplotlib adds it (from the package index the node is set up with).
#     bash agentic_prefill/native/e3_figures.sh <campaign> [--install-matplotlib]
set -euo pipefail
source "$(dirname "$0")/env.sh"
CAMPAIGN=${1:?a campaign: smoke, pilot, load_sweep, sweep, small, smoke_tcp_slo or tcp_slo}
activate_runtime
cd "$IV_REPO"
if [ "${2:-}" = --install-matplotlib ]; then uv pip install --python "$(command -v python)" matplotlib; fi
python -m agentic_prefill.e3.figures "$IV_RESULTS/e3/$CAMPAIGN"
DIGEST=$IV_RESULTS/e3/$CAMPAIGN/digest.csv
if [ -f "$DIGEST" ]; then
    echo "$DIGEST, $(wc -c < "$DIGEST") bytes:"
    cat "$DIGEST"
else
    echo "no digest.csv yet: bash agentic_prefill/native/e3_summarize.sh $CAMPAIGN"
fi
