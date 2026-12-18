#!/usr/bin/env bash
# E3's summary of a campaign without Docker (e3/summarize.py): summary.txt, runs.csv and the agentic metrics' CSVs
# (thoughts.csv, trajectories.csv, thought_bins.csv) in its results directory, and digest.csv, a row per run in a few KB,
# the file to take off the node, with plans.txt if the campaign runs sarathi-tcp-slo (its plans, pass times and refit);
# summary.txt printed. The figures: e3_figures.sh, on the node. E1's
# $IV_RESULTS/e1/small/fits.csv, when it exists, gives a lone prefill's time f (else no p* in the agentic metrics); for
# a campaign of another model, the E1 campaign its config names (analysis.e1_campaign).
# I_work's w0 is e3.yaml's work_weight_tokens (--work-weight <tokens> to set it). On a copy of the results elsewhere:
# python3 -m agentic_prefill.e3.summarize <dir>.
#     bash agentic_prefill/native/e3_summarize.sh <campaign> [--work-weight <tokens>]
set -euo pipefail
source "$(dirname "$0")/env.sh"
CAMPAIGN=${1:?a campaign: smoke, pilot, load_sweep, sweep, small, smoke_tcp_slo or tcp_slo}
shift
activate_runtime
cd "$IV_REPO"
python -m agentic_prefill.e3.summarize "$IV_RESULTS/e3/$CAMPAIGN" "$@"
echo "in $IV_RESULTS/e3/$CAMPAIGN: summary.txt, runs.csv, digest.csv ($(wc -c < "$IV_RESULTS/e3/$CAMPAIGN/digest.csv") bytes: the one to"
echo "send back), thoughts.csv, trajectories.csv, thought_bins.csv"
PLANS=$IV_RESULTS/e3/$CAMPAIGN/plans.txt
if [ -f "$PLANS" ]; then echo "and plans.txt ($(wc -c < "$PLANS") bytes: send it back too)"; fi
echo "figures: bash agentic_prefill/native/e3_figures.sh $CAMPAIGN"
