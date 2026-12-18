#!/usr/bin/env bash
# The figures of E1, E1b, E2 and E4 (e<n>/figures.py: what each shows), drawn on the node from the campaigns' logs, not
# from older CSVs, into <results>/<experiment>/<campaign>/figures/: *.png, and figures.md, which says what each figure
# answers, its axes and its sample. Needs matplotlib in the venv; --install-matplotlib adds it (from the package index the
# node is set up with). No GPU. E1b's trace windows not reduced yet are left to e1b_summarize.sh. Without a campaign,
# every one with results of the experiment, each apart; without an experiment, of the four. A campaign that fails does not
# stop the next ones. E4's campaigns named together are read as one, as e4_summarize.sh does (small repeat: both seeds),
# into the first one's figures-<a>+<b>/; first is small's.
#     bash agentic_prefill/native/figures.sh [--install-matplotlib] [e1|e1b|e2|e4 [<campaign> ...]]
set -euo pipefail
source "$(dirname "$0")/env.sh"
activate_runtime
cd "$IV_REPO"
if [ "${1:-}" = --install-matplotlib ]; then
    with_proxy uv pip install --python "$(command -v python)" matplotlib
    shift
fi
EXPERIMENTS=(e1 e1b e2 e4)
[ $# -eq 0 ] || { EXPERIMENTS=("$1"); shift; }
FAILED=()
for experiment in "${EXPERIMENTS[@]}"; do
    [ -f "agentic_prefill/$experiment/figures.py" ] || { echo "no figures for $experiment: e1, e1b, e2 or e4"; exit 1; }
    CAMPAIGNS=("$@")
    if [ $# -eq 0 ]; then
        for plan in "$IV_RESULTS/$experiment"/*/plan.json; do
            [ ! -f "$plan" ] || CAMPAIGNS+=("$(basename "$(dirname "$plan")")")
        done
        [ ${#CAMPAIGNS[@]} -gt 0 ] || echo "$experiment: no campaign in $IV_RESULTS/$experiment"
    fi
    if [ "$experiment" = e4 ] && [ ${#CAMPAIGNS[@]} -gt 1 ] && [ $# -gt 0 ]; then
        DIRECTORIES=()
        for campaign in "${CAMPAIGNS[@]}"; do
            DIRECTORIES+=("$IV_RESULTS/e4/$(python -m agentic_prefill.e4.plan "$campaign" --results-name)")
        done
        echo "== e4 ${CAMPAIGNS[*]}, read as one"
        python -m agentic_prefill.e4.figures "${DIRECTORIES[@]}" \
            --out "${DIRECTORIES[0]}/figures-$(IFS=+; echo "${CAMPAIGNS[*]}")" || FAILED+=("e4/$(IFS=+; echo "${CAMPAIGNS[*]}")")
        continue
    fi
    for campaign in ${CAMPAIGNS[@]+"${CAMPAIGNS[@]}"}; do
        echo "== $experiment $campaign"
        python -m "agentic_prefill.$experiment.figures" "$IV_RESULTS/$experiment/$campaign" \
            || FAILED+=("$experiment/$campaign")
    done
done
if [ ${#FAILED[@]} -gt 0 ]; then
    echo "not drawn (the error is above): ${FAILED[*]}"
    exit 1
fi
