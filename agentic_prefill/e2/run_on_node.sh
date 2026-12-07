#!/usr/bin/env bash
# E2 on the node: the campaign's driver (run.py) in the container, detached from this shell so that the session can
# end while it runs (plan.py prints the plan and its time estimate first: ~15 min for smoke, ~3.5 h for full).
#     bash agentic_prefill/e2/run_on_node.sh <campaign: smoke | full> [--foreground]
# Its log: $IV_DATA/results/e2/<campaign>/driver-<time>.log; its results beside it (run.py's docstring). The same
# command resumes a stopped or failed campaign: the finished runs are skipped (steps.jsonl). Stop it with
# bash agentic_prefill/e2/stop_on_node.sh.
set -euo pipefail
source "$(dirname "$0")/../node/env.sh"
CAMPAIGN=${1:?a campaign of agentic_prefill/e2/e2.yaml: smoke or full}
container_running || { echo "container $IV_CONTAINER not running: bash agentic_prefill/node/02_start_container.sh"; exit 1; }
# The bracketed patterns do not match the bash -c that runs pgrep.
if in_container "pgrep -f 'agentic_prefill[.]e2[.]run' >/dev/null"; then
    echo "an E2 driver is already running in $IV_CONTAINER: bash agentic_prefill/e2/stop_on_node.sh first"; exit 1
fi
if in_container "pgrep -f 'sglang[.]launch_server' >/dev/null"; then
    echo "an SGLang server is already running in $IV_CONTAINER (MoE tuning? an old run?): stop it first"; exit 1
fi
in_container "python -m agentic_prefill.e2.plan $CAMPAIGN"
LOG_NAME=driver-$(date +%Y%m%d_%H%M%S).log
in_container "mkdir -p $C_RESULTS/e2/$CAMPAIGN"
COMMAND="python -m agentic_prefill.e2.run $CAMPAIGN --results-dir $C_RESULTS/e2 >> $C_RESULTS/e2/$CAMPAIGN/$LOG_NAME 2>&1"
if [ "${2:-}" = --foreground ]; then
    in_container "$COMMAND" & DRIVER=$!
    sleep 2
    tail -n +1 -f "$IV_DATA/results/e2/$CAMPAIGN/$LOG_NAME" --pid=$DRIVER
    wait $DRIVER
else
    docker exec -d "$IV_CONTAINER" bash -c "source $C_ENV_FILE && cd $C_REPO && exec $COMMAND"
    echo
    echo "E2 '$CAMPAIGN' started in $IV_CONTAINER. Follow it (Ctrl-C leaves it running):"
    echo "    tail -f $IV_DATA/results/e2/$CAMPAIGN/$LOG_NAME"
    echo "Stop it: bash agentic_prefill/e2/stop_on_node.sh"
    echo "Once it ends ('campaign $CAMPAIGN: ... runs finished' in the log): bash agentic_prefill/e2/summarize_on_node.sh $CAMPAIGN"
fi
