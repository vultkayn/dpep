#!/usr/bin/env bash
# The z-grid without Docker (agentic_prefill/README.md, "Z-grid"): its driver (zgrid/run.py) in SGLang's venv on the
# host, detached from this shell (setsid), so that the session can end while it runs. It prints the plan and its time
# estimate first (~20 min for smoke, ~1 h for full).
#     bash agentic_prefill/native/zgrid_run.sh <campaign: smoke | full> [--layouts S-D8 ...] [--foreground]
# Its log: $IV_DATA/native/results/zgrid/<campaign>/driver-<time>.log; its results beside it (run.py's docstring). The
# same command resumes a stopped or failed campaign: the cells already measured are skipped. Stop it with
# bash agentic_prefill/native/zgrid_stop.sh.
set -euo pipefail
source "$(dirname "$0")/env.sh"
CAMPAIGN=${1:?a campaign of agentic_prefill/zgrid/zgrid.yaml: smoke or full}
shift
FOREGROUND=
OPTIONS=()
for argument in "$@"; do
    if [ "$argument" = --foreground ]; then FOREGROUND=1; else OPTIONS+=("$argument"); fi
done
require_pinned_sglang
# Only this user's processes: the host may run others' (the bracketed patterns do not match pgrep itself).
if pgrep -u "$USER" -f 'agentic_prefill[.](e1|e2|e3|zgrid)[.]run' > /dev/null; then
    echo "an E1, E2, E3 or z-grid driver of yours is already running: stop it first (e1_stop.sh, e2_stop.sh, e3_stop.sh or zgrid_stop.sh)"; exit 1
fi
if pgrep -u "$USER" -f 'sglang[.]launch_server|sglang::' > /dev/null; then
    echo "an SGLang server of yours is already running (MoE tuning? an old run?): stop it first"; exit 1
fi
activate_runtime
cd "$IV_REPO"
python -m agentic_prefill.zgrid.run "$CAMPAIGN" --plan --results-dir "$IV_RESULTS/zgrid" ${OPTIONS[@]+"${OPTIONS[@]}"}
CAMPAIGN_DIR=$IV_RESULTS/zgrid/$CAMPAIGN
mkdir -p "$CAMPAIGN_DIR"
cp "$IV_NATIVE/pip_freeze.txt" "$CAMPAIGN_DIR/sglang_pip_freeze.txt"
LOG=$CAMPAIGN_DIR/driver-$(date +%Y%m%d_%H%M%S).log
# The readback requires the installed build's version (its +g<hash> is native.yaml's commit) in place of the image's.
COMMAND=(python -m agentic_prefill.zgrid.run "$CAMPAIGN" --results-dir "$IV_RESULTS/zgrid"
         --moe-config-dir "$IV_MOE_CONFIGS" --sglang-version "$(installed_sglang_version)"
         ${OPTIONS[@]+"${OPTIONS[@]}"})
if [ -n "$FOREGROUND" ]; then
    "${COMMAND[@]}" 2>&1 | tee -a "$LOG"
    exit "${PIPESTATUS[0]}"
fi
setsid nohup "${COMMAND[@]}" >> "$LOG" 2>&1 < /dev/null &
echo
echo "z-grid '$CAMPAIGN' started (driver pid $!). Follow it (Ctrl-C leaves it running):"
echo "    tail -f $LOG"
echo "Stop it: bash agentic_prefill/native/zgrid_stop.sh"
echo "Once it ends ('campaign $CAMPAIGN: ... cells measured' in the log): bash agentic_prefill/native/zgrid_summarize.sh $CAMPAIGN"
