#!/usr/bin/env bash
# E2 without Docker (agentic_prefill/README.md, "Node without Docker"): the campaign's driver (e2/run.py) in SGLang's
# venv on the host, detached from this shell (setsid), so that the session can end while it runs. plan.py prints the
# plan and its time estimate first (~15 min for smoke, ~3.5 h for full).
#     bash agentic_prefill/native/e2_run.sh <campaign: smoke | full> [--config <e2.yaml>] [--foreground]
# On Qwen3.5-35B-A3B: <qwen35_smoke | qwen35_full> --config agentic_prefill/e2/e2_qwen35.yaml.
# Its log: $IV_DATA/native/results/e2/<campaign>/driver-<time>.log; its results beside it (run.py's docstring), and
# sglang_pip_freeze.txt, the environment it ran. The same command resumes a stopped or failed campaign: the
# finished runs are skipped (steps.jsonl). Stop it with bash agentic_prefill/native/e2_stop.sh.
set -euo pipefail
source "$(dirname "$0")/env.sh"
CAMPAIGN=${1:?a campaign of agentic_prefill/e2/e2.yaml: smoke or full}
shift
FOREGROUND=
OPTIONS=()
for argument in "$@"; do
    if [ "$argument" = --foreground ]; then FOREGROUND=1; else OPTIONS+=("$argument"); fi
done
require_pinned_sglang
# Only this user's processes: the host may run others' (the bracketed patterns do not match pgrep itself).
if pgrep -u "$USER" -f 'agentic_prefill[.](e1|e1b|e2|e3|e4|zgrid)[.]run' > /dev/null; then
    echo "an agentic_prefill driver of yours is already running: stop it first (its native/*_stop.sh)"; exit 1
fi
if pgrep -u "$USER" -f 'sglang[.]launch_server|sglang::' > /dev/null; then
    echo "an SGLang server of yours is already running (MoE tuning? an old run?): stop it first"; exit 1
fi
activate_runtime
cd "$IV_REPO"
python -m agentic_prefill.e2.plan "$CAMPAIGN" ${OPTIONS[@]+"${OPTIONS[@]}"}
CAMPAIGN_DIR=$IV_RESULTS/e2/$CAMPAIGN
mkdir -p "$CAMPAIGN_DIR"
cp "$IV_NATIVE/pip_freeze.txt" "$CAMPAIGN_DIR/sglang_pip_freeze.txt"
LOG=$CAMPAIGN_DIR/driver-$(date +%Y%m%d_%H%M%S).log
# The readback requires the installed build's version (its +g<hash> is native.yaml's commit) in place of the image's.
COMMAND=(python -m agentic_prefill.e2.run "$CAMPAIGN" --results-dir "$IV_RESULTS/e2"
         --moe-config-dir "$IV_MOE_CONFIGS" --sglang-version "$(installed_sglang_version)"
         ${OPTIONS[@]+"${OPTIONS[@]}"})
if [ -n "$FOREGROUND" ]; then
    "${COMMAND[@]}" 2>&1 | tee -a "$LOG"
    exit "${PIPESTATUS[0]}"
fi
setsid nohup "${COMMAND[@]}" >> "$LOG" 2>&1 < /dev/null &
echo
echo "E2 '$CAMPAIGN' started (driver pid $!). Follow it (Ctrl-C leaves it running):"
echo "    tail -f $LOG"
echo "Stop it: bash agentic_prefill/native/e2_stop.sh"
echo "Once it ends ('campaign $CAMPAIGN: ... runs finished' in the log): bash agentic_prefill/native/e2_summarize.sh $CAMPAIGN"
