#!/usr/bin/env bash
# E1b without Docker (agentic_prefill/README.md, "E1b"): its driver (e1b/run.py) in SGLang's venv on the host,
# detached from this shell (setsid), so that the session can end while it runs. It prints the plan and its time
# estimate first (~0.3 h for smoke, plus ~10 min of JIT compiles at the first engine start; ~0.9 h for small;
# ~0.1 h for moe_smoke, ~1.3 h for moe).
#     bash agentic_prefill/native/e1b_run.sh <campaign: smoke | small | moe_smoke | moe> [--config <e1b.yaml>] [--foreground]
# Its log: $IV_DATA/native/results/e1b/<campaign>/driver-<time>.log; its results beside it (run.py's docstring), and
# sglang_pip_freeze.txt, the environment it ran. The same command resumes a stopped or failed campaign: the finished
# runs are skipped (steps.jsonl). Stop it with bash agentic_prefill/native/e1b_stop.sh.
set -euo pipefail
source "$(dirname "$0")/env.sh"
CAMPAIGN=${1:?a campaign of agentic_prefill/e1b/e1b.yaml: smoke, small, moe_smoke or moe}
shift
FOREGROUND=
OPTIONS=()
for argument in "$@"; do
    if [ "$argument" = --foreground ]; then FOREGROUND=1; else OPTIONS+=("$argument"); fi
done
require_pinned_sglang
# Only this user's processes: the host may run others' (the bracketed patterns do not match pgrep itself).
if pgrep -u "$USER" -f 'agentic_prefill[.](e1|e1b|e2|e3|zgrid)[.]run' > /dev/null; then
    echo "an E1, E1b, E2, E3 or z-grid driver of yours is already running: stop it first (its native/*_stop.sh)"; exit 1
fi
if pgrep -u "$USER" -f 'sglang[.]launch_server|sglang::' > /dev/null; then
    echo "an SGLang server of yours is already running (MoE tuning? an old run?): stop it first"; exit 1
fi
activate_runtime
cd "$IV_REPO"
python -m agentic_prefill.e1b.run "$CAMPAIGN" --plan --results-dir "$IV_RESULTS/e1b" ${OPTIONS[@]+"${OPTIONS[@]}"}
CAMPAIGN_DIR=$IV_RESULTS/e1b/$CAMPAIGN
mkdir -p "$CAMPAIGN_DIR"
cp "$IV_NATIVE/pip_freeze.txt" "$CAMPAIGN_DIR/sglang_pip_freeze.txt"
LOG=$CAMPAIGN_DIR/driver-$(date +%Y%m%d_%H%M%S).log
# The readback requires the installed build's version (its +g<hash> is native.yaml's commit) in place of the image's.
COMMAND=(python -m agentic_prefill.e1b.run "$CAMPAIGN" --results-dir "$IV_RESULTS/e1b"
         --moe-config-dir "$IV_MOE_CONFIGS" --sglang-version "$(installed_sglang_version)"
         ${OPTIONS[@]+"${OPTIONS[@]}"})
if [ -n "$FOREGROUND" ]; then
    "${COMMAND[@]}" 2>&1 | tee -a "$LOG"
    exit "${PIPESTATUS[0]}"
fi
setsid nohup "${COMMAND[@]}" >> "$LOG" 2>&1 < /dev/null &
echo
echo "E1b '$CAMPAIGN' started (driver pid $!). Follow it (Ctrl-C leaves it running):"
echo "    tail -f $LOG"
echo "Stop it: bash agentic_prefill/native/e1b_stop.sh"
echo "Once it ends ('campaign $CAMPAIGN: ... runs finished' in the log): bash agentic_prefill/native/e1b_summarize.sh $CAMPAIGN"
