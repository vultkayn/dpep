#!/usr/bin/env bash
# E3 without Docker (agentic_prefill/README.md, "E3"): its driver (e3/run.py) in SGLang's venv on the host, detached
# from this shell (setsid), so that the session can end while it runs. It prints the plans and their time estimates
# first (smoke ~20 min; pilot ~3 h; load_sweep ~11.5 h, plus ~10 min of JIT compiles at the first engine start if E1 has
# not compiled them). Several campaigns run one after the other: `pilot load_sweep` takes load_sweep's loads from the pilot's knees.
#     bash agentic_prefill/native/e3_run.sh <campaign: smoke | smoke_work_aware | pilot | load_sweep | small | sweep
#         | smoke_tcp_slo | tcp_slo> [...] [--config <e3.yaml>] [--foreground] [--accept-other-build]
# Its log: $IV_DATA/native/results/e3/driver-<time>.log; the results under $IV_DATA/native/results/e3/<campaign>/
# (run.py's docstring), and sglang_pip_freeze.txt, the environment it ran. The same command resumes a stopped or failed
# campaign: the finished runs are skipped (steps.jsonl); it refuses to mix runs of two SGLang builds in one campaign's
# results, unless given --accept-other-build, or beside runs of another load or window. Stop it with bash agentic_prefill/native/e3_stop.sh.
set -euo pipefail
source "$(dirname "$0")/env.sh"
CAMPAIGNS=()
FOREGROUND=
OPTIONS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --foreground) FOREGROUND=1 ;;
        --config) OPTIONS+=("$1" "$2"); shift ;;
        --*) OPTIONS+=("$1") ;;
        *) CAMPAIGNS+=("$1") ;;
    esac
    shift
done
[ ${#CAMPAIGNS[@]} -gt 0 ] || { echo "campaigns of agentic_prefill/e3/e3.yaml: smoke, pilot, load_sweep (e.g. pilot load_sweep)"; exit 1; }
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
python -m agentic_prefill.e3.run "${CAMPAIGNS[@]}" --plan --results-dir "$IV_RESULTS/e3" ${OPTIONS[@]+"${OPTIONS[@]}"}
mkdir -p "$IV_RESULTS/e3"
for campaign in "${CAMPAIGNS[@]}"; do
    mkdir -p "$IV_RESULTS/e3/$campaign"
    cp "$IV_NATIVE/pip_freeze.txt" "$IV_RESULTS/e3/$campaign/sglang_pip_freeze.txt"
done
LOG=$IV_RESULTS/e3/driver-$(date +%Y%m%d_%H%M%S).log
# The readback requires the installed build's version (its +g<hash> is native.yaml's commit) in place of the image's.
COMMAND=(python -m agentic_prefill.e3.run "${CAMPAIGNS[@]}" --results-dir "$IV_RESULTS/e3"
         --moe-config-dir "$IV_MOE_CONFIGS" --sglang-version "$(installed_sglang_version)"
         ${OPTIONS[@]+"${OPTIONS[@]}"})
if [ -n "$FOREGROUND" ]; then
    "${COMMAND[@]}" 2>&1 | tee -a "$LOG"
    exit "${PIPESTATUS[0]}"
fi
setsid nohup "${COMMAND[@]}" >> "$LOG" 2>&1 < /dev/null &
echo
echo "E3 '${CAMPAIGNS[*]}' started (driver pid $!). Follow it (Ctrl-C leaves it running):"
echo "    tail -f $LOG"
echo "Stop it: bash agentic_prefill/native/e3_stop.sh"
echo "Once it ends ('campaign <name>: ...' in the log, per campaign): bash agentic_prefill/native/e3_summarize.sh <campaign>"
