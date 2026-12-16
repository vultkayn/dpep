#!/usr/bin/env bash
# E4 without Docker (agentic_prefill/README.md, "E4"): its driver (e4/run.py) in SGLang's venv on the host, detached
# from this shell (setsid), so that the session can end while it runs. Needs Mooncake (05_install_mooncake.sh, once).
# It prints the plans and their time estimates first (smoke ~30 min; pilot ~30 min; first ~1.3 h; small and repeat
# ~8 h each; decode_cache ~50 min), and what is finished already. Several campaigns run one after the other: `pilot
# first` takes first's loads from the pilot's knee. first is 8 of small's runs, which small then skips.
#     bash agentic_prefill/native/e4_run.sh <campaign: smoke | pilot | first | small | repeat | decode_cache> [<campaign> ...]
#         [--config <e4.yaml>] [--foreground]
# Its log: $IV_DATA/native/results/e4/driver-<time>.log; the results under $IV_DATA/native/results/e4/<campaign>/
# (first's under small/; run.py's docstring), and sglang_pip_freeze.txt, the environment it ran. The same command resumes a stopped or failed
# campaign: the finished runs are skipped (steps.jsonl). Stop it with bash agentic_prefill/native/e4_stop.sh.
set -euo pipefail
source "$(dirname "$0")/env.sh"
CAMPAIGNS=()
FOREGROUND=
OPTIONS=()
CONFIG=()
while [ $# -gt 0 ]; do
    case "$1" in
        --foreground) FOREGROUND=1 ;;
        --config) CONFIG=("$1" "$2"); OPTIONS+=("$1" "$2"); shift ;;
        --*) OPTIONS+=("$1") ;;
        *) CAMPAIGNS+=("$1") ;;
    esac
    shift
done
[ ${#CAMPAIGNS[@]} -gt 0 ] || { echo "campaigns of agentic_prefill/e4/e4.yaml: smoke, pilot, first, small, repeat, decode_cache (e.g. pilot first)"; exit 1; }
require_pinned_sglang
require_mooncake
# Only this user's processes: the host may run others' (the bracketed patterns do not match pgrep itself).
if pgrep -u "$USER" -f 'agentic_prefill[.](e1|e1b|e2|e3|e4|zgrid)[.]run' > /dev/null; then
    echo "an agentic_prefill driver of yours is already running: stop it first (its native/*_stop.sh)"; exit 1
fi
if pgrep -u "$USER" -f 'sglang[.]launch_server|sglang::' > /dev/null; then
    echo "an SGLang server of yours is already running (MoE tuning? an old run?): stop it first"; exit 1
fi
activate_runtime
cd "$IV_REPO"
python -m agentic_prefill.e4.run "${CAMPAIGNS[@]}" --plan --results-dir "$IV_RESULTS/e4" ${OPTIONS[@]+"${OPTIONS[@]}"}
mkdir -p "$IV_RESULTS/e4"
for campaign in "${CAMPAIGNS[@]}"; do
    directory=$(python -m agentic_prefill.e4.plan "$campaign" --results-name ${CONFIG[@]+"${CONFIG[@]}"})
    mkdir -p "$IV_RESULTS/e4/$directory"
    cp "$IV_NATIVE/pip_freeze.txt" "$IV_RESULTS/e4/$directory/sglang_pip_freeze.txt"
done
LOG=$IV_RESULTS/e4/driver-$(date +%Y%m%d_%H%M%S).log
# The readback requires the installed build's version (its +g<hash> is native.yaml's commit) in place of the image's.
COMMAND=(python -m agentic_prefill.e4.run "${CAMPAIGNS[@]}" --results-dir "$IV_RESULTS/e4"
         --moe-config-dir "$IV_MOE_CONFIGS" --sglang-version "$(installed_sglang_version)"
         ${OPTIONS[@]+"${OPTIONS[@]}"})
if [ -n "$FOREGROUND" ]; then
    "${COMMAND[@]}" 2>&1 | tee -a "$LOG"
    exit "${PIPESTATUS[0]}"
fi
setsid nohup "${COMMAND[@]}" >> "$LOG" 2>&1 < /dev/null &
echo
echo "E4 '${CAMPAIGNS[*]}' started (driver pid $!). Follow it (Ctrl-C leaves it running):"
echo "    tail -f $LOG"
echo "Stop it: bash agentic_prefill/native/e4_stop.sh"
echo "Once it ends ('campaign <name>: ...' in the log, per campaign): bash agentic_prefill/native/e4_summarize.sh <campaign>"
