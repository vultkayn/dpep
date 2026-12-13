#!/usr/bin/env bash
# Stop E1b's driver without Docker: SIGTERM, on which it stops its SGLang server (SIGTERM to the server's process
# group, SIGKILL after configs/engine.yaml's stop_timeout_s, 120 s) and exits; the run in progress is not recorded and
# is rerun when the campaign is resumed, and the engine's trace windows are reduced by e1b_summarize.sh. Whatever
# SGLang process of this user is left after 180 s is killed. Then the GPUs' memory. Only this user's processes: the
# host may run others'.
#     bash agentic_prefill/native/e1b_stop.sh
set -uo pipefail
PATTERN='agentic_prefill[.]e1b[.]run|sglang[.]launch_server|sglang::'   # bracketed: pgrep does not match itself
pkill -TERM -u "$USER" -f 'agentic_prefill[.]e1b[.]run' && echo "SIGTERM sent to the E1b driver" || echo "no E1b driver running"
for _ in $(seq 36); do
    pgrep -u "$USER" -f "$PATTERN" > /dev/null || break
    sleep 5
done
if pgrep -u "$USER" -f "$PATTERN" > /dev/null; then
    echo "still running after 180 s: SIGKILL"
    pkill -KILL -u "$USER" -f "$PATTERN" || true
    sleep 5
fi
nvidia-smi --query-gpu=index,memory.used --format=csv
