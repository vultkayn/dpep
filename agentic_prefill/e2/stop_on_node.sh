#!/usr/bin/env bash
# Stop E2's driver: SIGTERM, on which it stops its SGLang server (SIGTERM to the server's process group, SIGKILL
# after configs/engine.yaml's stop_timeout_s, 120 s) and exits; the run in progress is not recorded and is rerun
# when the campaign is resumed. Whatever SGLang process is left after 180 s is killed. Then the GPUs' memory.
#     bash agentic_prefill/e2/stop_on_node.sh
set -euo pipefail
source "$(dirname "$0")/../node/env.sh"
container_running || { echo "container $IV_CONTAINER not running: nothing to stop"; exit 0; }
# The bracketed patterns do not match the bash -c that runs pgrep and pkill.
in_container "pkill -TERM -f 'agentic_prefill[.]e2[.]run'" && echo "SIGTERM sent to the E2 driver" \
    || echo "no E2 driver running"
for _ in $(seq 36); do
    in_container "pgrep -f 'agentic_prefill[.]e2[.]run|sglang[.]launch_server|sglang::' >/dev/null" || break
    sleep 5
done
if in_container "pgrep -f 'agentic_prefill[.]e2[.]run|sglang[.]launch_server|sglang::' >/dev/null"; then
    echo "still running after 180 s: SIGKILL"
    in_container "pkill -KILL -f 'agentic_prefill[.]e2[.]run|sglang[.]launch_server|sglang::'" || true
    sleep 5
fi
nvidia-smi --query-gpu=index,memory.used --format=csv
