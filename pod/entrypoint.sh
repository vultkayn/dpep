#!/usr/bin/env bash
# The image's command (pod/Dockerfile): the boot, then the stages if asked, then the pod held open, success or
# failure, for ssh and the copy back. RunPod restarts a container whose command exits, which would boot again.
# The pod's template sets PLATFORM, the name of a configs/platform_<name>.yaml, and STAGE: `stages` runs
# client/run_stages.py in tmux (pod/stages.sh), `none` waits for an operator.
set -uo pipefail
REPOSITORY=$(cd "$(dirname "$0")/.." && pwd)
STAGE=${STAGE:-}
PLATFORM=${PLATFORM:-}

if [ "$STAGE" != stages ] && [ "$STAGE" != none ]; then
    echo "STAGE='$STAGE': set it to stages or none in the pod's template"
elif [ ! -f "$REPOSITORY/configs/platform_$PLATFORM.yaml" ]; then
    echo "PLATFORM='$PLATFORM': no configs/platform_$PLATFORM.yaml; set it in the pod's template"
elif bash "$REPOSITORY/pod/bootstrap.sh" "$PLATFORM" && [ "$STAGE" = stages ]; then
    bash "$REPOSITORY/pod/stages.sh" "$PLATFORM"
fi
echo "holding the pod: stop it once the results are copied back"
exec sleep infinity
