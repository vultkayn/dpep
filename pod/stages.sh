#!/usr/bin/env bash
# client/run_stages.py in a tmux session that outlives the ssh session (PLAN §6.4): its output appended
# to <results_dir>/<platform_name>/stages.log, then a line "EXIT <status>". A rerun resumes after the
# finished steps (client/run_stages.py). Follow it with: tail -F <the log>.
#     bash pod/stages.sh <platform_name>
set -euo pipefail
REPOSITORY=$(cd "$(dirname "$0")/.." && pwd)
PLATFORM=$1
config() { python3 -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))[sys.argv[2]])' \
    "$REPOSITORY/configs/$1.yaml" "$2"; }
ENV_FILE=$(config pod env_file)
RESULTS_DIR=$(config pod results_dir)
LOG=$RESULTS_DIR/$PLATFORM/stages.log
mkdir -p "$RESULTS_DIR/$PLATFORM"
# The environment is sourced inside the session: a tmux server started earlier would not carry it.
tmux new-session -d -s "stages-$PLATFORM" "source $ENV_FILE && cd $REPOSITORY && \
$(config pod python) -m client.run_stages $REPOSITORY/configs $PLATFORM $RESULTS_DIR >> $LOG 2>&1; echo EXIT \$? >> $LOG"
echo "tmux session stages-$PLATFORM, log $LOG"
