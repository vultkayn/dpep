#!/usr/bin/env bash
# A results directory as one tar to send back (to the dev box's ignored results/), traces left out unless asked.
#     bash agentic_prefill/node/collect_results.sh <dir under $IV_DATA/results, e.g. e2/full or node> [--with-traces]
# Writes $IV_DATA/<dir with / as _>-<time>.tar.gz and prints its size. The container runs as root, so the results
# are root's on the host: tar reads them; to delete them, use sudo or the container (docker exec ... rm -rf).
set -euo pipefail
source "$(dirname "$0")/env.sh"
DIR=${1:?a directory under $IV_DATA/results}
EXCLUDE=(--exclude='*/traces/*')
[ "${2:-}" = --with-traces ] && EXCLUDE=()
TAR=$IV_DATA/$(echo "$DIR" | tr / _)-$(date +%Y%m%d_%H%M%S).tar.gz
tar -C "$IV_DATA/results" "${EXCLUDE[@]}" -czf "$TAR" "$DIR"
ls -lh "$TAR"
echo "copy it back, e.g.: scp <node>:$TAR results/ && tar -C results -xzf results/$(basename "$TAR")"
