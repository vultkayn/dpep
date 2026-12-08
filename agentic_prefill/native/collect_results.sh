#!/usr/bin/env bash
# A results directory of the native layout as one tar to send back (to the dev box's ignored results/), traces left
# out unless asked.
#     bash agentic_prefill/native/collect_results.sh <dir under $IV_DATA/native/results, e.g. e2/smoke or node> [--with-traces]
# Writes $IV_DATA/native/<dir with / as _>-<time>.tar.gz and prints its size.
set -euo pipefail
source "$(dirname "$0")/env.sh"
DIR=${1:?a directory under $IV_DATA/native/results}
EXCLUDE=(--exclude='*/traces/*')
[ "${2:-}" = --with-traces ] && EXCLUDE=()
TAR=$IV_NATIVE/$(echo "$DIR" | tr / _)-$(date +%Y%m%d_%H%M%S).tar.gz
tar -C "$IV_RESULTS" "${EXCLUDE[@]}" -czf "$TAR" "$DIR"
ls -lh "$TAR"
echo "copy it back, e.g.: scp <node>:$TAR results/ && tar -C results -xzf results/$(basename "$TAR")"
