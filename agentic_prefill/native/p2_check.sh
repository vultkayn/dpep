#!/usr/bin/env bash
# The GPU check of phase 2 of the ATOM PrefillDelayer port (native.yaml's SGLang: DP prefill cost balancing, and the cost
# gate) before E3 runs its ATOM arms. p1_check.sh runs it (ATOM_CHECK=p2: its engines, clients, resume and options, P1_* included),
# with these arms on S-D4, SGLang alone (no ivsg plugin), chunks of 512 tokens per replica:
#   d4-sep-atom            ATOM's delayer, separate batching, balancing off: phase 1's behavior, the reference
#   d4-sep-atom-w5235      ... balancing on, token weight w = 5235 (e3.yaml's work_aware: the z-grid's fit)
#                          and with it the cost gate, as in ATOM
#   d4-mixed-atom          the same two under mixed batching
#   d4-mixed-atom-w5235
#   d4-sep-atom-i4-q5000-g5235   balancing off, a decode interval of 4, a 5 s limit on the oldest waiting request's age
#                          and the cost gate alone: E3's atom arm
# Any of p1_check.sh's arms is one, and any d4-<mixed|sep>-atom[-i<N>][-q<ms>]-<w|g><N>. Beside p1_check.sh's clients (c2, abort, c32, c128, gsm8k), each engine runs
#   skew   agentic_prefill/p2_skew.py, 90 s (P2_SKEW_S): replicas 0-3 each prefill 4K new tokens after 2K, 16K, 32K and
#          64K cached ones, so that their chunks hold the same tokens at very different costs
# and the summary (agentic_prefill/p1_check.py) adds to phase 1's checks:
#   - balancing off: no "[ATOMPrefillDelayer balance]" line; on: every TP rank logs them;
#   - lockstep: the same cost target on every rank at the same step, the same line on a replica's TP ranks;
#   - balancing cuts: under the skewed client, the 64K replica is above the target, so its chunks are cut;
#   - the skewed client's contexts were found cached (else there was no skew to balance);
#   - the gate: cost_gate in every rank's "initialized" line as the arm asks; a warning if it never released a prefill.
# It prints the skewed client's TTFT and ITL per replica, balancing off against on: the expected gain, not a check.
# ~90 min for the 5 engines (estimate: p1_check.sh's ~15 min per engine, and ~2 min of skew).
#     bash agentic_prefill/native/p2_check.sh run [--foreground] [<arm>...] | summary | stop | commands [<arm>...]
# Results in $IV_DATA/native/results/p2_check/. Type back summary.txt, from "P2 CHECK" to "VERDICT".
set -euo pipefail
if [ $# -eq 0 ]; then sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 2; fi
export ATOM_CHECK=p2
exec bash "$(dirname "$0")/p1_check.sh" "$@"
