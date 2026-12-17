#!/usr/bin/env bash
# The GPU check of sarathi-tcp-slo, the simulator's policy ported to SGLang (native.yaml's build, --tcp-slo-cost-model),
# before E3 runs its tcp_slo arms. p1_check.sh runs it (ATOM_CHECK=tcpslo: its engines, clients, resume and options, P1_*
# included), with these arms on S-D4 under mixed batching, 4096 tokens per replica (E3's), and the ivsg plugins' step log:
#   d4-mixed-none               no delayer: the reference
#   d4-mixed-tcpslo-s5000       the policy, a TTFT objective of 5 s and no TBT cap: E3's arm
#   d4-mixed-tcpslo-s5000-r10   ... with its default TBT cap, 10 decode-only passes
# Any d4-mixed-tcpslo-s<ms>[-r<N>] is an arm. Each engine runs p1_check.sh's clients (c2, abort, c32, c128, gsm8k) and
#   skew   agentic_prefill/p2_skew.py, 90 s: replicas 0-3 each prefill 4K new tokens after 2K, 16K, 32K and 64K cached
#          ones, so that equal chunks cost very different times
# and the summary (agentic_prefill/p1_check.py, agentic_prefill/tcp_slo_log.py) adds to phase 1's checks:
#   - every replica logged the same plan at every pass (the policy itself stops the server if the ranks' plans differ);
#   - the chunks run are the planned ones: never more; less (the KV or the cache changed) in at most 2% of the passes.
# It prints how often each rule let the chunks run, the planning time, how busy the GPUs were, and the cost model's pass
# times over the measured ones, with the factors that would fit it (refit): for information, since gsm8k needs the real
# expert routing and the model describes balanced experts. E3's smoke_tcp_slo, which balances them, checks the times.
# ~50 min for the 3 engines (estimate: p1_check.sh's ~15 min per engine, and ~2 min of skew).
#     bash agentic_prefill/native/tcpslo_check.sh run [--foreground] [<arm>...] | summary | stop | commands [<arm>...]
# Results in $IV_DATA/native/results/tcpslo_check/. Type back summary.txt, from "TCPSLO CHECK" to "VERDICT".
set -euo pipefail
if [ $# -eq 0 ]; then sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 2; fi
export ATOM_CHECK=tcpslo
exec bash "$(dirname "$0")/p1_check.sh" "$@"
