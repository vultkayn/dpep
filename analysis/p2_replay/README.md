# P2 replays against the simulator (C3), 2026-10-22

P2 replayed 300 requests per policy (240 measured) at 0.307 req/s, 85 % of the lowest measured ceiling's lower bound,
with log-t prefixes at a 50K median. Each real replay is set beside the simulator run on the identical request list
(`sglang_total_tokens` balancing), once with the wave-law costs (`../p2_calibration/qwen3_30b_a100_4w.yaml`) and once
with the pod's pairs-law costs (`results/a100/fit/costs.yaml`).

```
PY=<venv with numpy, scipy, matplotlib, pyyaml>; TR=<thunderagent-replay at p2-analysis>; W=<work dir>
PYTHONPATH=. $PY analysis/p2_replay/reduce_windows.py results/a100 $W        # the windows reduced again
PYTHONPATH=$TR:. $PY analysis/p2_replay/twins.py results/a100 $W             # real traces, twins, ceilings
PYTHONPATH=. $PY analysis/p2_replay/plots.py $W                              # the PNGs here
PYTHONPATH=$TR:. $PY analysis/p2_replay/views.py $W                          # visualize.py's views, visualize/
```
`twins.json` holds every metric, the ceilings, the export stalls and the laws on each traced forward.

| Plot | What it shows |
|---|---|
| `latency_distributions.png` | TTFT and TPOT CDFs, TBT gap survival. Baseline and PrefillDelayer: the wave twin is ~14-26 % early on TTFT p50 and 7-8 % low on TPOT p50, the pairs twin close to the real run. Sarathi: the real run is slower than both, more so than the pairs twin. |
| `latency_percentiles.png` | p50 / p90 / p99 of TTFT, TBT, TPOT and E2E. The wave twin ranks the three policies as the real replay on 10 of 12; the pairs twin on 1 (it ranks Sarathi first on TTFT p50). Sarathi's TBT p90 (157 ms real, ~45 simulated) is a cliff edge: ~10 % of its gaps are chunk iterations. |
| `iteration_times.png` | Iteration survival. Means: 41.0 / 40.8 / 55.0 ms real (baseline / PrefillDelayer / Sarathi), 40.3 / 39.7 / 49.6 wave, 44.2 / 45.5 / 43.7 pairs. |
| `ceilings.png` | Measured 0.413 / 0.443 / 0.413 req/s (90 % intervals ±0.04-0.05); wave 0.432 / 0.449 / 0.356, Sarathi's below the measured interval; pairs (the pod's, which set the rates) 0.422 / 0.420 / 0.415. |
| `replay_forwards.png` | The laws on the ~210 traced forwards per replay. Chunk forwards: wave −5 / −2 / −7 % median, pairs +15 / +19 / −20 %. Decode-only forwards within ±1 %, but those with Σ ≤ 8 tokens: the MoE scan law (from Σ = 16) puts +4.6 ms where the engine touches few experts. |
| `visualize/` | visualize.py's twelve views per policy (twins first: wave blue, pairs orange, real aqua), and `timeline_focus` / `attention_slack` `_window` on each policy's most prefill-heavy sampled window, the only stretch with the real replay's measured costs. |

Sarathi is where the simulator falls short: TTFT p50 1,354 ms real against 1,051 (wave) and 827 (pairs), TTFT p99 26.3 s
against 15.1 and 10.9, TPOT p50 61.4 against 53.9 and 47.3. The calibration shows what the wave law still lacks in its
mixed batches: the MAX_LEN padding of the MoE and transfers (+16 ms at a 504-token chunk, `../p2_calibration/coupling.png`),
the concave transfer law (35-55 % low at G ≤ 2048) and the decodes' walks outlasting a short-prefix chunk.

Read with care:
- Each real replay holds 7 trace exports of its sampled windows, 1.7-4.0 s each (14-16 s, ~1.5 % of the run), which
  stall every request in flight (the window's last forward, under the overlap loop). The twins have none. `twins.py`
  marks those forwards untraced, so that their host time stays out of the cost views and shares; the client
  latencies keep them. Before P1 this belongs in `to_sim_trace`.
- Real admission waits never fall below ~60 ms (median 144 ms, 23-27 simulated): the request path and the overlap
  scheduler's lag (PLAN §6.3), part of every real TTFT.
- The real `dp_util` (0.32-0.41) and MoE share (9-12 %) cover the sampled windows only, placed on first chunks; they are
  not comparable with the twins' run-wide values (0.54-0.57, 22-28 %), and neither is the real `worktime`.
- Every figure says which sample its real replay stands on. "Sampled: k of N iterations, w windows" marks the real
  replay's measured costs (attention, MoE, transfers): 174 of 14-19k measured iterations in 6 windows, 0.9-1.2 %
  (`worktime`, `load`, `waste_by_iteration`, `unserved_tokens`, `attention_slack`, `timeline_focus`,
  `replay_forwards.png`). "Whole run" marks every request, gap or step (the latency plots, `iteration_times.png`,
  `stalls`, `memory`, `requests_in_system`, `load_balance`). The windows over-represent prefill iterations
  (baseline 16 % of the sampled iterations against 2 % of all; Sarathi 39 % against 10 %), so a sampled share is not a
  run-wide one: reweighted to the run's mix, the real "waiting, iterations with prefill" is 23-24 % (53-55 % as drawn,
  45 % for Sarathi) and the unserved decode tokens 12-17 % (19-44 %).
- No retraction or preemption in any run. The simulator's own `total_tokens` balancing changes little (PrefillDelayer's
  TTFT p99: 10.3 s against 13.1 s with SGLang's rule).
