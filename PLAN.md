# Interference validation: chunked prefill across DP-attention ranks under EP

**Status: PLAN, 2026-10-19; B1-B6 implemented 2026-10-20 (§10.3).** Nothing
has run on a GPU yet. Decided with the user on 2026-10-19 (§11):
- D1-D14: every decision of §11, including the controlled cells of
  §6.2, the mandatory cell L, the replay grid and the KV pools.
- D15 (the simulator's decode reservation, found in B1): decided on
  2026-10-20.
- D17 (sampled replay traces, found in B6) and the revised D8 (a 2-GPU
  bring-up): decided on 2026-10-20.

The replay rates are set on the pod: they start from the simulator and
are revised from each policy's measured ceiling before the long runs
(D5, §6.3).

**Fixed by the user (2026-10-19):**

- Model **Qwen/Qwen3-30B-A3B-Instruct-2507** (regular attention + MoE);
  Qwen3.5-35B-A3B (hybrid) comes later and is out of scope here.
- **SGLang only** (vLLM dropped for now), at a recent release.
- Platforms, in order: **(P1) 4× RTX PRO 6000 Blackwell, PCIe**, then
  **(P2) 4× A100-SXM4 80GB, NVLink**. Both at DP attention 4, EP 4.
- A **Sarathi-like deployment** for the controlled cells.
- Cell **L** (large chunks, on its own engine load) is **mandatory**, to
  derive alpha.
- **The replay compares three scheduling policies**, with SGLang's own
  default scheduling as the **baseline**, and **PrefillDelayer** and
  **Sarathi** as the policies under test.
- Two workloads: **controlled injections**, cut down to the core cells,
  and a **replay of agent_70k**. The replay must measure only the intended
  load, never a preprocessing effect such as instantiating the mock KV
  prefixes.
- Objective: the fewest GPU hours that still reach the conclusions of §2.
- **Implementation guidelines** (§10.1): explicit names, documented
  signatures, concise human-readable code, no hardcoded parameters,
  and an outline of modest size confirmed before implementation.

Markers: *(source)* = read in SGLang v0.5.22 (`~/sglang-v0.5.22`, tag
v0.5.22, baa9befa38, 2026-10-13; paths below are under
`python/sglang/srt/`) on 2026-10-19; *(estimate)* = arithmetic, to be
replaced by a measurement; *(assumed)* = not checked yet.

**Pinned versions** (D11, user 2026-10-19):

| | |
|---|---|
| SGLang | tag **`v0.5.22`**, commit **`baa9befa381511cd4d56f83980951e5a45fffc6d`** (2026-10-13, cut on the `release/v0.5.22` branch, so not in `~/sglang` main's history). Source tree read for this plan: `~/sglang-v0.5.22`, a git worktree of `~/sglang` detached at the tag |
| Image | the study's own, built on `lmsysorg/sglang:v0.5.22` (`pod/Dockerfile`, D11 revised 2026-10-21). The base, `v0.5.22-cu130` (CUDA 13.0, needs driver ≥ 580), pulled by digest: index `sha256:e3a4f06001a29542fc4a8638536d9ffc5eb9c9942b08603c09b19a56eae4a1ae`, amd64 `sha256:5fc09edb6a0bb1d5b6992b543723c66d08f86d7a507e951e87e0d05db4ac766e` |
| Model | `Qwen/Qwen3-30B-A3B-Instruct-2507`; the HF revision is recorded at fetch |
| Simulator | thunderagent-replay commit, recorded per run (`34c1868` when this plan was written, before the `sglang_total_tokens` change) |

Every run's provenance records what the pod actually ran:
`sglang.__version__`, `pip show` of sglang, sgl-kernel, flashinfer,
torch, triton and NCCL, the image digest and the driver. PF4 refuses to
continue unless `sglang.__version__` is 0.5.22, because the plugins use
internal APIs of this exact version.

---

## 1. What this validates

`~/thunderagent-replay/simulator.py` models a DP-attention + EP-MoE
cluster with one barrier per iteration:
`step = max_w attention_w + max(moe_floor, moe_per_token · Σ_w tokens_w) / W`,
per-worker `gamma · tokens_w`, a per-worker floor that is
`floor_prefill` only on workers whose batch holds a prefill chunk, and
zero cost for an empty worker (`simulator.py:101-156, 562-569`; line
numbers in this plan are at thunderagent-replay `34c1868`). Three
changes of 2026-10-20 (user; thunderagent-replay main `8152ccd`,
`bf39439`, `e146515`) replace the per-worker floors with one cost per
iteration, replace the MoE roofline with an intercept plus a per-token
staircase, and add gathered EP's transfers as a per-iteration term:
`step = latency (+ latency_prefill if any worker prefills) + max_w
attention_w + ep_transfer(Σ) + (moe_intercept + moe_per_token ·
⌈Σ / w⌉ · w + moe_per_unpadded_token · Σ) / W`, where `ep_transfer(Σ) =
ep_transfer_intercept + ep_transfer_per_token · Σ` and w is
`moe_staircase_width` (1: no steps). The unpadded term, the slope
within a step, is a fourth change (user, 2026-10-21, after the A100
bring-up; thunderagent-replay `9e566fc`, default 0). Its
attention constants come from Qwen3.5-9B on one GPU; its MoE and
communication constants are guesses; its replayed workload is agent_70k
(Poisson arrivals; i.i.d. cached `prefix`, uncached `n_prefill`,
`n_decode`; metrics skip the first and last 10 % of arrivals,
`simulator.py:247-265, 574-612`).

This study measures the same cluster for real, on two interconnects, and
checks the simulator at two levels: the per-iteration cost law
(controlled injections), and request-level latencies under the replayed
workload (agent_70k).

## 2. Conclusions the runs must support

Every cell in §6 exists to support one of these; a cell that supports
none is cut.

- **C1 mechanism.** The per-iteration cost of a DPA4/EP4 group as a
  function of each rank's batch (its decodes' KV, a chunk of C tokens over
  H history), and which terms exist beyond the simulator's law (§4).
- **C2 calibration.** A cost file for the simulator per platform:
  `qwen3_30b_rtx6000_4w.yaml`, `qwen3_30b_a100_4w.yaml`. Every constant
  is fitted from named cells (§6.5).
- **C3 validation.** The agent_70k replay under three scheduling
  policies (SGLang's default as the baseline, PrefillDelayer, Sarathi)
  against the simulator, fed the identical request list with the C2
  costs and each policy's simulator counterpart (§6.3). It checks two
  things:
  - per policy: TTFT, TBT, TPOT percentiles, throughput, per-iteration
    step distribution, DP utilisation, and the ceiling (the highest
    sustainable rate), measured against simulated;
  - across policies: whether the simulator ranks them as the real system
    does.
- **C4 interconnect.** How much of the interference is communication:
  PCIe (P1) vs NVLink (P2), same software, same model, same workload.

## 3. Model, platforms, memory

`Qwen3MoeForCausalLM` *(source: HF config.json)*: 48 layers, all full
attention (32 q heads, 4 KV heads, head dim 128, QK-norm), 128 experts,
top-8, expert intermediate 768, **no shared expert**, hidden 2048, vocab
151936, native context 262,144, BF16.

Per GPU at EP4 *(estimate)*: 32 local experts = 14.5 GB; replicated
attention, router, embed and lm_head = 3.1 GB; **~17.6 GB of weights**.
KV is 48 × 2 × 4 × 128 × 2 B = **96 KiB per token**.

| | P1 RTX PRO 6000 | P2 A100-SXM4 80GB |
|---|---|---|
| arch | sm_120 | sm_80 |
| HBM, bandwidth | 96 GB, ~1.79 TB/s | 80 GB, ~2.0 TB/s |
| link | PCIe 5, no NVLink, P2P unknown | NVLink / NVSwitch |
| attention backend | flashinfer (fa3 refused, `layers/attention/attention_registry.py:243-251`) | flashinfer (default; fa3 would be allowed) |
| custom all-reduce | off: > 2 GPUs without NVLink → NCCL (`distributed/device_communicators/custom_all_reduce_utils.py:489-510`) | CustomAllReduceV2 (`custom_all_reduce.py:358-366`) |
| MoE Triton config `E=32,N=768` | **missing** → default config | **missing** → default config |

**KV pool per worker (D6).** `--max-total-tokens` caps each rank's own
pool (`mem_cache/kv_cache_configurator.py:2770-2786`). SGLang's own
reserve for activations, CUDA graphs and workspaces grows with the
chunk size (`arg_groups/memory_hook.py:300-400`). For the Sarathi load
(512 per rank) it is ~6 GB, floored at 10 GiB on GPUs above 60 GB. For
the baseline and PrefillDelayer loads (SGLang's default 8192 → 2048 per
rank) it is ~15 GB. **The three replay loads must share one pool per
platform**, or the policies would differ in memory as well as in
scheduling, so the pool must fit the baseline's margin. Weights take
~16.4 GiB per GPU. *(estimate)*:

| | P1 RTX PRO 6000 (97,887 MiB) | P2 A100 (81,920 MiB) |
|---|---|---|
| KV pool at SGLang's margin, Sarathi load | ~755K tokens | ~585K tokens |
| KV pool at SGLang's margin, baseline / delayer loads | ~701K tokens | ~531K tokens |
| **pinned pool, rounded down, same on all 3 replay loads** | **672K = 688,128** | **512K = 524,288** |
| resident agent_70k requests per rank (mean context ~83K) | ~8 | ~6 |

- **Decided (D6, user 2026-10-19): each platform at its own pinned
  pool,** inside the margin SGLang ships for its most demanding replay
  configuration.
- **C4 does not need equal pools across platforms.** It rests on the
  controlled cells, which use at most 384K per rank, and the replays run
  at rates normalised to each platform's capacity. The simulator gets
  each platform's pool as `memory_capacity`.
- **Higher pools (720K / 560K)** are possible only if PF4 measures the
  baseline load's worst iterations and finds ≥ 2 GiB free. SGLang's
  reserve of 1.5 MB per chunk token is generous for a 2048-hidden model.
- **Safety check.** PF4 measures the peak memory of the worst
  iterations of the replay loads and steps the pool down by 32K if less
  than 2 GiB stays free.
- **Load 2 (cell L) does not pin the pool.** Its 4096-token chunk raises
  SGLang's reserve to ~27 GB, which leaves a default pool of ~400K (A100)
  to ~570K (RTX) tokens per GPU, above the ~260K that L needs.
- *Revised 2026-10-22, before P2: SGLang's own resolution of P2's launch
  commands (in the image, the GPU's 81,920 MiB faked) gives default
  fractions of 0.825 on Sarathi, 0.713 on the baseline and PrefillDelayer,
  0.562 on load 2. Its reserve also counts the decode CUDA graphs of 512
  running requests over 4 DP ranks, ~10 GiB
  (`arg_groups/memory_hook.py:359-401`), which the margins above leave
  out. At the bring-up's measured memory (78.06 GiB free before the
  weights) the default caps P2's pool at ~522K and ~427K tokens, below
  512K, so `platform_a100.yaml` sets 0.90, which only lifts the cap. Load
  2's default pool is ~298K, not ~400K: above L's ~275K at its largest
  configuration. The same check predicts the bring-up's load-2 pool within
  2.4 % (238,583 vs 233,038 measured).*
- **FP8 KV is not proposed.** It would double every figure, but it
  changes the attention cost being measured, and the A100 has no FP8
  tensor cores.

What agent_70k looks like on this model *(estimate)*: a mean context of
~83K tokens per request at completion is ~7.6 GiB of KV, so **~8
resident requests per rank on P1 and ~6 on P2**. A decode-only step then
reads ~61 GiB (P1) or ~46 GiB (P2) of KV plus 14.5 GB of experts per
rank, **~46 ms and ~33 ms**. A 504-token chunk over a
70K prefix is 4 · 504 · 70K · 4096 · 48 ≈ 2.8e13 attention FLOPs, **~110-140
ms** at 200-250 TFLOP/s achieved. So with a regular-attention model,
attention imbalance across ranks should dominate. That is why this model
comes first.

## 4. What SGLang does (source reading, v0.5.22)

**Launch.** `--tp-size 4 --attn-dp-size 4 --ep-size 4` (B6: `--tp` is only
an argparse abbreviation of `--tp-size`, so the configs spell the options out
for PF4's readback); the older
`--dp-size 4 --enable-dp-attention` is deprecated and resolves to it
(`server_args.py:415-423`, `arg_groups/parallel_hook.py:39-61`). attn_tp
= moe_tp = 1.

**EP data path, `--moe-a2a-backend none`** (the only practical backend on
P1; also used on P2: no DeepEP, D9). Each rank gathers every rank's
tokens, runs gate and top-k on all of them, maps non-local experts to -1
and runs its **32 local experts over all gathered tokens**
(`models/qwen3_moe.py:316-348`, `layers/moe/token_dispatcher/standard.py:183-238`).

- Gather: **SUM_LEN** (zero-filled buffer + all-reduce) when any rank
  extends; **MAX_LEN** (`all_gather_into_tensor`, every rank padded to
  the max) for decode-only steps when `2·sum ≥ max·width`, and for every
  step that replays the prefill graph (`layers/dp_attention.py:135-184,
  614-694`; `model_executor/forward_batch_info.py:1695-1731`).
  `SGLANG_DP_USE_GATHERV=1` turns SUM_LEN into `all_gatherv` (off by
  default).
- Combine: `reduce_scatterv` with per-rank sizes (Qwen3-MoE's boundary
  default `rs+rsv`, `arg_groups/boundary_reduction.py:28-54`,
  `layers/moe/utils.py:754-772`).
- MAX_LEN pad rows run through the MoE unless
  `SGLANG_OPT_MASK_DP_PAD_MOE` (`standard.py:43, 232-233`).
- **What scales with what** (checked 2026-10-20). Every rank's gather
  buffer holds all ranks' rows: Σ under SUM_LEN, W · max under MAX_LEN
  (`model_executor/forward_batch_info.py:1724-1733`; the all-reduce
  `layers/dp_attention.py:616-665`, the all-gather `:668-686`). The
  combine is one `ncclReduce` per rank's slice, grouped, and every rank
  takes part in all of them (`distributed/parallel_state.py:1261-1295`,
  `distributed/device_communicators/pynccl.py:254-273`). The router
  (gate and top-k) runs on the gathered rows: with `a2a none` the MoE
  input is not scattered across DP ranks (`models/qwen3_moe.py:335-347`,
  `layers/moe/utils.py:745-751`). The transfers and the router therefore
  cost the same on every rank and scale with the system's tokens, not
  with the rank's own. The simulator charges the transfers as
  `ep_transfer`, once per iteration outside the max over ranks, and
  counts the router in `moe` (user, 2026-10-20).

**Balanced routing (user, 2026-10-19): `SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS=1`.**
After the router and top-k, one fused Triton kernel overwrites every
token's top-8 with a round-robin assignment and weights 1/8. The slots
`t·k + j` are dealt over the 4 EP ranks in turn and over the 32 experts
within a rank, so each rank's load is exact or off by one slot. Under
gathered MoE every rank computes the same assignment. It is graph-safe
(`layers/moe/topk.py:425-560, 2829-2870`).
- `SGLANG_SIMULATE_UNIFORM_EXPERTS=1` is the random variant, balanced
  only in expectation (D12). The two are mutually exclusive.
- What it buys: the simulator assumes balanced routing
  (`simulator.py:117-121`), so every measurement now meets that
  assumption; no rank is an MoE straggler; and token ids and mock-KV
  contents can no longer change the MoE load.
- What it costs: the extra kernel, classed as MoE router.
- What it changes: every rank touches all 32 of its experts as soon as
  Σ tokens ≥ 16, so the MoE weight-read floor is flat from there. Real
  routing would reach that only later.

**CUDA graphs are coupled across ranks.** The decode-graph vote is a min
over ranks, so one extending rank turns decode graphs off everywhere
(`managers/scheduler_components/dp_attn.py:260, 339-352`). The breakable
prefill graph (default on CUDA, Qwen3-MoE not excluded) is also voted by
min; decode ranks vote as 1-token extends and are converted to extends.
A rank with 0 tokens rejects replay for all (`dp_attn.py:354-440,
729-760`; `model_executor/runner/prefill_cuda_graph_runner.py:943-956`).
Net: **in an iteration where any rank holds a chunk, either every rank
replays the prefill graph padded to the max token count (MAX_LEN), or
every rank runs eager (SUM_LEN)**. Prefill-graph replay is skipped when
padding would more than double the tokens (`:160`); the prefill graph's
max size is the per-rank chunk, clamped to 2048 (`parallel_hook.py:326-352`).
Decode-graph batch sizes are padded to the max over ranks
(`decode_cuda_graph_runner.py:707-741`).

**Sarathi-like batching.** `--enable-mixed-chunk` gives the PrefillAdder
`num_mixed_decode_tokens = running_bs`: the chunk budget and the memory
budget lose one token per running decode and the prefill gets the rest
(`managers/scheduler.py:4042`, `managers/schedule_policy.py:607-626`).
That is the simulator's Sarathi rule (budget includes decodes,
`policies/sarathi_greedy_policy.py`). Decodes join only if a prefill
batch formed and `check_decode_mem()` passes; otherwise they sit out the
step (`scheduler.py:4252-4285`). Differences from the simulator's
SarathiServe that the comparison must carry (checked in B2): SGLang
holds one partially prefilled request per rank at a time; the simulator
gives a chunk to every ongoing prefill. Each pass continues the rank's
single `chunked_req` first (`scheduler.py:4053-4061`); a new request is
cut into a chunk only from the pass's remaining budget, and adopting it
asserts that no other is pending (`:4200-4203`).

- `--chunked-prefill-size` is divided by the attention-DP size: **2048 →
  512 per rank** (`parallel_hook.py:315-324`).
- `--max-running-requests` is global and divided per rank: **512 → 128
  per rank**, the simulator's `max_batch_size` (`kv_cache_configurator.py:2799-2813`).
- `--schedule-conservativeness` is multiplied by 0.3 under DPA
  (`parallel_hook.py:309-313`).

**Overlap scheduler** is on by default; the prefill delayer asserts it
(`managers/prefill_delayer.py:140-141`). The DPA metadata sync is Gloo
under overlap, NCCL without (`dp_attn.py:556-568`).

**Routing.** `routed_dp_rank` in the `/generate` body pins a request
(`managers/io_struct.py:298-303`). Pinned requests bypass load
balancing, and every controlled cell pins. Unpinned requests are routed
by `--load-balance-method`: the default is round_robin, and this study
uses **`total_tokens`** (user, 2026-10-19).
- **The rule.** SGLang's `total_tokens` picks the rank with the fewest
  tokens, ties going to fewer requests
  (`managers/data_parallel_controller.py:114-138`). A rank's tokens are
  its KV tokens in use plus the current lengths of its waiting requests
  (`managers/scheduler_components/load_inquirer.py:128-133`).
- **When it is read.** From a shared-memory snapshot each scheduler
  publishes every 15 decode iterations, and immediately after prefill or
  idle iterations (`--load-snapshot-publish-interval`,
  `arg_groups/fields/observability.py:86-89`). Between snapshots the
  controller adds each dispatched request's `len(input_ids)`.
- **Mock prefixes in admission mode** do not distort it: a waiting
  request already counts at its full length through its sequence length.
- **Logging.** Plugins load in the DP controller too
  (`data_parallel_controller.py:882`), so every pick can be logged
  exactly.

**This is not the simulator's `total_tokens`.** The simulator ranks
workers by the expected *final* context of all their requests, read live
(`simulator.py:169-172`): it counts decode tokens not produced yet, and
its loads are never stale. C3 therefore needs a simulator method that
reproduces SGLang's rule (§6.3). The difference is documented, with
both versions' line numbers and its size on the existing
`agent_70k_least_loaded` runs, in thunderagent-replay's
`LB_TOTAL_TOKENS_VS_SGLANG.md` (branch `worktree-lb-total-tokens-doc`,
`6799f77`): re-scoring those runs' picks, SGLang's rule changes 6, 15
and 27 % of them at light, nominal and high load, mostly through
staleness rather than the definition (2, 4, 9 %).

**Observability.**
- `--enable-metrics` adds queue_time, forward_entry_time,
  prefill_finished_time and first_token_latency to each response's
  meta_info (`observability/req_time_stats.py:506-532, 1222-1247`).
  `--export-metrics-to-file` is not used *(dropped 2026-10-21)*: its line
  per request is lost for every request with kv_hints, which plain json
  cannot encode (`observability/request_metrics_exporter.py:59`), and the
  attempt costs milliseconds per request on the tokenizer manager's loop;
  meta_info carries the same timings.
- `--stream-interval` defaults to 1: every token is streamed.
- `--enable-forward-pass-metrics` publishes per iteration and rank the
  GPU forward time and batch counts, but no timestamp, forward mode or
  graph flag (`observability/forward_pass_metrics.py:65-117`), so a
  plugin logger is still needed (§7).
- `SGLANG_ENABLE_METRICS_DEVICE_TIMER=1` (GPU time per batch) and
  `SGLANG_ENABLE_METRICS_DP_ATTENTION=1` (global_num_tokens, sync wait).
- Torch profiler over `/start_profile` (start_step, an absolute
  `forward_ct`; num_steps; with_stack; record_shapes). GPU kernels only
  with `activities: ["GPU"]`; `"CUDA"` is silently ignored and no trace
  starts (`profiler_manager.py:186-203`). One trace per rank,
  `{id}-TP-{t}-DP-{d}-EP-{e}.trace.json.gz`;
  `forward_ct` counts IDLE batches too, so it aligns across ranks
  (`managers/scheduler_components/profiler_manager.py:343-363`;
  `scheduler.py:4497`).

**Plugins.** A pip package registered under the `sglang.srt.plugins`
entry-point group can hook (BEFORE / AFTER / AROUND / REPLACE) any method
in every scheduler process (`plugins/__init__.py:1-140`,
`plugins/hook_registry.py:350-391`, loaded at `scheduler.py:6089`). **No
SGLang fork or patch is needed** for anything in this plan.

## 5. Mock KV prefixes: measuring only the intended load

A replayed request carries `prefix` tokens that the workload says are
already cached (median 70K, p90 130K). Computing them would put a full
prefill of H tokens on that rank, and the per-iteration sync would make
every rank pay for it. That is exactly the contamination to avoid. A
warm-up request (`max_new_tokens=0`) is still a full extend: it takes
seconds of GPU per request, and its entry can be evicted before the
measured request arrives *(source: `schedule_batch.py:1448-1453`)*. The
existing no-compute paths do not fit either *(source)*:
- the fake disaggregation backend skips the `n_prefill` compute too;
- HiCache pays a host→device load of 6-12 GB per request inside the
  measured window.

**Design: a plugin, `ivsg.mock_prefix`.**

- **Request side.** `input_ids` = H random token ids, distinct per request
  and never shared, + the `n_prefill` new tokens. H travels in the
  existing `kv_hints` field as an action `mock_prefix` with
  `payload.tokens = H`. `kv_hints` reaches `Req.kv_hints` untouched; only
  HiCache storage backends read it (`managers/io_struct.py:371-379`,
  `schedule_batch.py:1383`).
- **Just-in-time instantiation, at admission** (D3, decided; the
  current mode). An AROUND hook on `PrefillAdder.add_one_req`
  (`schedule_policy.py:1336`), which the waiting-queue walk calls for
  each request (`scheduler.py:4146-4150`). It allocates H KV slots
  (`alloc` is a free-list slice, no kernel), inserts `ids[:H] → slots`
  into the radix tree (`UnifiedRadixCache.insert`,
  `mem_cache/unified_radix_cache.py:614-640`), unlocked. The walk
  matched the request against the tree just before this call
  (`Req.init_next_round_input`, `scheduler.py:4136`), so the hook
  re-matches it; admission then sees an H-token hit and charges only
  `n_prefill + max_new` (`schedule_policy.py:1346-1372`). H is rounded
  down to the page size (1 here).
- **No lock of its own** (B2, simpler than the B0 outline's lock
  bookkeeping). `add_one_req` pins `req.last_node` while it selects the
  admission (`schedule_policy.py:1372`) and, on admission, locks it for
  the request (`:1591`), so the inserted prefix is protected from the
  insert to the request's end, and no abort path needs a hook. A
  request that admission turns away leaves its prefix in the tree as an
  ordinary evictable entry, which the budget counts as free, as the
  simulator charges no memory before admission. The next pass matches
  it again, or instantiates it again if it was evicted meanwhile (one
  more log record). The insert frees the slots of any part the tree
  still holds (`unified_tree_core.py:1333-1350`).
- **Gate.** Instantiate only if `adder.rem_total_tokens ≥ H`: available
  + evictable − the adder's reserve for running and already admitted
  requests (`memory_budget.total_offset`, `prefill_budget.py:62-102`,
  computed live, so admission sees the new slots). Otherwise the hook
  returns `NO_TOKEN` without calling admission: the walk stops as on any
  memory shortage (`scheduler.py:4155-4176`), and the request waits and
  never falls back to computing the prefix.
- **Mode switch, for the later policy.** Admission, just in time, is the
  mode for now (D3, decided). A later version will make prefixes
  evictable cache entries: inserted unlocked at arrival (hook on
  `Scheduler._add_request_to_queue`, `scheduler.py:3353-3366`), competing
  for KV with everything else. A prefix evicted before its request is
  admitted is then a real cache miss and gets recomputed, and that
  recompute is part of the load being measured. The plugin keeps the
  instantiation in one function, so that mode adds one hook (no setting
  exists before it is used, §10.1); it will then log per request
  whether its prefix was hit, partly hit or recomputed. The simulator
  needs the matching change: today a prefix costs no memory before
  admission and is never evicted.
- **What stays in the measurement.** The prefix occupies KV from
  admission, as in the simulator's memory accounting. It is attended over
  by every chunk and decode. After the request finishes it becomes
  evictable. The request-to-token row is written at schedule time by the
  same Triton kernel as for any real cache hit.
- **What is excluded.** The hook's CPU time: alloc + insert + re-match, one
  ~1 MB device-to-device clone of the indices, under 1 ms *(estimate)*.
  It is timed with the host monotonic clock and logged with that time,
  which places it before the rank's next launch, so any iteration it
  touched can be flagged. Under the overlap scheduler
  this CPU work runs while the previous batch is on the GPU.
- **KV contents.** The pool is `torch.zeros` at start and reused slots
  hold stale finite values (`mem_cache/memory_pool.py:2544-2581`), so no
  NaN. Latency does not depend on KV values, and routing is overridden
  to an exact balance (§4), so neither KV contents nor token ids change
  the MoE load.
- **Risks:**
  - a reserve that is too small causing retraction;
  - internal API drift (UnifiedRadixCache and TreeCore). The plugin pins
    v0.5.22.

The same plugin builds decode populations for the controlled cells (§6.2):
a request with a mock prefix of K − 1 tokens and 1 new token goes straight
to decode. **Populations therefore cost no prefill at all**, which is what
makes the controlled stage cheap.

For hybrid models (Qwen3.5), the tree gains a Mamba component: the insert
also takes one state slot (`mamba_value`), without compute. Done for
agentic_prefill's E1 and E2 on its SGLang (agentic_prefill/README.md,
"E1 and E2 on a hybrid model"), not for v0.5.22.

## 6. Experiments

### 6.1 Deployment (identical on P1 and P2)

```
python -m sglang.launch_server --model-path Qwen/Qwen3-30B-A3B-Instruct-2507 \
  --tp-size 4 --attn-dp-size 4 --ep-size 4 --moe-a2a-backend none \
  --attention-backend flashinfer \
  --chunked-prefill-size 2048 --enable-mixed-chunk \
  --max-running-requests 512 --max-total-tokens <D6: 688128 P1, 524288 P2> \
  --mem-fraction-static <PF4: the fraction that holds that pool> --context-length 262144 \
  --enable-dp-lm-head --load-balance-method total_tokens \
  --incremental-streaming-output \
  --enable-metrics \
  --skip-tokenizer-init
# env: SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS=1
#      SGLANG_ENABLE_METRICS_DEVICE_TIMER=1 SGLANG_ENABLE_METRICS_DP_ATTENTION=1
#      SGLANG_EXPOSE_OWN_ENV_VARS=1 (B6: each rank reports its SGLANG_* variables to PF4)
#      SGLANG_TORCH_PROFILER_DIR=<run>/traces  SGLANG_MOE_CONFIG_DIR=<volume, D7>
#      + the cache directories below
```

The overlap scheduler and the radix cache stay on, as in production. The
departures from SGLang's defaults are the Sarathi budget, the balanced
routing and `total_tokens` load balancing (D2, D5, D12). `--enable-dp-lm-head` keeps the LM head on
each rank's own tokens (no extra end-of-step gather), so it is worker
work, as in the simulator (D13). **Four engine configurations per
platform, started six times:**

| Load | Change from the command above | Runs |
|---|---|---|
| **2** | `--chunked-prefill-size 16384` (4096 per rank); SGLang's default pool | cells L and I-split's C = 2040 points |
| **1** | none (Sarathi: 512 per rank, mixed chunk) | every other cell of §6.2 and the Sarathi ceiling probe; later, the Sarathi replays |
| **3** | drop `--chunked-prefill-size` and `--enable-mixed-chunk`: SGLang's default scheduling (8192 → 2048 per rank, prefill-only batches) | the baseline ceiling probe; later, the **baseline** replays |
| **4** | load 3 + `--enable-prefill-delayer` (defaults: 30 delay passes, watermark and queue trigger off) | the PrefillDelayer ceiling probe, then the **PrefillDelayer** replays |

- **Order: 2 → 1 → 3 → 4 → 3 → 1.** Load 2 goes first, so the fit of
  §6.5 has alpha. The three ceiling probes run before any replay,
  because the replay rates depend on the lowest ceiling (§6.3). Load 4
  goes straight from its probe to its replays; loads 3 and 1 are started
  again for theirs. The two extra starts cost ~10 min. Before load 2,
  loads 3 and 4 are started once for their readback only (user,
  2026-10-21): the A100 bring-up ran loads 2 and 1 alone, so a launch
  problem of the other two would otherwise show only after the
  controlled stages. ~8 min.
- **Loads 1, 3 and 4 share the platform's pinned KV pool (D6)** and
  every other flag, so the replays differ only in scheduling.
- Flag spellings are from the source reading and are read back by PF4.

**First-run artefacts: the JIT caches on container disk, the costlier ones on the network volume.**
`pod/bootstrap.sh` points every JIT cache at the platform's `cache_dir`, `/opt/cache/<arch>/`
(sm_120 for P1, sm_80 for P2), and links the default home paths there, so
a second engine start skips the compile work; a new pod compiles once.
*Revised 2026-10-21 (A100 bring-up): the JIT caches were on the volume, `/workspace/cache/<arch>/`, as
`benchmarks/docker/workspace_env.sh` did for scheduling-hybrid-models. RunPod's volume is a geesefs FUSE
mount over object storage: PF3's tuning died on `OSError: [Errno 5]` when Triton read back the kernel
metadata it had just renamed into its cache, two workers compiling into a cold cache. The engine's ranks
compile the same way, so no JIT cache stays there.* The caches:
- `TRITON_CACHE_DIR`: fused MoE, the routing override, other Triton ops.
- `FLASHINFER_WORKSPACE_BASE`: the JIT cache lands at
  `<base>/.cache/flashinfer`, a module constant, not a variable.
- `SGLANG_CACHE_DIR`: SGLang's own JIT and autotune caches; the default
  is `~/.cache/sglang`, `environ.py:1247`.
- `TORCHINDUCTOR_CACHE_DIR`, `CUDA_CACHE_PATH` (PTX → SASS).
- `SGLANG_MOE_CONFIG_DIR`: the tuned `E=32,N=768` JSON, the costliest
  artefact (D7), on the volume (`moe_config_dir`): written once, by a move at the end of the tuning.
- `HF_HOME`: the weights, on the volume unless the pod's template sets `HF_HOME` (`pod/config.sh`).
- sshd's host keys, so that every pod on the volume has one fingerprint.

nccl-tests is built into the image (`/opt/nccl-tests`, for sm_80 and sm_120), with ray and the two checkouts
(D11 revised).

After the first boot the bootstrap logs `du` of each directory, and of
anything new under `~/.cache`, so an unlinked cache shows up instead of
being silently recompiled. CUDA graphs themselves cannot be saved: they
are captured in process memory at every engine start (seconds to a
minute *(estimate)*). The JIT compiles and the MoE tuning they rely on
are what the volume keeps.

### 6.2 Controlled injections: the core cells (D1, decided)

Notation: a population (N, K) = N decodes per rank, each with K tokens
of context, all built with mock prefixes. An injection (r, H, C) = one
request pinned to rank r with a mock prefix of H tokens and C new tokens,
with C ≤ budget − N (budget 512 on load 1, 4096 on load 2) so that it
runs as exactly one chunk. Each
configuration runs **plain repeats** (latencies, from the step log) and
**profiled repeats** (the decomposition of §6.5). Injections are
separated by 10 pure decode steps, which double as baselines. The whole
stage is **measured in minutes**: populations cost no prefill, and a
repeat is a few iterations.

Counts are **group iterations**: one forward on each of the 4 ranks in
lockstep, so 4 model executions each. A population costs one admission
iteration (1-token extends) plus 10 settle steps, which are discarded.

| Cell | Setup | Configs | Repeats, plain + profiled | Iterations (traced) | Feeds |
|---|---|---|---|---|---|
| **D** decode law | populations (N, K) ∈ {(2, 64K), (8, 16K), (8, 48K), (32, 8K)} on all ranks | 4 | 50 + 20 steps each | 324 (80) | latency, beta_decode, per-decode term, moe_intercept at Σ = 8 … 128 |
| **D-skew** | rank 0 at (8, 48K), ranks 1-3 at (8, 16K) | 1 | 50 + 20 steps | 81 (20) | hold-out: the max law under KV skew; H6 |
| **D-idle** | rank 0 at (8, 16K), ranks 1-3 empty | 1 | 50 + 20 steps | 81 (20) | idle-worker cost (the simulator charges 0) |
| **I** one rank chunks | population (8, 16K) everywhere; rank 0 injects (H, C): H = 0 × C ∈ {16, 128, 256, 504}, and H ∈ {32K, 128K} × C ∈ {128, 504} | 8 | 5 + 2 injections each | 627 (192) | latency_prefill, gamma, alpha, beta; coupling on the decode ranks (H2, H5) |
| **I-alone** | no population; rank 0 injects (H, 504), H ∈ {0, 32K, 128K} | 3 | 5 + 2 | 21 (6) | pure chunk cost; idle-rank coupling; eager by construction (§4) |
| **S** all ranks chunk | population (8, 16K); every rank injects (32K, 504) in the same iteration | 1 | 5 + 2 | 77 (24) | hold-out: max vs sum (H4) |
| **L** large chunk (mandatory, load 2) | `--chunked-prefill-size 16384` (4096 per rank); population (8, 16K); rank 0 injects H ∈ {0, 128K} × C ∈ {1024, 2040, 4088} | 6 | 3 + 1 | 275 (72) | alpha (the C² term), with gamma and latency_prefill; chunk-size policies |
| **I-split** | population (8, 16K) on ranks 1-3, rank 0 empty; rank 0 injects (128K, 504) on load 1, and (0, 2040), (128K, 2040) on load 2 | 3 | 5 + 2 | 242 (72) | hold-out: a prefill-only rank next to decoding ranks, the chunk iteration of the baseline and PrefillDelayer policies |
| **Total, per platform** | **loads 2 and 1** | **27** | | **~1,730 (~485)** ≈ 6,900 rank forwards | |

*Added 2026-10-22, P2 only (user). Cell I shows that chunk 512 interferes: at H = 0 one rank's
504-token chunk takes every rank's iteration from 23.5 to 73.6 ms, and at H = 128K to 480 ms. So
**I-256** runs after the replays, as stage 9 (`stages_a100.yaml`), on a load `sarathi_256` that is
Sarathi at a 256-token budget per rank. It keeps I's population and injects (H, 248) at H ∈ {0, 32K,
128K}, between I's C = 128 and 504 at every H. It costs ~6 min of pod time and feeds no fit.*

A profiled repeat is a ~12-iteration window around its injection (or 20
steps of a population), traced on all 4 ranks. The measurement itself is
~2-3 min of GPU time per platform. The stage's ~20 min of wall time is
client orchestration plus the second engine load.

All cells run on both platforms. KV check *(estimate)*: the largest
per-rank footprints are D-skew's 384K (rank 0) and I's 128K + 128K =
256K, under every pool (D6); each cell's population is drained before the
next. In S, the four requests are sent together, and each repeat is
labelled from the iteration where its chunks actually ran (step log),
not from the send time. *Admission gate (2026-10-21, A100 bring-up):* sent
together is not enough. The tokenizer manager passes the 33K-id bodies on
one after the other, ~10 ms each, so S's two chunks ran in forwards N
and N + 1 in 15 of 17 attempts at a 27 ms decode step, and four ranks would
spread over more than a forward. Every injection now carries an
admission gate (`ivsg/admission_gate.py`): each rank holds it in its
waiting queue until the client, once every injection of the attempt is
held, creates the gate's release file; the ranks then admit them in the
same walk. `injection_attempts` stays, for a release that falls between
two ranks' walks (~0.1 ms of a 27 ms step). In L, chunks above 2048 per rank exceed the
prefill graph's clamp and always run eager. alpha is fitted from GPU
kernel time, which the graph mode does not change; latency_prefill is
fitted per realised mode (§6.5). *P2 (2026-10-22): every chunk iteration
of every cell replayed the prefill graph, L's 4088-token chunks too
(padded to 4096 per rank, MAX_LEN), so P2 has one latency_prefill.*

### 6.3 Replay of agent_70k

**Workload.** The request list is generated by thunderagent-replay's own
`RequestGenerator` with a fixed seed and the agent_70k distributions,
written to JSONL (arrival, prefix, n_prefill, n_decode) together with the
simulator commit. The client and the simulator read the same list.

*Revised 2026-10-22, from P2 on (user): the prefixes are scaled down to a
50K median and drawn from a log-t, `logt:mu=10.820,sigma=0.2789,df=3`
(thunderagent-replay's `logt` family), for a sharper centre and heavier
tails than the lognormal at the same log-space SD: ~9 resident requests
per rank on P2 instead of ~6, 0.78 % clipped at 200K
(`analysis/p2_prefix_distribution/`), and floored at `lo=20000` (2.3 % at
the floor). P2 replays at the high rate only.*

Caps applied identically to both (D4): prefix `hi=200000` (clips ~1.5 %),
n_decode `hi=8192` (clips ~2.4 %). Without the cap, a single 65K-token
decode would keep a run alive for ~40 min.

**Client.** An open-loop asyncio client:
- sends each request at its arrival time to `/generate`, with `input_ids`
  (random distinct prefix ids + new tokens), the `kv_hints` mock prefix,
  `max_new_tokens = n_decode`, `ignore_eos`, greedy sampling and
  streaming;
- does not pin ranks: the DP controller routes them with `total_tokens`;
- records each token's arrival time (TTFT, every TBT gap) and the
  server-side meta_info.

All token ids are random and distinct per request (D10).

**Measured window.** As in the simulator, the first and last 10 % of
arrivals are excluded. **The run stops as soon as every measured request
has completed**; requests still in flight keep the load realistic until
then. Each run starts after a fresh-load warm-up (a few requests, not
measured), and the radix cache is flushed between runs.

**Runs per platform** (D5):
- **Policies (decided):** the baseline (load 3), PrefillDelayer (load 4)
  and Sarathi (load 1). All three use `total_tokens` load balancing,
  balanced expert routing, and the same request list and arrival seed.
- **Rates are common to the three policies**, so their runs compare:
  nominal ≈ 60 % and high ≈ 85 % of the *lowest* ceiling among them, so
  no run is unstable and fails to drain. **Decided (D5, user
  2026-10-19):** the starting ceilings are the calibrated simulator's;
  they are replaced by the ceilings measured on the GPUs before the
  long runs (below). The simulator's own agent_70k sweeps ranked sarathi above
  prefill-delayer and default, but that was W = 8 with 9B costs; it is
  not assumed here.
- **Grid (decided, D5):** P1 runs 3 policies
  × 2 rates = 6 runs. P2 runs 3 policies at the nominal rate = 3 runs:
  C4 needs one rate, and the high rate would add 3 runs, ~1 h.
- **Size:** 300-400 requests each, ~15-20 min each *(estimate: capacity
  ~5e-4 req/ms on both platforms: ~8 resident requests per rank × ~66 s
  mean service time on P1, ~6 × ~47 s on P2)*.
- **Choosing the rates, on the pod.** After load 2 and load 1's
  controlled cells, the pod's CPU fits the costs and simulates the
  three policies' ceilings, while the GPUs run the probes. Before the
  first replay, a **ceiling probe** on each policy's own load measures
  the rate it actually sustains:
  - **Probe:** a closed loop. The client keeps a fixed number of
    requests in the system, about twice what the pool holds *(estimate:
    64 on P1, 48 on P2)*, so every rank always has a waiting queue.
    Mock prefixes appear only at admission (D3), so the queue costs no
    KV. Requests come from the same generator and caps, with the
    probe's own seed.
  - **Ceiling:** completed requests per second over a window that
    follows a warm-up *(estimate: 3 min warm-up, then a 5-min window,
    ~150 completions at ~0.5 req/s, ±10 %)*. The warm-up skips the
    start, when short requests finish first and inflate the rate.
  - **Rates:** 60 % and 85 % of the lowest measured ceiling, taken at
    the lower end of its 90 % interval (batch means), so an optimistic
    estimate cannot push the high rate past the real ceiling.
  - Each measured ceiling is reported next to its simulated one, a
    first C3 check before any replay.
  - The probe's in-system count, warm-up, window and interval are
    config values (§10.1).
- **Model executions:** ~30K group iterations per run *(estimate: ~20
  min at ~40 ms)*, so ~180K on P1 and ~90K on P2.
- **Optional,** nominal rate only, +1 engine load each (these are server
  arguments):
  - round_robin load balancing with Sarathi, as a contrast: the
    simulator's least-loaded result was its largest single effect;
  - natural expert routing (D12).

**Simulator side.** Each real policy has a simulator counterpart:

| Real policy (load) | SGLang | Simulator |
|---|---|---|
| **Baseline** (3) | default scheduling: 8192 → 2048 per rank; no mixed chunk, so a rank with a prefill batch runs it alone and its decodes wait; prefill has priority | `--policy default`, `chunk_sizes (2048,)`, `max_num_batched_tokens 2048`, `allow_local_mixed_pd_batches False`, `allow_global_mixed_pd_batches True`, `prefill_priority True`, `max_batch_size 128`, `allow_preemption False`, `max_tokens` non-binding |
| **PrefillDelayer** (4) | baseline + `--enable-prefill-delayer` (30 delay passes; watermark and queue trigger off) | `--policy prefill-delayer`, the same base options, `max_delay_passes 30`, `token_usage_low_watermark 0`, `queue_min_ratio 0` |
| **Sarathi** (1) | 2048 → 512 per rank, mixed chunk (the budget includes decodes) | `--policy sarathi`, `token_budget 512`, `max_batch_size 128`, `reserve_decode` (D15) |

All three also get:
- `--workers 4 --memory-capacity <the platform's pool, D6>`;
- the C2 costs, and warmup and cooldown of 0.1;
- `--decode-estimate oracle` (D15);
- a **new load-balancing method, `sglang_total_tokens`**, that replays
  SGLang's rule (§4). Tokens are the current KV in use plus waiting
  lengths, from a snapshot taken every 15 decode iterations and after
  prefill or idle iterations, with `len(input_ids)` added per dispatch
  in between and ties going to fewer requests. Details the method must
  copy (`LB_TOTAL_TOKENS_VS_SGLANG.md`):
  - it picks **at arrival**, from the latest snapshot published by
    then, not at the next iteration boundary with live state;
  - `len(input_ids)` is the whole prompt, cached prefix included;
  - KV in use excludes the evictable radix cache, so finished requests
    leave no residue after the next snapshot;
  - a rank's chunk-prefilling request counts only the KV allocated so
    far;
  - a snapshot still counts the requests that the batch it closes
    finished;
  - *(source, found in B1)* a decoding rank publishes too when another
    rank extends: DP attention then converts its decodes to a 1-token
    extend (`managers/scheduler_components/dp_attn.py:729-759`,
    `schedule_batch.py:3225`), unless a rank is idle or the prefill CUDA
    graphs cannot replay. The method assumes the conversion whenever no
    rank is idle; the step log's `forward_mode` per rank checks it.

The new method, like the `steps.host` field of §7.4, is a change in
thunderagent-replay. The simulator's existing `total_tokens` (expected
final context, read live) is also run and reported, to show what the
difference in definition changes. **Both are implemented (B1,
2026-10-20), on thunderagent-replay main since the user's edits landed
(2ec3f46, ca97df7).**

- **The PrefillDelayer copy is still current.** The simulator's version
  was copied from sglang@2f5c9ac. Between 2f5c9ac and v0.5.22,
  `managers/prefill_delayer.py` changed only in plumbing and in the
  queue trigger's `max_delay_ms` timeout, which ranks now agree on. The
  queue trigger is off here, so the algorithm is the same. *Rechecked in
  B1 (2026-10-20, source):* five commits touch the file, and none
  changes a decision with the watermark and the queue trigger off; the
  call sites and the flag defaults are unchanged; the port matches
  v0.5.22, the user's uncommitted edits to it included (they only record
  decision codes).
- **Semantic gaps to carry into C3** *(source, checked in B1 on
  2026-10-20)*:
  - **Prefill batch shape: not a gap.** SGLang continues its chunked
    request first, then admits whole requests in FIFO order and cuts the
    last one into the next chunked request (`schedule_policy.py`
    `add_chunked_req`, `add_one_req`; `scheduler.py:4053-4176`). A rank
    therefore holds at most one partial prefill. The simulator's FIFO
    packing builds the same batches, and so does its Sarathi, which
    serves ongoing prefills before admitting new ones. With mixed
    chunk, the running decodes count against the 512-token budget in
    both.
  - **Decode reservation: a gap, but not the one assumed (D15).**
    - With `ignore_eos`, SGLang reserves each request's true remaining
      output capped at 4,096 tokens, so `new_token_ratio` plays no part
      (`schedule_policy.py:754-763`, `:1346-1353`; the cap is
      `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION`).
    - SGLang retracts only when the next decode step does not fit in
      memory. It retracts the request with the fewest output tokens,
      requeues it at the tail, and recomputes it without its mock
      prefix, which stays in the radix tree.
    - The simulator's default reserves `decode_est` tokens: 1,207, the
      mean with hi = 8192, not ~1,430. 27 % of requests outgrow it. It
      preempts as soon as the reservations overflow, and requeues the
      latest admitted request at the head. That request then recomputes
      its whole context: ~80K tokens, ~40 iterations at 2048.
    - The simulator's Sarathi reserves no decode memory at all: it
      admits while Σ context ≤ 0.99 of the pool
      (`policies/sarathi_greedy_policy.py`). It preempts only on
      exhaustion, with the same full recompute (~160 iterations at
      512). In a check with thunderagent-replay's `costs.yaml` (300
      requests at 3e-4 and 5e-4 req/ms, both pools), it never preempted;
      reserving the final KV raised its TTFT p50 by 2-11 %.
    - Compare each run's simulated `preemptions` with SGLang's
      retractions (`num_retracted_reqs`).
  - **The overlap scheduler's lag.** Batch N+1 is scheduled before the
    results of batch N are processed (`scheduler.py:1975-2045`):
    - an arrival waits ~1.5 iterations for its first chunk (simulator:
      ~0.5), so the real TTFT is about one iteration higher;
    - memory freed by batch N is first seen when batch N+2 is scheduled.
  - **The decode→extend conversion** (above) also changes cost: the
    decoding ranks of the baseline's prefill iterations, which set its
    TBT, run extend graphs; the simulator charges such an iteration
    `latency_prefill` once, for all ranks. The fit (§6.5) sees the
    conversion through `graph_mode`.
  - **The PrefillDelayer amplifies the reservation gap.** At normal
    load it delays only when some ranks can admit their head request
    and others cannot. The reservation rule therefore decides between
    allowing a prefill and delaying it for up to 29 passes.

**Traces during the replay:** sampled windows, GPU kernels only, reduced
on the pod (§7.4, D17): a ~30-forward window every ~2 min, placed to hold
a sampled request's first chunk (D17 revised, 2026-10-21).

### 6.4 Pod time *(estimate, per platform)*

| Step | Time |
|---|---|
| boot, bootstrap; the first boot also downloads the weights (61 GB, ~10 min) and fills the caches | 20 min first, ~5 min after |
| PF1-PF8 incl. nccl-tests | 15 min |
| MoE Triton tuning, E=32 N=768, one GPU per batch-size slice (D7) | 20-30 min *(2026-10-21: 1336 configs at 1.2-2.9 s each on A100, 30-60 min for the first batch size per GPU; later ones to be measured)* |
| MoE staircase scan, one GPU, 544 values of Σ (§6.5, D16) | ~2 min *(estimate)* |
| load 2: engine load + graph capture, cell L and I-split's C = 2040 points (8 configurations, ~430 group iterations) | 15 min |
| load 1: engine load + graph capture | 5 min |
| controlled cells on load 1: 19 configurations, ~1,300 group iterations | 15 min |
| Sarathi ceiling probe on load 1 (the fit and the simulated ceilings run meanwhile, on CPU) | 8 min |
| load 3: engine load + baseline ceiling probe | 13 min |
| load 4: engine load + PrefillDelayer ceiling probe, rates chosen, PrefillDelayer replays (P1: 2 rates; P2: nominal) | P1 53 min, P2 33 min |
| load 3 again: engine load + baseline replays | P1 45 min, P2 25 min |
| load 1 again: engine load + Sarathi replays | P1 45 min, P2 25 min |
| copy back | 10 min |
| **total** | **P1 ~4.5 h, P2 ~3.5 h of a 4-GPU pod** (+ ~25 min per optional replay) |

Both platforms: ~8 pod-hours, about 32 GPU-hours. The measured ceilings
add ~25 min per platform: three probes and two extra engine starts,
minus the CPU step they hide. A 2-GPU bring-up pod
before P1 (D8, revised in B6; ~1 h *(estimate)*) catches plugin, client and
analysis bugs before the 4-GPU meter runs.

### 6.5 Deriving the simulator's constants

**What is measured.** From each profiled iteration i (§7.2), per rank w:
- the **worker cost** `A_{w,i}`: the rank's own work. Per layer, it
  runs from the layer's first kernel to the start of its MoE gather; it
  is summed over the 48 layers, plus embedding, LM head (D13) and
  sampling (the first layer's while the GPU is busy, so that an idle
  period before the forward does not count). The transfers and the router are not in it: they cost the
  same on every rank (§4);
- the **transfer phase** `X_i` = Σ_ℓ (the transfer part of the gather
  + that of the combine, xfer of §7.2, waits excluded), common to all
  ranks;
- the **MoE phase** `M_i` = Σ_ℓ (combine start − gather end): the
  router, top-k and expert compute on the gathered tokens, from the end
  of the dispatch to the start of the combine, common to all ranks
  (user, 2026-10-20);
- the **wait** `max_w' A_{w',i} − A_{w,i}`.

Closure check per iteration: `max_w A_{w,i} + X_i + M_i + host_i`, plus
any wait at the combine (reported), must equal the measured step time
(§7.1). The simulator's step is `latency
(+ latency_prefill) + max_w cost_w + ep_transfer(Σ) + moe(Σ)`: the fit
splits `max_w A_{w,i}` into the iteration's fixed latency, the intercept
every rank pays, and the per-rank cost. Plain iterations only give the
step time; they check that profiling changed nothing (PF7).

**Fit.** Medians per configuration, least squares on relative error (as
`thunderagent-replay/fit_costs.py`), one fit per platform. Where both
graph modes occur, there is one fit per realised mode; the step log
records which ran.

| Simulator constant | Its term | Fitted on | Regression |
|---|---|---|---|
| latency | per iteration, once, outside the max over ranks: fixed costs such as reading the weights from HBM (user, 2026-10-20) | D: the intercept of the decode law | A = latency + c_d · N + beta_decode · ΣKV |
| latency_prefill | added to latency in an iteration where any rank holds a chunk (user, 2026-10-20): every rank pays it, graph modes being voted across ranks (§4) | I, I-alone, L: the chunk law's intercept minus latency, per realised graph mode | A' = latency + latency_prefill + gamma · C + alpha · C(C+1)/2 |
| beta_decode, per-decode coefficient c_d | decode worker: Σ_decodes (alpha + beta_decode · KV) + gamma · N | D, 4 configs: N and Σ KV vary independently. (2, 128K) vs (8, 128K) separates per-request from per-KV cost, (8, 128K) vs (8, 384K) gives the slope, (32, 256K) checks both | A = latency + c_d · N + beta_decode · ΣKV |
| gamma, alpha | chunk worker: alpha · C(C+1)/2 + beta · C · H + gamma · (C + N) + its decodes | H = 0: I at C ∈ {16, 128, 256, 504} and L at C ∈ {1024, 2040, 4088}; rank 0's A minus its decodes' part (known from D) | A' as above, jointly over I and L |
| beta | per (new, cached) token pair | I at H ∈ {32K, 128K} × C ∈ {128, 504}; I-alone; L at H = 128K | slope of A' in C · H |
| moe_intercept, moe_per_token, moe_staircase_width, moe_per_unpadded_token | MoE expert compute: (moe_intercept + moe_per_token · ⌈Σ / w⌉ · w + moe_per_unpadded_token · Σ) / W, w = moe_staircase_width (user, 2026-10-20; the unpadded slope 2026-10-21) | all four: the staircase scan (below); M_i over all cells checks them (median ratio per gathered Σ) | least squares on relative error, w by trying each candidate on the scan; intercept and slopes × W = 4 for the simulator's single-GPU-equivalent convention, w as is (Σ is the cluster's total) |
| ep_transfer_intercept, ep_transfer_per_token | gathered EP's dispatch and combine transfers: ep_transfer_intercept + ep_transfer_per_token · Σ, once per iteration, outside the max (user, 2026-10-20; §4) | X_i over all cells, Σ = 8 … ~4,100; checked against PF2's link law at the same message sizes | least squares on relative error; not × W: every rank moves all Σ tokens |
| memory_capacity | KV tokens per worker | configuration | the platform's pinned pool (D6) |
| attn_scale | | | 1: the constants are measured on this model |

- **alpha comes from L** (mandatory, user 2026-10-19). At C ≤ 504 the
  C(C+1)/2 term is only ~1-2 ms *(estimate)*. At C = 4,088 it covers 66×
  as many token pairs, so L's three chunk sizes at H = 0 pin alpha,
  separately from gamma (linear in C) and the intercepts. The chunk
  constants are fitted jointly over I and L. latency_prefill is fitted
  per realised graph mode, since L's chunks above 2048 per rank always
  run eager.
- **The MoE staircase** (user, 2026-10-20; how it is measured: D16,
  decided). The expert GEMMs run in tiles: `moe_align_block_size` pads
  each expert's tokens to a multiple of the tuned config's
  BLOCK_SIZE_M. Under round-robin routing each of the 128 experts gets
  Σ · 8 / 128 = Σ / 16 tokens (§4), so the time rises in steps of
  16 · BLOCK_SIZE_M tokens of Σ, at least 256. The cells give ~12
  distinct Σ, too few to place the steps, so the width comes from a
  scan. On one GPU, right after PF3's tuning, `client/moe_scan.py`
  times one rank's expert compute at every Σ of `preflight.yaml`
  `moe_scan`: every 16 tokens up to 8,704, the baseline's largest
  iteration. It runs SGLang's fused MoE with the tuned config over the
  rank's 32 local experts, with round-robin top-8 ids from SGLang's own
  kernel and the other ranks' experts masked as the standard
  dispatcher does under `--moe-a2a-backend none`. The fit keeps the
  candidate width that fits the scan best, with the scan's intercept
  and slopes (user, 2026-10-21). Each step re-reads every expert's
  weights; the work per routed row (sorting, permutation, activation)
  is the slope within a step. The cells' M_i only check the law, their
  median ratio to it per gathered Σ, since it leaves out the router
  and top-k: on the A100 bring-up the cells gave 8 distinct Σ, and a
  law fitted on them had a negative intercept (−39 ms), its first step
  pulled down by a Σ = 4 iteration that touches a quarter of the
  experts. The tuned config can change BLOCK_SIZE_M between batch-size
  buckets: the scan's residual shows whether one width suffices.
- **The simulator's per-decode term is alpha (+ gamma).** If c_d − gamma
  differs from the chunk-fitted alpha, the difference is a per-request
  decode cost. It is reported as a proposed constant `delta_decode`. The
  9B fit found 0.086 ms and dropped it (`fit_costs.py:19`).
- **The transfers are `ep_transfer`, the router is MoE** (user,
  2026-10-20, after §4's source check). Both scale with Σ on every
  rank, so they sit outside the max over ranks, and gamma keeps only
  each rank's own linear work (projections, norms, LM head).
  `rtx6000_8w.yaml`'s guessed 0.0018 ms/token of all-to-all in gamma
  belongs to an all-to-all dispatch, not to this deployment. The I cells
  check the source reading on the hardware: rank 0 holds C + 8 tokens
  and the others 8, so a transfer or router time that differs between
  the ranks of one iteration reveals a per-rank part, which then
  returns to gamma. MAX_LEN iterations move W · max rows instead of Σ:
  coupling term (d) covers the transfers as well as the MoE. The
  transfer time is also reported on its own, for C4.
- **Its contribution** *(estimate, until PF2 measures the links)*. Per
  layer and rank, the SUM_LEN all-reduce moves 2 (W − 1) / W = 1.5
  times the Σ × 4 KiB buffer, and the combine about one more: ~2.4 ×
  4 KiB × 48 layers ≈ 0.47 MB per token per iteration. At ~25 GB/s of
  bus bandwidth over PCIe (P1) that is ~0.019 ms per token: ~10 ms per
  iteration at Σ = 512 and ~40 ms at Σ = 2,050 (S), plus the latency of
  96 collectives in the intercept. NVLink (P2) should be about 10×
  lower. On P1 the transfers may therefore rival the MoE compute. The
  simulator reports their total and share of time next to MoE's
  (`EP transfer share`).
- **Coupling terms the simulator lacks.** Each is measured as a residual
  of the fitted law, and proposed as an extension only if it is not
  negligible:
  - (a) decode ranks in a chunk iteration: their A minus the same
    population's A in D, beyond latency_prefill (graph-mode and padding
    coupling, H2);
  - (b) an idle rank's cost (D-idle, I-alone);
  - (c) rank 0's mixed-batch non-additivity: I minus (I-alone + D);
  - (d) MAX_LEN padding in M_i: Σ replaced by W · max.
- **Hold-out.** D-skew and S are not fitted. The fitted law must predict
  their step times (target: within 10 %), measured as the iteration's
  GPU time, the device timer's max over the ranks (decision D, user,
  2026-10-21); the step time (§7.1) is reported next to it. The laws
  are fitted on GPU time, and the overlap scheduler shifts ~20 ms of an
  injection iteration's GPU time into the step before it, its result
  being handled after the CPU has launched the next forward (A100
  bring-up: S 135 ms of step time, 155 ms of GPU time). C3 then tests
  the law at the request level, where the shifts cancel.
- **Output:** `qwen3_30b_<platform>_4w.yaml` with the simulator's keys,
  plus a residual report per configuration and the coupling terms.

## 7. Instrumentation

### 7.1 Per-iteration, per-rank step log (plugin `ivsg.steplog`)

AROUND hooks on the scheduler's batch launch and result processing write
one row per (rank, `forward_ct`):

- host monotonic launch and result times (all ranks share the host clock);
- device forward time (DeviceTimer);
- forward mode (extend / mixed / decode / idle);
- graph mode realised (decode graph, prefill graph or eager) and the
  padding mode (MAX_LEN or SUM_LEN);
- local tokens, global_num_tokens, padded tokens;
- num decodes, decode KV sum;
- chunk tokens and the chunk's prefix length;
- the request ids in the chunk;
- the mock-prefix hook time if any;
- a profiled flag, and a profiler_overhead flag on the forwards next to
  a window, whose step time can hold the profiler's start or its stop
  and trace export (B5 review).

Rows join across ranks on `forward_ct`. The iteration's step time runs
from the previous iteration's result to its own, both the last rank's,
or from its own launch after an idle period (B5). Not launch to launch:
the overlap scheduler launches forward k, then waits for the result of
k − 1 (`scheduler.py:2021-2034`), so the period after launch k is set by
forward k − 1. A long launch delays the previous result, so a step can
also hold part of the next forward's GPU time; the hold-outs therefore
compare GPU time (§6.5). Per rank, own work vs waiting comes from the
traces.
Client-side TBT is the user-visible per-token latency.

### 7.2 Per-layer attribution from traces

Kernel classes for Qwen3-MoE on SGLang, finalised by the PF6 census:

| Group | Kernels |
|---|---|
| Attention | flashinfer prefill/decode/ragged kernels, KV-cache store, RoPE, QK-norm |
| Attention projections | qkv and o GEMMs |
| MoE compute | router GEMM, top-k, align/sort, `fused_moe_kernel` ×2, act_and_mul, moe_sum_reduce |
| MoE gather / combine | gather: NCCL AllReduce (SUM_LEN), AllGather (MAX_LEN), custom all-reduce on P2; combine: one NCCL Reduce per rank, grouped (reduce_scatterv, in both modes) |
| Other | RMSNorm, embedding, lm_head, LM-head gather, sampling |
| Unattributed | wall − GPU busy |

The 48 combine collectives per iteration mark the layer boundaries.
**Collective split:** for each collective (layer ℓ, iteration i) on rank
r, `wait = max_r' start_r' − start_r` and `xfer = end − max_r' start_r'`.
Summed over layers, wait is the straggler term measured directly and xfer
is the communication term. This needs PF8's clock check.

### 7.3 Per run

Every flag and env, the realised backends and kernels, the KV pool per
rank, the capture sizes, topology, NCCL version, the MoE config used, the
SGLang version, the image digest, and the simulator commit.

### 7.4 The simulator's graphs, for real runs

Every run, controlled and replay, is also written in the simulator's own
trace schema (`Trace.write`, `simulator.py:444-505`). `visualize.py` then
draws real runs with its own code, side by side with the simulated run
of the same request list. The views: timeline_focus, attention_slack,
load, worktime, memory, latency, stalls, waste_by_iteration,
unserved_tokens, requests_in_system, arrivals, load_balance.

| Trace field | Real source |
|---|---|
| steps.start | the iteration's start (§7.1: the previous result, or its launch after an idle period), ms from the replay's start, the origin of the arrival times |
| steps.attn_max, attn_mean | max and mean over ranks of the worker cost A_w (traces, §6.5) |
| steps.moe | M_i (traces) |
| steps.ep_transfer | X_i (traces): the transfer parts of the gathers and combines |
| steps.latency | **modelled**: the fitted latency (+ latency_prefill in a chunk iteration), taken out of every rank's A_w, so that attn_max and workers.cost are the simulator's per-worker cost |
| steps.prefill_tokens, decode_tokens | step log |
| workers.cost | A_w per rank (traces) |
| workers.prefill_tokens, decode_tokens, prefill_reqs | step log |
| workers.kv, waiting, usage | step log, the previous forward's row (closed after this iteration's admission): KV tokens of resident requests, queue length; usage = SGLang's total_tokens load (KV in use + waiting lengths) |
| workers.prefill_share | **modelled**: the fitted constants applied to the logged batch. A mixed batch's attention is one kernel, so the split cannot be measured |
| workers.decision | prefill-delayer runs only (the plugin logs its decision), else null |
| requests.* | client timestamps + meta_info: arrival, admit (first scheduled iteration), first_token, completion, lengths, worker = dp_rank; lb_* from the plugin's hook on the DP controller's `total_tokens_scheduler` (`ivsg/dispatch_log.py`): every rank's tokens and requests at the pick, and the winner |
| steps.host *(new)* | the step time (§7.1) − (latency + attn_max + ep_transfer + moe): host and sync time the overlap scheduler leaves exposed. visualize.py takes dt = latency + attn_max + ep_transfer + moe + host; a backward-compatible change in thunderagent-replay adds host when the field is present |

**workers.cost is measured on sampled iterations (D17).** Replay
iterations are traced in a ~30-forward window every ~2 min
(`replay.yaml` sampled_windows), each opening a few forwards before a
sampled request arrives so that it holds that request's first chunk (D17
revised), GPU kernels only (no CPU ops, stacks or shapes). Continuous tracing, the plan until B6, does not fit SGLang's
profiler: a window's trace is exported synchronously in the scheduler,
followed by a barrier on all ranks
(`scheduler_components/profiler_manager.py:330-342`; the v2 manager
too), and `/start_profile` is refused while a window is open, so rolling
windows would leave untraced forwards between them and stall the replay
at every export. Iterations are delimited by the MoE collectives, one
gather and one combine per layer and forward on every rank, an idle one
included (B5: a forward's first GPU operation differs between decode,
extend and IDLE batches), and matched to the step log's `forward_ct` in
order; the pod reduces each window to per-iteration rows. The other
iterations carry null costs in the trace, their step past the fitted
latency in `steps.host`, and `steps.traced` false; the views that need
cost (attention_slack, waste_by_iteration, unserved_tokens, parts) use
the sampled iterations only. That last part is a visualize.py change in
thunderagent-replay, made on its main (75784c8, 2026-10-20): an untraced
step's null costs read as 0, its host holding the step past latency. A
window still pending when a replay stops is cleared, so that the
next replay's forwards do not open it.

## 8. Hypotheses

- **H1 attention imbalance dominates.** In iterations where one rank
  chunks over a long prefix, decode ranks wait for its attention: ~110-140
  ms per 504-token chunk at H = 70K against ~33-46 ms decode steps at
  agent_70k's resident load *(estimate)*. TBT p99 on every rank ≈ the slowest chunk iteration.
  Falsified if the wait (T1) is not the largest term in I at H = 128K.
- **H2 graph and padding coupling.** In an iteration with a chunk, the
  decode ranks either run the prefill graph padded to the chunk rank's
  token count (dense + MoE work on pad rows, comm ∝ 4 × max) or run eager
  (host overhead). Either way they pay more than their own work plus the
  wait. I and I-alone log which mode ran and what it cost.
- **H3 communication is second order for this model on PCIe, negligible
  on NVLink.** Σ tokens ≈ 536 in an I cell, 4 KiB per token per layer:
  ~0.25 GB per iteration under SUM_LEN, ~0.4 GB under MAX_LEN padding
  (the combine keeps real per-rank sizes) *(estimate)*. What padding
  mainly inflates is the decode ranks' MoE work: 4 × 512 rows instead of
  ~536. C4 decides.
- **H4 aligned prefills cost ≈ max for this model**, since attention
  dominates and the MoE is small. That favours the prefill delayer here,
  unlike a communication-heavy setup. Tested by S.
- **H5 the simulator's law needs coupling terms.** The prefill
  intercept applies to every worker of a chunk iteration, not only the
  chunk's (the simulator's latency_prefill now assumes so); idle workers
  are not free; mixed-batch attention is not additive. I, D-idle and
  I-alone test each.
- **H6 per-layer barriers.** `Σ_ℓ max_w` exceeds `max_w Σ_ℓ` only when
  ranks are slow in different layers. With all layers identical in this
  model, expect equality except under D-skew jitter.

## 9. Preflight gates (PF), per platform

- **PF1 topology:** `nvidia-smi topo -m`, P2P matrix, NUMA, PCIe gen and
  width, SKU, power limit, driver. The v0.5.22 image is CUDA 13.0 only,
  so it needs a driver ≥ 580; on P2, pick a host that has one.
- **PF2 the link law:** nccl-tests all_reduce, all_gather, reduce,
  reduce_scatter on 4 GPUs at 4 KiB × {1 … 16384} tokens. Fit
  `t = a + bytes / B`.
- **PF3 MoE config:** tune or confirm the `E=32,N=768` Triton config
  (D7); log which file the engine loads. The search space is the platform's grid (SGLang's 1920
  configs on P1 and P2) less the configs whose tiles cannot fit the GPU's shared memory: Triton
  compiles each before refusing it at launch, at 1.2-2.9 s a config on the A100 bring-up
  (`client/moe_tuning.py`, 2026-10-21; 1336 left on A100). Then the MoE staircase scan
  with that config, on one GPU (§6.5, D16). *Revised 2026-10-22 (user: tune in well under an
  hour, a less perfect config accepted): P2's grid drops the values that seldom win on sm_80
  in SGLang's shipped A100 / A800 configs, 264 configs left (`platform_a100.yaml`), ~10 min
  instead of ~40 at the 1.3 configs/s per GPU measured on the P2 pod.*
- **PF4 boot readback:** attn-dp/ep/tp sizes, a2a backend, attention
  backend, KV pool per rank (`KV Cache is allocated … #tokens`), max
  running requests per rank, capture sizes, and the peak memory over the
  worst iterations of the replay loads (load 1's S cell and a full
  decode batch; load 3's 2048-token chunks on all ranks). The D6 pool
  must leave ≥ 2 GiB free at that peak; otherwise it steps down by 32K.
- **PF5 routing and plugins:** a pinned request lands on its rank; both
  plugins loaded on all 4 schedulers; the mock prefix gives
  `cached_tokens = H` in meta_info and no extend of H.
- **PF6 kernel census:** one profiled window holding decode-only, mixed,
  chunk-alone and idle steps; every kernel classified (§7.2), zero
  unclassified.
- **PF7 routing and tracing overhead:** per-rank MoE token counts are
  equal (± 1 slot) under the round-robin override. Traced and plain step
  times on the D cells agree within 3 %, so that the traced decomposition
  is unbiased. *(B6: the balance is checked through PF4's readback of
  `SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS` on every rank, since the token
  counts per rank are in no log; the kernel deals the slots exactly,
  `layers/moe/topk.py:425-575`. The replay tracing is D17's.)*
- **PF8 clock alignment:** the ends of one collective agree across ranks
  within ~20 µs.

## 10. Implementation (dev box first, offline tests)

### 10.1 Guidelines *(user, 2026-10-19; binding for all code here and in thunderagent-replay)*

The user insists strongly on these. Code is read by a human first.

- **Names.** Clear, explicit names that say what the value is, with its
  unit when it has one: `chunk_tokens`, `history_tokens`,
  `kv_pool_tokens`, `step_ms`, `rank`. The vocabulary is this plan's,
  SGLang's and the simulator's, and a quantity the simulator also has
  keeps the simulator's name, so the comparison reads directly. No
  generic names (`data`, `info`, `result`, `obj`, `manager`, `handler`,
  `helper`, `utils`, `process_*`, `do_*`), no filler adjectives
  (`enhanced`, `robust`, `smart`, `advanced`, `comprehensive`, `final`,
  `new`), and no abbreviation the plan does not define (DP, EP, KV, TTFT
  and TPOT are defined).
- **Documentation.** Every module says in its docstring which section
  of this plan it implements. Every function has type hints and a
  docstring stating what it does, each parameter with its unit, what it
  returns, and any side effect (files written, engine state changed).
  Comments say *why*, not what; code that relies on an SGLang behaviour
  cites the v0.5.22 source line.
- **Concise.** Straight to the point, readable by a human:
  - a function, not a class, unless state must persist;
  - no abstraction with a single user, no option nothing uses yet, no
    dead or commented-out code;
  - no defensive layers for cases that cannot happen; unexpected input
    fails loudly instead of falling back silently;
  - reuse thunderagent-replay (`RequestGenerator`, the trace schema)
    instead of copying it.
- **No hardcoded parameters or configuration.** Every run parameter
  lives in `configs/` and is copied into each run's directory with its
  provenance: model, image digest, engine flags, pool size, chunk sizes,
  cells, rates, seeds, caps, paths. Scripts take a config path as
  argument. Defaults live in the config files only, never duplicated in
  code. Code holds no numbers except unit conversions.
- **Outline before code.** B0 lays down the code's outline and has the
  user confirm its modest size before any implementation (§10.3).

### 10.2 Repository layout

**`OUTLINE.md` (B0, approved 2026-10-19) supersedes this sketch:** it
gives every file, its signatures, its size and the documented config
values.

```
~/interference-validation/
  PLAN.md
  configs/         every run parameter (§10.1): platforms, engine loads, cells, replay
  ivsg/            pip package; entry point sglang.srt.plugins
    mock_prefix.py   §5
    steplog.py       §7.1
  client/
    requests.py      thunderagent RequestGenerator → JSONL (seed, caps, simulator commit)
    replay.py        §6.3 open-loop client, and the closed-loop ceiling probe
    inject.py        §6.2 populations and injections
  pod/
    Dockerfile       the image: SGLang by digest, ray, nccl-tests, the two checkouts (D11)
    entrypoint.sh    the image's command: bootstrap, the stages if asked, the pod held open
    bootstrap.sh     every boot: the caches, sshd, the weights
    deploy.sh        dev box: build the image; move a running pod's checkouts forward
    stages.sh        pf / tune / controlled / prof / ceiling / replay, tmux + EXIT lines
  analysis/
    join.py          cross-rank iteration table
    traces.py        kernel classes, layer split, collective wait/xfer
    fit.py           cost file for the simulator
    compare.py       simulator on the same request list vs the replay
    to_sim_trace.py  real runs in the simulator's trace schema (§7.4)
  tests/           CPU-only tests: client timing, join, trace classes, fit, plugin bookkeeping with fakes
```

### 10.3 Build order

- **B0 Outline, confirmed with the user before any code.** For each
  file of §10.2:
  - its purpose and plan section;
  - its public functions, with signatures and one-line docstrings;
  - the config keys it reads;
  - an estimated line count.

  Plus the `configs/` files with their keys and the thunderagent-replay
  changes. Indicative target *(estimate)*: about 1,500 lines of Python
  and 200 of shell, tests excluded. The outline may move a file or
  merge two; it is reviewed for size and clarity first.
- **B1** `client/requests.py` + `compare.py` skeleton: generate the list,
  run the simulator on it. In thunderagent-replay: the
  `sglang_total_tokens` load-balancing method (§6.3) and the `steps.host`
  trace field (§7.4). **Done 2026-10-20:**
  - `configs/` (8 files, from OUTLINE.md), `client/requests.py`, and
    `analysis/compare.py` (`simulator_system_args`, `simulate`; the
    rest comes in B5);
  - `tests/`: 6 tests, `PYTHONPATH=~/thunderagent-replay python3 -m
    unittest discover -s tests`;
  - the thunderagent-replay changes landed on its main the same day
    (§6.3);
  - the PrefillDelayer recheck and the semantic gaps (§6.3) led to D15,
    decided the same day.
- **B2** `ivsg.mock_prefix` + unit tests of the gate and lock bookkeeping
  against fakes. **Done 2026-10-20:**
  - `ivsg/__init__.py` (entry point, the action names the client
    imports), `ivsg/mock_prefix.py` (one AROUND hook, no lock of its
    own, §5), `pyproject.toml` (the `sglang.srt.plugins` entry point);
  - `tests/test_mock_prefix.py`: 7 tests against fake SGLang modules;
    the hook-target test runs where SGLang imports (the pod). Every
    SGLang name and signature the plugin uses was checked against the
    pinned source;
  - §4's one-partial-prefill claim checked.
- **B3** `ivsg.steplog`. **Done 2026-10-20:**
  - `ivsg/steplog.py`: one AROUND hook (`run_batch`) and five AFTER hooks
    (the three model runners' `execute`, `process_batch_result`, the
    PrefillDelayer's negotiation), plus a device-timer reporter;
    OUTLINE.md lists where it departs from the outline (a list of chunks
    per row, `waiting_tokens` for SGLang's `total_tokens` load, one hook
    per runner);
  - `ivsg/rank_log.py`: the per-rank log writer, moved out of
    `mock_prefix.py` and shared by both plugins; `ivsg/__init__.py`
    registers both;
  - `tests/test_steplog.py`: 6 tests against fake SGLang objects
    (overlapped rows and their GPU times, DECODE, MIXED, converted,
    prefill-only and IDLE batches, the failures); every hook was bound
    against its target's parameters read with `ast` from the pinned
    source, and the import-based target test runs on the pod;
  - left for the bring-up pod: the MoE's rows in a prefill-graph
    iteration. The graph's gather is captured at W × the capture bucket
    (`prefill_cuda_graph_runner.py:1522-1529`), so the MoE rows are
    probably Σ padded_tokens; PF6's kernel shapes settle it. Reading the
    batch at launch costs one pass over at most 128 requests per rank and
    iteration, before the forward is launched; it shows in `steps.host`.
- **B4** `client/inject.py`, `client/replay.py`. **Done 2026-10-20:**
  - `client/inject.py` (the cells, paced on the step log), `client/replay.py` (open loop and ceiling
    probe), the client's half of `client/engine.py` (flush, abort, profile; the run directory), two
    helpers in `client/requests.py`; OUTLINE.md lists the departures. Sizes: inject 359 lines (222 of
    code) against 150, replay 176 against 150;
  - `--incremental-streaming-output` added to the deployment (§6.1): without it, each streamed event
    repeats all the output so far;
  - `tests/fake_engine.py`, a fake SGLang server and step log, and `tests/test_inject.py`,
    `tests/test_replay.py`; they need aiohttp (in the SGLang image) and skip without it.
- **B5** `analysis/` + tests on synthetic traces and logs. **Done
  2026-10-20:**
  - `analysis/join.py` (the iteration table), `traces.py` (A_w, X_i, M_i,
    waits, kernel groups, the H6 barrier term), `fit.py` (every law of
    §6.5, the coupling terms, the hold-outs, the cost file and its
    report), `ceiling.py`, the rest of `compare.py`, `to_sim_trace.py`;
    OUTLINE.md lists the departures;
  - two corrections to this plan: the step time is result to result, not
    launch to launch (§7.1), and the traces are delimited by the MoE
    collectives, not by a first kernel (§7.4). `engine.yaml` gains
    `moe_layers`, and `kernel_classes.yaml` splits the MoE communication
    into `moe_gather` and `moe_combine`;
  - tests: `test_join`, `test_traces`, `test_fit`, `test_ceiling`,
    `test_to_sim_trace`, and `test_compare`'s simulated ceiling and real
    metrics (equal to `System.metrics` on a simulated run). scipy (the
    ceiling's t quantile) and matplotlib (`visualize.py`) are in the
    SGLang image; their tests skip on the dev box without them;
  - `ivsg/dispatch_log.py`, the DP controller's picks, which B2-B3 had
    left out: one AROUND hook on `total_tokens_scheduler`, its
    `dispatch.jsonl` read by `to_sim_trace.py` for the requests' `lb_*`
    (OUTLINE.md); `tests/test_dispatch_log.py`.
- **B6** `pod/`, the launch half of `client/engine.py`,
  `client/preflight.py`, `client/run_stages.py`, `client/moe_scan.py`;
  first run on the bring-up pod. **Done 2026-10-20, on branch `b6-pod`,
  held for the size check (OUTLINE.md):**
  - the review's pod-time risks in `client/inject.py`: cell S's injections
    are checked to run in one iteration and attempted again otherwise
    (`injection_attempts`); the step log is waited on before the
    injections' responses, both against `engine_wait_timeout_s`; a
    retraction fails the configuration (a population request prefilled
    twice, or `num_retractions` in any response); a run directory that
    already holds cells is refused;
  - every stage runs in a run directory of its own, a rerun resumes after
    the finished steps (`steps.jsonl`), and each replay is a step of its
    own;
  - D17: the replay is traced in sampled windows (§7.4); D8 revised: the
    bring-up has two GPUs, `configs/platform_bringup.yaml` with its own
    cells and stages files;
  - checked in the pinned image (pulled locally, no GPU): the test suite
    (80 tests, the plugins' hook targets against real SGLang among them),
    every launch command through SGLang's own parser and resolution, the
    MoE tuning script's CLI, the nccl-tests build against torch's NCCL,
    the bootstrap up to the weights. Ray, which the tuning script imports,
    is not in the image; the bootstrap installs it under the image's own
    pins.
- **Deployment** (user, 2026-10-21; D11 revised): `pod/Dockerfile`, `pod/entrypoint.sh`, `pod/deploy.sh`,
  `pod/README.md`; the bootstrap keeps only the per-boot work. The stock image left a first pod no way
  to get the code onto the volume, and its start command ran the bootstrap from there. Checked locally
  without a GPU: the build, the test suite in the image, a boot with a faked weight snapshot, the ssh
  sessions' environment, `deploy.sh update` and its refusal.
- **B7** the 2-GPU bring-up, then P1, then P2 (`pod/README.md`).

The local RTX 4060 (driver 560) cannot run the CUDA 13.0 image, so the
first engine contact is the bring-up pod.

## 11. Decisions

- **D1 controlled cells: DECIDED as recommended** (user, 2026-10-19).
  The eight cells of §6.2 with their repeat counts: D, D-skew, D-idle,
  I, I-alone, S, I-split, and L, which the user made mandatory to derive
  alpha and which runs first, on its own load. That is 27 configurations
  and ~1,730 group iterations (~485 traced) per platform.
- **D2 one configuration for everything: DECIDED as recommended** (user,
  2026-10-19). Overlap scheduler on, radix cache on, and **`total_tokens`
  load balancing** (the user changed this from round_robin the same day).
  Overlap and radix cache are production defaults; the prefill delayer needs overlap, and overlap
  hides the hook's CPU time. Attribution uses device timers and traces.
- **D3 when a mock prefix appears: DECIDED** (user, 2026-10-19). At
  admission, just in time, for now; this matches the simulator's memory
  accounting. **Planned change:** prefixes become evictable cache
  entries from arrival, closer to a real returning session. Queued
  prefixes then compete for KV, and an evicted prefix is recomputed as a
  real cache miss. This needs an arrival hook in the plugin (§5) and
  the matching change in the simulator.
- **D4 workload caps: DECIDED** (user, 2026-10-19). Prefix ≤ 200K
  (`hi=200000`, clips ~1.5 %) and n_decode ≤ 8192 (`hi=8192`, clips
  ~2.4 %), applied identically to the simulator and the replay; each run
  stops at the last measured completion.
- **D5 replays:** **DECIDED** (user, 2026-10-19):
  - load balancing is `total_tokens`, with the simulator's matching
    `sglang_total_tokens` method;
  - the policies are SGLang's default scheduling as the baseline, with
    PrefillDelayer and Sarathi under test. Each has its simulator
    counterpart (§6.3) and its own engine load (3, 4, 1).

  Rates and counts, DECIDED (user, 2026-10-19): common rates at 60 %
  and 85 % of the lowest ceiling, starting from the simulated ceilings
  and **revised from the ceilings measured on the GPUs before the long
  runs** (a probe per policy, §6.3); P1 runs 3 policies × 2 rates, P2
  runs 3 policies at the nominal rate; 300-400 requests each. Optional
  runs at the nominal rate: round_robin with Sarathi, natural expert
  routing.
- **D6 KV pool: DECIDED as recommended** (user, 2026-10-19; §3). One
  pinned pool per platform, shared by the three replay loads, inside
  SGLang's own margin for the baseline's 2048-token chunks: 672K tokens
  (688,128) on P1 and 512K (524,288) on P2. 720K / 560K only if PF4's
  measured peak allows. Load 2 keeps SGLang's default pool.
- **D7 MoE config: DECIDED** (user, 2026-10-19). Tune `E=32,N=768` at
  pod start on each platform, since neither has a config; keep the JSON
  on the volume.
- **D8 bring-up: DECIDED** (user, 2026-10-19). A 1-GPU pod first.
  **Revised (user, 2026-10-20, B6): a 2-GPU pod** (attention DP 2, EP 2).
  At tp = ep = 1 SGLang runs no collectives, and `analysis/traces.py`
  splits the forwards at the MoE gathers and combines, so one GPU could
  not test the trace reduction, PF6-PF8 or the fit.
- **D9 P2 EP backend: DECIDED, no DeepEP** (user, 2026-10-19).
  `--moe-a2a-backend none` on both platforms, so P1 and P2 differ only in
  hardware.
- **D10 token content: DECIDED** (user, 2026-10-19). Random distinct ids
  everywhere. With balanced routing, contents change neither attention
  time nor the MoE load.
- **D11 images: DECIDED** (user, 2026-10-19), **REVISED** (user,
  2026-10-21). The study's own image (`pod/Dockerfile`), built on the stock
  `lmsysorg/sglang:v0.5.22` pulled by digest: ray, nccl-tests and the two
  checkouts, as one-commit clones, baked in. Public on Docker Hub, pushed
  by the user; `pod/deploy.sh update` moves a running pod forward without a
  rebuild. Was: the stock image plus a bootstrap from the volume, which
  gave a first pod no way to get the code there. The SGLang commit and
  both digests are pinned at the top of this plan.
- **D12 routing override: DECIDED** (user, 2026-10-19).
  `SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS=1`: exact per-rank balance. A
  natural-routing replay at the nominal rate (+1 load) stays optional.
- **D13 `--enable-dp-lm-head`: DECIDED** (user, 2026-10-19). The LM head
  runs on each rank's own tokens, with no end-of-step gather: worker work
  in the simulator's terms.
- **D14 replay tracing: DECIDED** (user, 2026-10-19). Continuous kernel
  tracing reduced on the pod if PF7 passes, sampled windows otherwise.
  **Superseded by D17.**
- **D15 the simulator's decode reservation: DECIDED as recommended**
  (user, 2026-10-20; found in B1, §6.3 semantic gaps):
  - `decode_estimate: oracle` in `configs/replay.yaml`, option (b)
    below;
  - the Sarathi reservation: thunderagent-replay's `--reserve-decode`
    (fabbb77 on thunderagent-replay main), in the Sarathi policy's
    `simulator_args`.

  In the check of §6.3, the default policy preempted 1-2 times per
  300-request run with `mean`, and never with `oracle`. Option (c)
  stays in reserve, for if C3 shows preemptions. The options were:
  - (a) keep `decode_estimate: mean` (`configs/replay.yaml`): 1,207
    tokens, off by 1,066 on average. Long requests then outgrow their
    reservation and the simulator preempts them with a full
    recompute, which SGLang rarely does;
  - (b) `decode_estimate: oracle`: exact for the 93.6 % of requests
    with n_decode ≤ 4,096. It over-reserves the other 6.4 % by 2,497
    tokens on average, against footprints of ~83K;
  - (c) SGLang's rule in thunderagent-replay: a 4,096 cap on the oracle
    reservation, plus SGLang's retraction (a physical trigger, the
    fewest-output victim, a tail requeue, a recompute without the
    prefix).

  Separately, the simulator's Sarathi needs the default policy's
  admission reservation before its replay can be compared (C3).
  **Recommended:** (b) now, since it is a config value; the Sarathi
  reservation as a thunderagent-replay change before C3; (c) only if
  C3 shows preemptions.
- **D16 measuring the MoE staircase: DECIDED as recommended** (user,
  2026-10-20: the one-GPU scan). The law is the
  user's (2026-10-20): `moe_intercept + moe_per_token · ⌈Σ / w⌉ · w`,
  divided by W, measured during the validation and written into the
  cost file. **Decided:** the one-GPU kernel scan after PF3 (§6.5;
  ~2 min, no engine) gives the width, and the cells' M_i give the
  intercept and the slope. **Revised** (user, 2026-10-21, after the A100
  bring-up): the scan gives the whole law, a slope within the steps
  added, and the cells' M_i check it (§6.5). The alternative is an in-system cell that
  scans Σ every 16-64 tokens with traced injections. It sees the whole
  MoE phase, but costs ~250 more traced iterations, ~+50 % of the
  controlled stage's, ~15 min per platform *(estimate)*.
- **D17 replay tracing: DECIDED** (user, 2026-10-20, found in B6). Sampled
  windows, ~30 forwards every ~2 min (`replay.yaml` sampled_windows),
  whatever PF7 finds: SGLang exports a window synchronously in the
  scheduler and refuses a start while one is open, so continuous tracing
  would stall the replay and leave gaps (§7.4). `to_sim_trace.py` writes
  the untraced iterations without cost. **Revised** (user, 2026-10-21,
  after the A100 bring-up, whose 6 windows traced none of its replay's 90
  chunk forwards, ~0.3 % of ~35,000): chunk-triggered windows. After each
  window's interval the next request to arrive is sampled, and its window
  is placed from the step log, the sends untouched: on a busy engine ~6
  forwards before the arrival at the median step (PrefillDelayer's 29
  forwards later, its delay passes), on an idle one at the next forward,
  which is the request's. Each window records whether it caught the
  sampled request's first chunk, and its chunk forwards. Placed on the
  bring-up's 35 arrivals, the rule caught 32 first chunks, every start
  exact.
