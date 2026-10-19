# Interference validation: chunked prefill across DP-attention ranks under EP

**Status: PLAN, draft for discussion, 2026-10-19.** Nothing is implemented
or run. The controlled-injection cells in §6.2 are a proposal to settle
together; every other open choice is listed in §11 with a recommendation.

**Fixed by the user (2026-10-19):**

- Model **Qwen/Qwen3-30B-A3B-Instruct-2507** (regular attention + MoE);
  Qwen3.5-35B-A3B (hybrid) comes later and is out of scope here.
- **SGLang only** (vLLM dropped for now), at a recent release.
- Platforms, in order: **(P1) 4× RTX PRO 6000 Blackwell, PCIe**, then
  **(P2) 4× A100-SXM4 80GB, NVLink**. Both at DP attention 4, EP 4.
- A **Sarathi-like deployment**.
- Two workloads: **controlled injections**, cut down to the core cells,
  and a **replay of agent_70k**. The replay must measure only the intended
  load, never a preprocessing effect such as instantiating the mock KV
  prefixes.
- Objective: the fewest GPU hours that still reach the conclusions of §2.

Markers: *(source)* = read in SGLang v0.5.22 (`~/sglang-v0.5.22`, tag
v0.5.22, baa9befa38, 2026-10-13; paths below are under
`python/sglang/srt/`) on 2026-10-19; *(estimate)* = arithmetic, to be
replaced by a measurement; *(assumed)* = not checked yet.

---

## 1. What this validates

`~/thunderagent-replay/simulator.py` models a DP-attention + EP-MoE
cluster with one barrier per iteration:
`step = max_w attention_w + max(moe_floor, moe_per_token · Σ_w tokens_w) / W`,
per-worker `gamma · tokens_w`, a per-worker floor that is
`floor_prefill` only on workers whose batch holds a prefill chunk, and
zero cost for an empty worker (`simulator.py:101-158, 569-576`). Its
attention constants come from Qwen3.5-9B on one GPU; its MoE and
communication constants are guesses; its replayed workload is agent_70k
(Poisson arrivals; i.i.d. cached `prefix`, uncached `n_prefill`,
`n_decode`; metrics skip the first and last 10 % of arrivals,
`simulator.py:249-267, 581-619`).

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
  `qwen3_30b_rtx6000_4w.yaml`, `qwen3_30b_a100_4w.yaml`.
- **C3 validation.** The agent_70k replay under the Sarathi-like
  deployment against the simulator fed the identical request list with
  the C2 costs: TTFT, TBT, TPOT percentiles, throughput, per-iteration
  step distribution, and DP utilisation on sampled windows.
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

**KV pool pinned to the same size on both platforms**, 512K tokens per
rank (48 GiB): `--max-total-tokens 524288` caps each rank's own pool
(`mem_cache/kv_cache_configurator.py:2770-2786`). The simulator gets
`memory_capacity 524288`. On the A100 this needs a mem fraction of about
0.82 instead of SGLang's computed default (~0.70 *(estimate)*,
`arg_groups/memory_hook.py:302-400`); PF4 checks the headroom on P1 and
falls back to 384K on both if the A100 arithmetic is tight.

What agent_70k looks like on this model *(estimate)*: a mean context of
~83K tokens per request at completion is ~7.6 GiB of KV, so **~6
resident requests per rank**. A decode-only step then reads ~46 GiB of
KV plus 14.5 GB of experts per rank, **~35 ms**. A 504-token chunk over a
70K prefix is 4 · 504 · 70K · 4096 · 48 ≈ 2.8e13 attention FLOPs, **~110-140
ms** at 200-250 TFLOP/s achieved. So with a regular-attention model,
attention imbalance across ranks should dominate. That is why this model
comes first.

## 4. What SGLang does (source reading, v0.5.22)

**Launch.** `--tp 4 --attn-dp-size 4 --ep 4`; the older
`--dp-size 4 --enable-dp-attention` is deprecated and resolves to it
(`server_args.py:415-423`, `arg_groups/parallel_hook.py:39-61`). attn_tp
= moe_tp = 1.

**EP data path, `--moe-a2a-backend none`** (the only practical backend on
P1; kept on P2 for parity, see D9). Each rank gathers every rank's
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
SarathiServe that the comparison must carry *(assumed, check in B2)*: SGLang
holds one partially prefilled request per rank at a time; the simulator
gives a chunk to every ongoing prefill.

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
(`managers/io_struct.py:298-303`). Default load balancing is round_robin;
`total_tokens` = KV in use + waiting sequence lengths, from a snapshot
every 15 decode steps (`managers/scheduler_components/load_inquirer.py:128-133`).

**Observability.**
- `--enable-metrics` adds queue_time, forward_entry_time,
  prefill_finished_time and first_token_latency to each response's
  meta_info (`observability/req_time_stats.py:506-532, 1222-1247`).
  `--export-metrics-to-file` writes one JSON line per request
  (`observability/request_metrics_exporter.py:72-160`).
- `--stream-interval` defaults to 1: every token is streamed.
- `--enable-forward-pass-metrics` publishes per iteration and rank the
  GPU forward time and batch counts, but no timestamp, forward mode or
  graph flag (`observability/forward_pass_metrics.py:65-117`), so a
  plugin logger is still needed (§7).
- `SGLANG_ENABLE_METRICS_DEVICE_TIMER=1` (GPU time per batch) and
  `SGLANG_ENABLE_METRICS_DP_ATTENTION=1` (global_num_tokens, sync wait).
- Torch profiler over `/start_profile` (start_step, num_steps, with_stack,
  record_shapes); one trace per rank, `{id}-TP-{t}-DP-{d}-EP-{e}.trace.json.gz`;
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
- **Just-in-time instantiation, at admission** (D3). An AROUND hook runs
  right before the waiting-queue walk offers the request to the
  PrefillAdder (`scheduler.py:4136-4150`). It allocates H KV slots
  (`alloc` is a free-list slice, no kernel, at page size 1), inserts
  `ids[:H] → slots` into the radix tree (`UnifiedRadixCache.insert`,
  `mem_cache/unified_cache/unified_radix_cache.py:618-640`) and locks the
  node. The admission's own `match_prefix` then finds an H-token hit, and
  the request is charged only `n_prefill + max_new` (`schedule_policy.py:1346-1372`).
  The mock lock is released right after admission locks the path
  (`_commit_prefill_admission`, `:1586-1607`), and on the abort paths
  (`scheduler.py:3418-3423`).
- **Gate.** Instantiate only if `available + evictable − reserve ≥ H`,
  with the reserve copied from the PrefillAdder's running-request offset.
  Otherwise the request waits as it would anyway. It never falls back to
  computing the prefix.
- **What stays in the measurement.** The prefix occupies KV from
  admission, as in the simulator's memory accounting. It is attended over
  by every chunk and decode. After the request finishes it becomes
  evictable. The request-to-token row is written at schedule time by the
  same Triton kernel as for any real cache hit.
- **What is excluded.** The hook's CPU time: alloc + insert + lock, one
  ~1 MB device-to-device clone of the indices, under 1 ms *(estimate)*.
  It is timed with `perf_counter_ns` and logged with `forward_ct`, so
  any iteration it touched can be flagged. Under the overlap scheduler
  this CPU work runs while the previous batch is on the GPU.
- **KV contents.** The pool is `torch.zeros` at start and reused slots
  hold stale finite values (`mem_cache/memory_pool.py:2544-2581`), so no
  NaN. Latency does not depend on KV values. Routing could, because
  hidden states differ from those on real context, so PF7 checks the
  per-rank expert load against fully real prompts.
- **Risks:**
  - a lock leak on an unlisted abort path (the tree sanity check catches
    locks held when idle);
  - a reserve that is too small causing retraction;
  - internal API drift (UnifiedRadixCache and TreeCore). The plugin pins
    v0.5.22.

The same plugin builds decode populations for the controlled cells (§6.2):
a request with a mock prefix of K − 1 tokens and 1 new token goes straight
to decode. **Populations therefore cost no prefill at all**, which is what
makes the controlled stage cheap.

For Qwen3.5 later, the tree gains a Mamba component. Insert then needs a
`mamba_value` (one slot from `mamba_allocator`), and each queued mock
holds an extra state slot (`unified_cache/components/mamba.py:192-231, 506-513`).

## 6. Experiments

### 6.1 Deployment (identical on P1 and P2)

```
python -m sglang.launch_server --model-path Qwen/Qwen3-30B-A3B-Instruct-2507 \
  --tp 4 --attn-dp-size 4 --ep 4 --moe-a2a-backend none \
  --attention-backend flashinfer \
  --chunked-prefill-size 2048 --enable-mixed-chunk \
  --max-running-requests 512 --max-total-tokens 524288 \
  --mem-fraction-static <PF4> --context-length 262144 \
  --enable-metrics --export-metrics-to-file --export-metrics-to-file-dir <run>/req \
  --skip-tokenizer-init
# env: SGLANG_ENABLE_METRICS_DEVICE_TIMER=1 SGLANG_ENABLE_METRICS_DP_ATTENTION=1
#      SGLANG_TORCH_PROFILER_DIR=<run>/traces  SGLANG_MOE_CONFIG_DIR=<tuned, D7>
```

The overlap scheduler stays on, radix cache on, round_robin load
balancing: the production defaults except the Sarathi budget (D2). One
engine load per platform serves every cell of §6.2 and every replay of
§6.3; there are no reloads. Flag spellings are from the source reading
and are read back by PF4.

### 6.2 Controlled injections: the proposed core (to decide together)

Notation: a population (N, K) = N decodes per rank, each with K tokens
of context, all built with mock prefixes. An injection (r, H, C) = one
request pinned to rank r with a mock prefix of H tokens and C new tokens,
with C ≤ 512 − N so that it runs as exactly one chunk. R repeats per
cell, separated by ≥ 10 pure decode steps. The whole stage is
**measured in minutes**: populations cost no prefill, and a cell is a
few iterations.

| Cell | Setup | Answers | Size |
|---|---|---|---|
| **D** decode law | populations (2, 64K), (8, 16K), (8, 48K), (32, 8K) on all ranks; 50 steps each | beta_decode (KV slope), the per-request term, the floor, MoE vs Σ tokens (8 … 128), decode-graph padding | 4 × 50 steps |
| **D-skew** | rank 0 at (8, 48K), ranks 1-3 at (8, 16K) | straggler cost of KV skew; H6 | 1 × 50 |
| **D-idle** | rank 0 at (8, 16K), ranks 1-3 empty | what an idle rank costs (IDLE batches still join every collective; the simulator charges 0) | 1 × 50 |
| **I** one rank chunks | population (8, 16K) everywhere; injection (0, H, C), H ∈ {0, 32K, 128K} × C ∈ {128, 504} | alpha, beta on this model; T1-T5 on the decode ranks; graph mode and padding mode per iteration (H2) | 6 cells × R = 5 |
| **I-alone** | no population; injection (0, H, 504), H ∈ {0, 32K, 128K} | pure chunk cost; idle-rank coupling; no mixed batch | 3 × 5 |
| **S** all ranks chunk | population (8, 16K); injection (r, 32K, 504) on all 4 ranks in the same iteration | max vs sum (H4): does aligning prefills (the prefill delayer's premise) cost max or sum? | 1 × 5 |
| **L** large chunk *(optional)* | a second load at `--chunked-prefill-size 16384` (4096 per rank); population (8, 16K); injection (0, H, C), H ∈ {0, 128K} × C ∈ {2040, 4088} | the C² term and Sarathi vs large chunks; needed only if the simulator's chunk-size policies are in scope | 1 extra load, 4 × 3 |
| **Prof** | torch profiler on D (8, 16K), I (128K, 504), I-alone (128K, 504), S: ~10 iterations each | per-layer attribution (§7.2) | 4 windows |

All cells run on both platforms. KV check *(estimate)*: the largest
per-rank footprints are D-skew's 384K (rank 0) and I's 128K + 128K =
256K, under the 512K cap; each cell's population is drained before the
next. In S, the four requests are sent together, and each repeat is
labelled from the iteration where its chunks actually ran (step log),
not from the send time. In L, chunks above 2048 per rank exceed the
prefill graph's clamp and always run eager, a confound to report.

### 6.3 Replay of agent_70k

**Workload.** The request list is generated by thunderagent-replay's own
`RequestGenerator` with a fixed seed and the agent_70k distributions,
written to JSONL (arrival, prefix, n_prefill, n_decode) together with the
simulator commit. The client and the simulator read the same list.

Caps applied identically to both (D4): prefix `hi=200000` (clips ~1.5 %),
n_decode `hi=8192` (clips ~2.4 %). Without the cap, a single 65K-token
decode would keep a run alive for ~40 min.

**Client.** An open-loop asyncio client:
- sends each request at its arrival time to `/generate`, with `input_ids`
  (random distinct prefix ids + new tokens), the `kv_hints` mock prefix,
  `max_new_tokens = n_decode`, `ignore_eos`, greedy sampling and
  streaming;
- does not pin ranks: the DP controller routes, round_robin as in the
  simulator;
- records each token's arrival time (TTFT, every TBT gap) and the
  server-side meta_info.

New tokens are real text sliced from a tokenized corpus, distinct per
request (D10).

**Measured window.** As in the simulator, the first and last 10 % of
arrivals are excluded. **The run stops as soon as every measured request
has completed**; requests still in flight keep the load realistic until
then. Each run starts after a fresh-load warm-up (a few requests, not
measured), and the radix cache is flushed between runs.

**Runs per platform** (D5):
- Sarathi + round_robin at two rates: **nominal ≈ 60 %** and **high ≈ 85 %**
  of the capacity the calibrated simulator predicts.
- 300-400 requests each, ~15-20 min each *(estimate: capacity ~4.8e-4
  req/ms from ~6 resident requests per rank and a ~50 s mean service time)*.
- The rates are chosen on the pod: run the controlled stage, fit costs
  (CPU, a minute), run the simulator (CPU, a minute), then pick the rates.
- Optional, nominal rate only: `total_tokens` load balancing (the
  simulator's least-loaded result was its largest single effect), and the
  prefill delayer.

**Sampled traces during the replay.** A profiler window of ~30
iterations every ~2 min, flagged in the step log. This gives the
real-system counterpart of the simulator's waste and dp_util at a few
percent overhead. Latency percentiles are reported with and without the
flagged iterations.

### 6.4 Pod time *(estimate, per platform)*

| Step | Time |
|---|---|
| boot, bootstrap, weights from the volume (61 GB, first time ~10 min) | 20 min |
| PF1-PF8 incl. nccl-tests | 15 min |
| MoE Triton tuning, E=32 N=768, one GPU per batch-size slice (D7) | 20-30 min |
| engine load + graph capture | 5 min |
| controlled cells D, I, S + Prof | 15 min |
| fit + simulate + choose rates (CPU) | 10 min |
| 2 replay runs | 35-40 min |
| copy back | 10 min |
| **total** | **~2.5 h of a 4-GPU pod** (+ ~30 min for L, + ~20 min per optional replay) |

Both platforms: ~5 pod-hours, about 20 GPU-hours. A 1-GPU bring-up pod
before P1 (D8, ~1 h) catches plugin and client bugs before the 4-GPU
meter runs.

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
- a profiled flag.

Rows join across ranks on `forward_ct`. The iteration latency is the
cluster's launch-to-launch period; per rank, own work vs waiting comes
from the traces. Client-side TBT is the user-visible per-token latency.

### 7.2 Per-layer attribution from traces

Kernel classes for Qwen3-MoE on SGLang, finalised by the PF6 census:

| Group | Kernels |
|---|---|
| Attention | flashinfer prefill/decode/ragged kernels, KV-cache store, RoPE, QK-norm |
| Attention projections | qkv and o GEMMs |
| MoE compute | router GEMM, top-k, align/sort, `fused_moe_kernel` ×2, act_and_mul, moe_sum_reduce |
| MoE communication | NCCL AllReduce (SUM_LEN gather), AllGather (MAX_LEN), Reduce (reduce_scatterv); custom all-reduce on P2 |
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

## 8. Hypotheses

- **H1 attention imbalance dominates.** In iterations where one rank
  chunks over a long prefix, decode ranks wait for its attention: ~110-140
  ms per 504-token chunk at H = 70K against ~35 ms decode steps
  *(estimate)*. TBT p99 on every rank ≈ the slowest chunk iteration.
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
- **H5 the simulator's law needs coupling terms.** `floor_prefill`
  applies to every worker of a chunk iteration, not only the chunk's;
  idle workers are not free; mixed-batch attention is not additive.
  D-idle, I and I-alone test each.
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
  (D7); log which file the engine loads.
- **PF4 boot readback:** attn-dp/ep/tp sizes, a2a backend, attention
  backend, KV pool per rank (`KV Cache is allocated … #tokens`), max
  running requests per rank, capture sizes, the mem fraction that gives
  512K, memory left over.
- **PF5 routing and plugins:** a pinned request lands on its rank; both
  plugins loaded on all 4 schedulers; the mock prefix gives
  `cached_tokens = H` in meta_info and no extend of H.
- **PF6 kernel census:** one profiled window holding decode-only, mixed,
  chunk-alone and idle steps; every kernel classified (§7.2), zero
  unclassified.
- **PF7 routing realism:** per-rank expert load (tokens after dispatch)
  for fully real prompts vs mock prefix + real new tokens, at the same
  batch shape. If they differ materially, fall back to filling mock slots
  from a real KV block.
- **PF8 clock alignment:** the ends of one collective agree across ranks
  within ~20 µs.

## 10. Repository layout and build order (dev box first, offline tests)

```
~/interference-validation/
  PLAN.md
  ivsg/            pip package; entry point sglang.srt.plugins
    mock_prefix.py   §5
    steplog.py       §7.1
  client/
    requests.py      thunderagent RequestGenerator → JSONL (seed, caps, simulator commit)
    replay.py        §6.3 open-loop client
    inject.py        §6.2 populations and injections
  pod/
    bootstrap.sh     on the stock image: sshd, pip install ivsg, nccl-tests, env pins
    stages.sh        pf / tune / controlled / prof / replay, tmux + EXIT lines
  analysis/
    join.py          cross-rank iteration table
    traces.py        kernel classes, layer split, collective wait/xfer
    fit.py           cost file for the simulator
    compare.py       simulator on the same request list vs the replay
  tests/           CPU-only tests: client timing, join, trace classes, fit, plugin bookkeeping with fakes
```

- **B1** `client/requests.py` + `compare.py` skeleton: generate the list,
  run the simulator on it.
- **B2** `ivsg.mock_prefix` + unit tests of the gate and lock bookkeeping
  against fakes.
- **B3** `ivsg.steplog`.
- **B4** `client/inject.py`, `client/replay.py`.
- **B5** `analysis/` + tests on synthetic traces and logs.
- **B6** `pod/`; first run on the 1-GPU bring-up pod (dp = 1).
- **B7** P1, then P2.

The local RTX 4060 (driver 560) cannot run the CUDA 13.0 image, so the
first engine contact is the bring-up pod.

## 11. Open decisions

- **D1 controlled cells:** which rows of §6.2 to keep. The proposal keeps
  D, D-skew, D-idle, I, I-alone, S, Prof, and leaves L optional.
- **D2 one configuration for everything:** overlap scheduler on, radix
  cache on, round_robin. These are production defaults; the prefill
  delayer needs overlap, and overlap hides the hook's CPU time.
  Attribution uses device timers and traces (recommended).
- **D3 when a mock prefix appears:** at admission, just in time
  (recommended, matches the simulator's memory accounting), vs at
  arrival as an evictable cache entry (closer to a real returning
  session, but queued prefixes then compete for KV).
- **D4 workload caps:** prefix ≤ 200K and n_decode ≤ 8192, applied to
  both the simulator and the replay; stop at the last measured
  completion (recommended).
- **D5 replays:** 2 rates × Sarathi + round_robin per platform; optional
  total_tokens and prefill-delayer runs at nominal.
- **D6 KV pool:** 512K tokens per rank on both platforms (fallback 384K).
- **D7 MoE config:** tune `E=32,N=768` at pod start on each platform
  (recommended: neither has one, and the default config would inflate
  MoE time), vs untuned.
- **D8 bring-up:** a 1-GPU pod first (recommended).
- **D9 P2 EP backend:** `none` on both for parity (recommended); DeepEP on
  A100 is possible in principle (no arch check in SGLang, but
  `deepep_mode=normal` disables CUDA graphs) and would be a separate arm.
- **D10 token content:** real-text new tokens + random distinct prefix
  ids, gated by PF7 (recommended), vs all random.
- **D11 images:** the stock `lmsysorg/sglang:v0.5.22` (CUDA 13.0, amd64
  digest `sha256:5fc09edb6a0bb1d5b6992b543723c66d08f86d7a507e951e87e0d05db4ac766e`)
  plus a bootstrap from the volume (recommended: no image to build), vs a
  thin custom image.
