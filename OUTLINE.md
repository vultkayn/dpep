# B0: code outline, for review before any implementation

> **Status 2026-10-19: approved by the user, with the config values
> documented. Implementation goes to a new session (see Handoff, at the
> end).** SGLang facts are from `~/sglang-v0.5.22` (paths under
> `python/sglang/srt/`), simulator facts from thunderagent-replay at
> 34c1868.

Step B0 of PLAN §10.3. Nothing below is written yet. The guidelines of
PLAN §10.1 apply to every line. Line counts are estimates, and tests are
excluded from them.

Three facts shape the whole outline:
- **One request list, two consumers.** thunderagent-replay's
  `RequestGenerator` is deterministic given its distribution strings,
  request count, rate and seed. The client draws the list by calling it,
  and the simulator regenerates the identical list from the same
  arguments. No request-file input is needed in the simulator.
- **One trace schema.** Real runs are written in the simulator's trace
  JSON (`Trace.write`), with the planned arrival times, so `visualize.py`
  draws real and simulated runs of one request list in the same group.
- **One source of parameters.** Every number lives in `configs/` and is
  copied into each run directory (PLAN §10.1).

## Size

| Path | Purpose | Plan § | Lines |
|---|---|---|---|
| `ivsg/__init__.py` | plugin entry point: registers the hooks | 4 | 20 (B2: 23) |
| `ivsg/mock_prefix.py` | KV prefixes without compute, at admission | 5 | 110 (B2: 118, B3: 97) |
| `ivsg/admission_gate.py` | an attempt's injections held, then admitted in one walk (cell S) | 6.2 | 2026-10-21: 62, 30 of code |
| `ivsg/rank_log.py` *(B3)* | the per-rank JSONL logs, moved out of `mock_prefix.py`; the DP controller's (B5) | 5, 7.1 | B3: 32, B5: 53 |
| `ivsg/steplog.py` | one row per rank and iteration, device time, delayer decisions | 7.1 | 150 (B3: 194, 98 of code) |
| `ivsg/dispatch_log.py` | every load-balancer pick, in the DP controller | 7.4 | 40 (B5: 51, 22 of code) |
| `client/requests.py` | the request list, from thunderagent-replay's generator | 6.3 | 50 (B1: 121, B4: 147) |
| `client/engine.py` | launch command from configs, start, readback, profile, abort, stop | 6.1, PF4 | 110 (B4 part: 65, 24 of code; B6: 170, 89 of code) |
| `client/inject.py` | populations and injections of the controlled cells | 6.2 | 150 (B4: 359, 222 of code; B6: 395, 240 of code) |
| `client/replay.py` | open-loop replay and closed-loop ceiling probe | 6.3 | 150 (B4: 176, 92 of code) |
| `client/preflight.py` | PF1, PF2 and PF4-PF8 checks | 9 | 100 (B6: 252, 171 of code) |
| `client/run_stages.py` | the ordered stages of one platform, resumable; the replay's chunk-triggered windows (B6, 2026-10-21) | 6.1, 6.4 | 100 (B6: 390, 269 of code) |
| `client/moe_scan.py` | the MoE staircase: one rank's expert compute over Σ, one GPU | 6.5 | 50 (B6: 91, 61 of code) |
| `client/moe_tuning.py` | PF3's search space: the platform's grid less the configs that overflow shared memory | 9 | 2026-10-21: 48, 27 of code |
| `analysis/join.py` | step log rows → one row per cluster iteration | 7.1 | 60 (B5: 86, 52 of code) |
| `analysis/traces.py` | kernel classes, worker cost, MoE phase, wait and transfer | 6.5, 7.2 | 200 (B5: 174, 98 of code) |
| `analysis/fit.py` | the simulator's constants, residuals, hold-outs, transfer law, MoE law from the scan | 6.5 | 160 (B5: 289, 177 of code; 2026-10-21: 319) |
| `analysis/ceiling.py` | measured ceiling and replay rates | 6.3 | 40 (B5: 49, 22 of code) |
| `analysis/compare.py` | simulator runs and real metrics, side by side (C3) | 6.3 | 110 (B5: 148, 82 of code) |
| `analysis/to_sim_trace.py` | real runs in the simulator's trace schema | 7.4 | 120 (B5: 138, 93 of code; B6: 173, 113 of code) |
| **Python** | | | **~1,720** |
| `pod/Dockerfile` | the image: SGLang by digest, ray, nccl-tests, the checkouts (2026-10-21) | 6.1 | 40 (52, 36 of code) |
| `pod/entrypoint.sh` | the image's command: bootstrap, stages, the pod held open (2026-10-21) | 6.1 | 15 (19, 13 of code) |
| `pod/bootstrap.sh` | every boot: the caches, sshd, the weights | 6.1 | 80 (B6: 88, 65 of code; 2026-10-21: 73, 52 of code) |
| `pod/deploy.sh` | dev box: build the image, move a running pod forward (2026-10-21) | 6.1 | 50 (61, 50 of code) |
| `pod/hardware_checks.sh` | PF1 topology, PF2 nccl-tests, PF3 MoE tuning | 9 | 60 (B6: 67, 52 of code) |
| `pod/stages.sh` | tmux wrapper around `run_stages`, EXIT lines | 6.4 | 40 (B6: 18, 12 of code) |
| **Shell** | | | **~180** |
| `configs/*.yaml` | 7 files, documented as below | | ~300 |
| thunderagent-replay | `sglang_total_tokens`, `steps.host` | 6.3, 7.4 | ~100 |

The Python total is ~10 % over PLAN §10.3's indicative 1,500. The two
largest files, `traces.py` and `inject.py`, are where a review would
look for cuts first.

*B6 (2026-10-20): `run_stages.py` and `preflight.py` grew well past their
estimates; their notes below say what the outline had not foreseen. The
Python of client/ and analysis/ is now 2,574 lines, 1,543 of code (ivsg/ not counted).*

## configs/

Seven YAML files. The code reads them and holds no other numbers. Every
value below is the one to write, and its comment gives its meaning, its
unit and where it comes from, so the files can be copied from here. A
comment that cites PLAN or a decision (D1-D14) marks a decided value;
*(estimate)* marks a value to revisit once measured.

**`engine.yaml`**: the software and the server, identical on both
platforms (PLAN §6.1).
```yaml
# Software (D11). PF4 refuses to run if the engine reports another version.
image: lmsysorg/sglang:v0.5.22
image_digest_amd64: sha256:5fc09edb6a0bb1d5b6992b543723c66d08f86d7a507e951e87e0d05db4ac766e
sglang_version: 0.5.22
sglang_commit: baa9befa381511cd4d56f83980951e5a45fffc6d   # tag v0.5.22, release/v0.5.22 branch

model_path: Qwen/Qwen3-30B-A3B-Instruct-2507
moe_layers: 48                       # B5: MoE layers of the model, one gather and one combine each per forward (§7.2)
random_token_id_range: [0, 151643]   # half-open; Qwen3's regular tokens, the specials start at 151643 (D10)
server_url: http://127.0.0.1:30000   # SGLang's default port
ready_timeout_s: 1800                # first boot: weight load + JIT compiles + graph capture (estimate)
profile_activities: [GPU]            # GPU kernels only; "GPU" maps to the CUDA activity, "CUDA" is ignored (PLAN §4)

server_flags:            # common to every load; keys are launch_server flags with underscores
  tp: 4                  # with attn_dp_size 4: attention TP 1 per rank (PLAN §4)
  attn_dp_size: 4        # DP attention over 4 ranks (user)
  ep: 4                  # 32 of the 128 experts per rank (user)
  moe_a2a_backend: none  # gather-based EP, no DeepEP, on both platforms (D9)
  attention_backend: flashinfer
  max_running_requests: 512        # global; 128 per rank, the simulator's max_batch_size (PLAN §4)
  context_length: 262144           # the model's maximum; prefix <= 200K + new tokens fits (D4)
  enable_dp_lm_head: true          # LM head on each rank's own tokens, worker work (D13)
  load_balance_method: total_tokens  # SGLang's default "auto" is round_robin (D2, D5)
  enable_metrics: true             # per-request timestamps in meta_info (PLAN §4)
  skip_tokenizer_init: true        # the client sends token ids

server_env:
  SGLANG_PLUGINS: ivsg                        # allow-list of plugin entry points
  SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS: "1"    # exact per-rank expert balance (D12)
  SGLANG_ENABLE_METRICS_DEVICE_TIMER: "1"     # GPU time per forward, read by the step log
  SGLANG_ENABLE_METRICS_DP_ATTENTION: "1"     # global_num_tokens and sync wait in the metrics

loads:   # flag overrides per engine load (PLAN §6.1); an absent flag keeps SGLang's default
  large_chunk:       # cell L and I-split-large
    chunked_prefill_size: 16384    # global, divided by attn_dp_size: 4096 per rank
    enable_mixed_chunk: true
    pin_kv_pool: false             # not a flag: keep SGLang's default pool (its reserve is ~27 GB here)
  sarathi:           # controlled cells, then the Sarathi replays
    chunked_prefill_size: 2048     # 512 per rank: the simulator's sarathi token_budget
    enable_mixed_chunk: true       # running decodes count against the chunk budget (the Sarathi rule)
  baseline: {}       # SGLang's default scheduling: 8192 -> 2048 per rank, prefill-only batches
  prefill_delayer:   # baseline + the delayer, with its defaults (30 delay passes, watermark and queue trigger off)
    enable_prefill_delayer: true
```
The code adds only per-run values:
- `SGLANG_TORCH_PROFILER_DIR` and `IVSG_LOG_DIR`, under the run directory
  (`--export-metrics-to-file` dropped 2026-10-21, PLAN §4), and `IVSG_GATE_DIR`,
  engine.yaml `admission_gate_dir`;
- the platform's `--max-total-tokens` and `--mem-fraction-static`,
  unless the load sets `pin_kv_pool: false`;
- `SGLANG_MOE_CONFIG_DIR`, pointing at the platform's cache.

**`platform_rtx6000.yaml`**, and **`platform_a100.yaml`** with the values
in the right-hand comments: only what differs per platform.
```yaml
name: rtx6000                   # a100
gpu: RTX PRO 6000 Blackwell     # A100-SXM4-80GB; PF1 checks the SKU
gpu_count: 4
interconnect: pcie              # nvlink; PF1 checks the topology matches
cache_dir: /opt/cache/sm_120         # /opt/cache/sm_80; every JIT cache, on container disk (PLAN §6.1)
kv_pool_tokens: 688128          # 524288; KV tokens per rank: 672K / 512K, shared by the three replay loads (D6, PLAN §3)
mem_fraction_static: null       # written by PF4: the fraction that holds kv_pool_tokens
replay_rates: [nominal, high]   # [nominal]; names from replay.yaml rate_fractions (D5)
probe_requests_in_system: 64    # 48; about twice what the pool holds: ~8 (~6) resident per rank x 4 ranks x 2 (PLAN §6.3, estimate)
```

**`cells.yaml`**: the eight cells of PLAN §6.2, 27 configurations,
complete. A population maps a rank (or `all`) to `[decodes,
context_tokens]`: each decode is a request with a mock prefix of
`context_tokens − 1` tokens and 1 new token, so it starts decoding at
once. An injection is `[rank, history_tokens, chunk_tokens]`: one
request with a mock prefix of `history_tokens` and `chunk_tokens` new
tokens, `max_new_tokens` 1. Every injection fits one chunk:
`chunk_tokens <= per-rank budget − decodes on that rank`, i.e. 504 =
512 − 8 on `sarathi` and 4088 = 4096 − 8 on `large_chunk`.
```yaml
decode_steps_between_injections: 10   # pure decode steps between injections; they double as baselines (PLAN §6.2)
population_settle_steps: 10           # steps discarded after a population is admitted
profiled_window_iterations: 12        # traced iterations around each profiled injection (PLAN §6.2)
population_max_new_tokens: 1024       # outlasts any configuration (<= ~120 iterations); the population is aborted
                                      # at the end. SGLang reserves it per running request, so keep it modest.
cells:
  - name: D                 # decode law: N and the KV sum vary independently (PLAN §6.5)
    load: sarathi
    plain_steps: 50         # decode-only cells count steps, not repeats
    profiled_steps: 20
    configs:
      - population: {all: [2, 65536]}
      - population: {all: [8, 16384]}
      - population: {all: [8, 49152]}
      - population: {all: [32, 8192]}
  - name: D-skew            # hold-out: the max law under KV skew (H6)
    load: sarathi
    plain_steps: 50
    profiled_steps: 20
    configs:
      - population: {0: [8, 49152], 1: [8, 16384], 2: [8, 16384], 3: [8, 16384]}
  - name: D-idle            # the cost of an empty rank, which the simulator charges 0
    load: sarathi
    plain_steps: 50
    profiled_steps: 20
    configs:
      - population: {0: [8, 16384]}
  - name: I                 # one rank chunks: latency_prefill, gamma, alpha, beta; coupling (H2, H5)
    load: sarathi
    plain_repeats: 5        # injection cells count repeats
    profiled_repeats: 2
    configs:
      - {population: {all: [8, 16384]}, injections: [[0, 0, 16]]}
      - {population: {all: [8, 16384]}, injections: [[0, 0, 128]]}
      - {population: {all: [8, 16384]}, injections: [[0, 0, 256]]}
      - {population: {all: [8, 16384]}, injections: [[0, 0, 504]]}
      - {population: {all: [8, 16384]}, injections: [[0, 32768, 128]]}
      - {population: {all: [8, 16384]}, injections: [[0, 32768, 504]]}
      - {population: {all: [8, 16384]}, injections: [[0, 131072, 128]]}
      - {population: {all: [8, 16384]}, injections: [[0, 131072, 504]]}
  - name: I-alone           # a chunk with no decodes anywhere; eager by construction (PLAN §4)
    load: sarathi
    plain_repeats: 5
    profiled_repeats: 2
    configs:
      - {population: {}, injections: [[0, 0, 504]]}
      - {population: {}, injections: [[0, 32768, 504]]}
      - {population: {}, injections: [[0, 131072, 504]]}
  - name: S                 # hold-out: every rank chunks in the same iteration, max vs sum (H4)
    load: sarathi
    plain_repeats: 5
    profiled_repeats: 2
    configs:
      - population: {all: [8, 16384]}
        injections: [[0, 32768, 504], [1, 32768, 504], [2, 32768, 504], [3, 32768, 504]]
  - name: I-split           # hold-out: a prefill-only rank next to decoding ranks
    load: sarathi
    plain_repeats: 5
    profiled_repeats: 2
    configs:
      - {population: {1: [8, 16384], 2: [8, 16384], 3: [8, 16384]}, injections: [[0, 131072, 504]]}
  - name: L                 # large chunks, mandatory: alpha from the C^2 term (user; PLAN §6.5)
    load: large_chunk
    plain_repeats: 3
    profiled_repeats: 1
    configs:
      - {population: {all: [8, 16384]}, injections: [[0, 0, 1024]]}
      - {population: {all: [8, 16384]}, injections: [[0, 0, 2040]]}
      - {population: {all: [8, 16384]}, injections: [[0, 0, 4088]]}
      - {population: {all: [8, 16384]}, injections: [[0, 131072, 1024]]}
      - {population: {all: [8, 16384]}, injections: [[0, 131072, 2040]]}
      - {population: {all: [8, 16384]}, injections: [[0, 131072, 4088]]}
  - name: I-split-large     # I-split at L's middle chunk size, the baseline's chunk iteration
    load: large_chunk
    plain_repeats: 5
    profiled_repeats: 2
    configs:
      - {population: {1: [8, 16384], 2: [8, 16384], 3: [8, 16384]}, injections: [[0, 0, 2040]]}
      - {population: {1: [8, 16384], 2: [8, 16384], 3: [8, 16384]}, injections: [[0, 131072, 2040]]}
```

**`replay.yaml`**: workload, policies, rates and probe (PLAN §6.3).
```yaml
workload:   # thunderagent-replay distribution strings (tokens), from workloads/agent_70k.yaml with the D4 caps
  prefill_dist: lognormal:mu=7.42,sigma=1.07                  # n_prefill, the new tokens
  decode_dist: loglognormal:mu=1.854,sigma=0.174,hi=8192      # n_decode; the file's hi=65536 capped at 8192 (D4)
  prefix_dist: lognormal:mu=11.156,sigma=0.483,hi=200000      # the cached prefix, made a mock prefix; capped (D4)
  decode_estimate: oracle   # the true n_decode: SGLang reserves an ignore_eos request's true remaining output, <= 4,096 (D15)
requests_per_run: 300       # 300-400 (D5); 300 keeps a run near 15-20 min at the nominal rate (PLAN §6.4, estimate)
seed: 42                    # arrivals and lengths; the simulator's default seed
warmup_fraction: 0.1        # first 10 % of arrivals, by count, not measured (as the simulator)
cooldown_fraction: 0.1      # last 10 %
rate_fractions: {nominal: 0.60, high: 0.85}   # of the lowest measured ceiling (D5)

ceiling_probe:              # closed loop on each policy's load, before any replay (D5, PLAN §6.3)
  seed: 43                  # its own request draw
  warmup_s: 180             # skipped: early completions are the short requests (estimate)
  window_s: 300             # ~150 completions at ~0.5 req/s (estimate)
  batch_count: 10           # batch means over the window: 30-s batches
  confidence: 0.90          # rates use the lower end of this interval

simulated_ceiling_rate_per_ms: 2.0e-3   # about 4x the estimated ceiling (~5e-4 req/ms), so the run saturates
simulated_ceiling_requests: 1000
simulator_load_balancer: sglang_total_tokens   # SGLang's rule (PLAN §6.3)
simulator_reference_load_balancer: total_tokens  # also run: the simulator's idealized rule, to show the difference

policies:   # engine load and simulator counterpart (PLAN §6.3 table)
  baseline:
    load: baseline
    simulator_args: [--policy, default, --chunk-sizes, "2048", --max-num-batched-tokens, "2048",
                     --no-local-mixed, --global-mixed, --prefill-priority,
                     --max-batch-size, "128", --no-preemption]
  prefill_delayer:
    load: prefill_delayer
    simulator_args: [--policy, prefill-delayer, --chunk-sizes, "2048", --max-num-batched-tokens, "2048",
                     --no-local-mixed, --global-mixed, --prefill-priority,
                     --max-batch-size, "128", --no-preemption,
                     --max-delay-passes, "30", --token-usage-low-watermark, "0", --queue-min-ratio, "0"]
  sarathi:
    load: sarathi
    simulator_args: [--policy, sarathi, --token-budget, "512", --max-batch-size, "128",
                     --reserve-decode]   # admission reserves the final KV, as SGLang (D15)
```
`compare.py` adds the rest of each simulator command from other
values: the workload arguments of `client/requests.py`, `--workers 4`,
`--memory-capacity <kv_pool_tokens>`, `--warmup`, `--cooldown`, `--lb`,
and `--config <fitted cost file>`. The default policy's `max_tokens`
(65536 per iteration) is left at its default: it never binds, since 4
ranks × 2048 = 8192.

*B6 config changes: cells.yaml `engine_wait_timeout_s` (was `step_log_timeout_s`) and
`injection_attempts`; engine.yaml `tp_size`/`ep_size` (exact option names), `SGLANG_EXPOSE_OWN_ENV_VARS`,
`server_poll_s`, `stop_timeout_s`; platform files `moe_config_dir`, `server_flags`, `stages_file`,
`cells_file`, `moe_tuning_batch_sizes` (the defaults plus 6144 and 8192), `requests_per_run` (moved from
replay.yaml); replay.yaml `sampled_windows`, `ceiling_probe.requests`; preflight.yaml
`link_law_collectives`, `positional_kernel_patterns`, `routing_check`, `census_cells`, `peak_memory`
(`moe_tokens_per_rank_tolerance` dropped); stages.yaml runs `census` on large_chunk too, before its
cells; new files `pod.yaml`, and the bring-up's `platform_bringup.yaml`, `cells_bringup.yaml`,
`stages_bringup.yaml` (D8 revised).*

**`stages.yaml`**: the run order of PLAN §6.1, 2 → 1 → 3 → 4 → 3 → 1, after a readback of loads 3
and 4 (2026-10-21).
`run_stages` starts the stage's load (none for the first), runs its
steps in order, then stops it. A step that finished leaves a marker, so
a rerun resumes after the last one.
```yaml
- {load: null,            steps: [hardware_checks]}
- {load: baseline,        steps: [readback]}
- {load: prefill_delayer, steps: [readback]}
- {load: large_chunk,     steps: [readback, cells]}
- {load: sarathi,         steps: [readback, routing_check, census, cells, overhead_check, peak_memory,
                                  fit, ceiling_probe]}
- {load: baseline,        steps: [readback, peak_memory, ceiling_probe]}
- {load: prefill_delayer, steps: [readback, ceiling_probe, choose_rates, replays]}
- {load: baseline,        steps: [readback, replays]}
- {load: sarathi,         steps: [readback, replays]}
```
The steps:
- `hardware_checks`: PF1 topology, PF2 nccl-tests, PF3 MoE tuning,
  then the MoE staircase scan (`pod/hardware_checks.sh`,
  `client/moe_scan.py`).
- `readback`: PF4, the engine's realised settings against the configs.
- `routing_check`: PF5, routing, plugins and mock prefixes.
- `census`: one profiled window with decode-only, mixed, chunk-alone and
  idle steps, for PF6 (every kernel classified) and PF8 (clocks).
- `cells`: every cell of `cells.yaml` whose `load` is the stage's.
- `overhead_check`: PF7, on the D cells just run.
- `peak_memory`: PF4's memory check at the load's worst iterations (the S
  cell and full decode batches on `sarathi`; 2048-token chunks on all
  ranks on `baseline`). On failure, the stage stops and proposes the pool
  32K lower; after the platform file is edited, a rerun resumes.
- `fit`: the cost fit and the three simulated ceilings, started on the
  CPU while the GPUs run the probes.
- `ceiling_probe`: the policy of this load, closed loop.
- `choose_rates`: waits for the three probes and `fit`, then writes the
  rates.
- `replays`: every policy of `replay.yaml` on this load, at the
  platform's `replay_rates`.

**`preflight.yaml`**: the gates' thresholds (PLAN §9), and the MoE
staircase scan run after PF3 (§6.5, D16).
```yaml
link_law_tokens: [1, 4, 16, 64, 256, 1024, 4096, 16384]  # PF2 message sizes, x 4 KiB per token (hidden 2048, bf16)
min_free_gib_at_peak: 2            # PF4: free GPU memory required at the worst iterations
pool_step_tokens: 32768            # PF4: how much lower the proposed pool is on failure
max_unclassified_kernels: 0        # PF6
moe_tokens_per_rank_tolerance: 1   # PF7: per-rank MoE token counts differ by at most one slot
traced_vs_plain_tolerance: 0.03    # PF7: traced and plain step times on the D cells; decides D14
clock_skew_tolerance_us: 20        # PF8: one collective's end across ranks

moe_scan:   # after PF3's tuning, on one GPU: the staircase of the MoE expert compute (PLAN §6.5, D16)
  iteration_tokens_range: [16, 8720, 16]   # Σ, all ranks' tokens in one iteration: start, stop (exclusive), step.
                                           # Up to the baseline's largest iteration, 4 x (2048 chunk + 128 decodes)
                                           # = 8,704; a stair is 16 x BLOCK_SIZE_M >= 256 tokens: >= 16 points each
  repeats: 20                              # timed runs per point, the median kept (estimate)
  staircase_width_candidates: [16, 2064, 16]  # the widths the fit tries (tokens): start, stop (exclusive), step
```

**`kernel_classes.yaml`**: the groups of PLAN §7.2, each with
kernel-name regexes; the first matching group wins.
```yaml
attention:            [flashinfer, BatchPrefill, BatchDecode, set_kv_buffer, rotary, qk_norm]
moe_compute:          [fused_moe_kernel, topk, moe_align, act_and_mul, moe_sum_reduce, round_robin]
moe_communication:    [ncclDevKernel_AllReduce, ncclDevKernel_AllGather, ncclDevKernel_ReduceScatter,
                       ncclDevKernel_Reduce, cross_device_reduce]
other:                [rmsnorm, embedding, sampling, argmax]
```
*B5 split `moe_communication` into `moe_gather` (AllReduce, AllGather, cross_device_reduce) and
`moe_combine` (Reduce, ReduceScatter), listed first: the two delimit the layers and the forwards.*
These are starting patterns: the PF6 census on the pod lists every
kernel name and fixes them before any measurement. GEMMs cannot be told
apart by name, so `traces.py` classes them by position in the layer:
before the MoE gather they are attention projections, and right after
it the router, which counts as MoE compute: it runs on the gathered
tokens (PLAN §4).

## ivsg/: the SGLang plugins

Installed editable into the image's Python by `pod/Dockerfile`. The package
declares `[project.entry-points."sglang.srt.plugins"] ivsg =
"ivsg:register_hooks"`, and `server_env` sets `SGLANG_PLUGINS: ivsg`.
Every log is JSONL under `IVSG_LOG_DIR`, the engine load's log
directory, which `client/engine.py` sets. Times are host monotonic
nanoseconds, shared by all ranks.

How SGLang runs a plugin (`plugins/__init__.py:124-141`,
`plugins/hook_registry.py:83-143, 350-394`):
- the entry point is a zero-argument function, called once in every
  SGLang process, before any rank is known;
- hooks are registered with `HookRegistry.register("<dotted path>",
  hook, HookType.X)`. An AROUND hook is called as `hook(original, self,
  *args)` and an AFTER hook as `hook(result, self, *args)`;
- a hook that fails to apply is only logged. Each module therefore
  writes one `hooks` record on its first call, and PF5 checks that every
  rank wrote them.

**`__init__.py`** (PLAN §4)
```python
def register_hooks() -> None:
    """Entry point of the sglang.srt.plugins group: registers the hooks of
    mock_prefix, steplog and dispatch_log. Each hook acts only in the process
    whose code calls it (schedulers, or the DP controller)."""
```

**`mock_prefix.py`** (PLAN §5). Admission mode only. The later arrival
mode adds one hook that calls the same `instantiate_mock_prefix`.
*Implemented in B2 with one hook instead of three:* the prefix is
inserted unlocked, and `add_one_req`'s own pin and admission lock protect
it, so the two lock-release hooks of this outline are not needed (PLAN §5).
*B3 moved `write_log_record` to `ivsg/rank_log.py` as
`write_rank_log_record(log_name, hook_targets, record)`, shared with the step log.*
*Review fix (2026-10-20): a request SGLang aborted at validation keeps its kv_hints but has one input
token and `to_finish` set, and is queued all the same (`Req.set_finish_with_abort`,
`schedule_batch.py:2125-2142`); `around_add_one_req` gives it no mock prefix and calls `add_one_req`
unchanged. Instantiating its prefix failed the prefix assert and killed the scheduler.*
```python
def mock_prefix_tokens(req: Req) -> int:
    """H from the request's kv_hints action "mock_prefix", 0 if it has none."""

def instantiate_mock_prefix(req: Req, adder: PrefillAdder, prefix_tokens: int) -> bool:
    """If adder.rem_total_tokens >= H: allocate H KV slots (alloc_token_slots,
    which evicts if needed), insert origin_input_ids[:H] into the radix tree,
    unlocked, and re-match the request. Returns whether the prefix now exists."""

def around_add_one_req(add_one_req, adder: PrefillAdder, req: Req,
                       has_chunked_req: bool, truncation_align_size: int | None) -> AddReqResult:
    """AROUND PrefillAdder.add_one_req: instantiate the prefix if the tree does
    not hold it, then admit as usual. If it cannot exist yet, return NO_TOKEN
    without admitting the request, so the prefix is never computed."""
```
Log `mock_prefix/rank<r>.jsonl`: a `hooks` record, then rid,
prefix_tokens, start_ns, end_ns, outcome (`instantiated` or
`turned_away`).

**`steplog.py`** (PLAN §7.1). Under the overlap scheduler a batch's
result is processed after the next batch has launched, so rows are keyed
by `batch.forward_iter` and opened at launch, closed at result.
*Implemented in B3 with these changes, all checked in the pinned source:*
- *three AFTER hooks, one per runner (`after_decode_graph_execute`,
  `after_prefill_graph_execute`, `after_eager_execute`), instead of the
  `after_runner_execute(graph_mode)` factory: each reads its padded size
  differently (decode graph `runner.bs`, prefill graph its capture
  bucket, eager the DP-padded `input_ids`);*
- *`chunks`, a list of `{rid, prefix_tokens, chunk_tokens}`, instead of
  `chunk_rid`, `chunk_prefix_tokens`, `chunk_tokens`: a baseline
  prefill-only batch (2048 tokens per rank) can hold several requests;*
- *three fields added: `waiting_tokens` (Σ `req.seqlen` of the waiting
  queue, so that `kv_tokens_in_use + waiting_tokens` is SGLang's
  `total_tokens` load, the trace's `workers.usage`), `device_time.category`
  (the timer's label, to check the in-order pairing offline) and
  `delayer_decision.prefillable` (SGLang's `input_estimation`, needed to
  map decisions onto the simulator's DECISIONS codes);*
- *the device-timer reporter is added on the first `run_batch`: the timer
  is installed after the CUDA graph capture, so no forward has used it;*
- *review fix (2026-10-20), the docstring only: `waiting_requests`, `waiting_tokens` and
  `kv_tokens_in_use`, read at the row's close, describe the start of forward_ct + 1 under the overlap
  loop, which schedules and launches it first (`scheduler.py:1992-2034`).*
```python
def around_run_batch(run_batch, scheduler: Scheduler, batch: ScheduleBatch,
                     pp_proxy_tensors=None):
    """AROUND Scheduler.run_batch: open the row of batch.forward_iter with the
    launch time, forward mode, local and per-rank token counts, decodes and
    their KV, and the chunk (rid, prefix and new tokens), read here because
    batch.copy() drops it."""

def after_runner_execute(graph_mode: str) -> Callable:
    """The AFTER hook for one of DecodeCudaGraphRunner.execute,
    PrefillCudaGraphRunner.execute and EagerRunner.execute: marks the open row
    with graph_mode (decode_graph, prefill_graph, eager), the DP padding mode
    and the padded token counts."""

def after_process_batch_result(result: None, scheduler: Scheduler,
                               batch: ScheduleBatch, batch_result) -> None:
    """AFTER Scheduler.process_batch_result: close and write the row of
    batch.forward_iter with the result time, waiting requests and KV tokens in
    use (full_num_used)."""

def report_device_time(t: float, category: str) -> None:
    """Reporter added to the device timer: the GPU time of the oldest forward
    still waiting for one. It arrives one forward late, so it is written as its
    own record."""

def after_negotiate_prefill(result, delayer, *args, **kwargs) -> None:
    """AFTER PrefillDelayer._negotiate_should_allow_prefill: the decision
    (allow, reason) for this rank's next launch."""
```
Log `steplog/rank<r>.jsonl`, one record per line, with a `record` key:
- `step`: rank, forward_ct, launch_ns, result_ns, forward_mode,
  graph_mode, padding_mode, local_tokens, tokens_per_rank, padded_tokens,
  decodes, decode_kv_tokens, chunks, waiting_requests, waiting_tokens,
  kv_tokens_in_use;
- `device_time`: forward_ct, gpu_ms, category;
- `delayer_decision`: time_ns, allow, reason, prefillable;
- `hooks`: the targets this process has wrapped.

`decodes` counts the decode rows even when DP attention runs them as a
1-token EXTEND (the decode→extend conversion, `dp_attn.py:729-764`).

**`dispatch_log.py`** (PLAN §7.4). `DPBudget.dispatch` runs only for
unpinned requests under `total_tokens`, which is every replay request.
```python
def around_dispatching_with_trace(dispatching, controller, req: Req,
                                  refresh_load_budget: bool = True):
    """AROUND DataParallelController.dispatching_with_trace: remember the
    request id for the pick below."""

def around_dpbudget_dispatch(dispatch, budget: DPBudget, method,
                             estimated_tokens: int = 0) -> int | None:
    """AROUND DPBudget.dispatch: write every rank's tokens and requests as the
    pick saw them, the tokens it adds and the winner."""
```
Log `dispatch.jsonl`: rid, time_ns, tokens_per_rank, requests_per_rank,
estimated_tokens, winner.

*Implemented after B5 (2026-10-20) with one hook instead of two, checked in the pinned source: AROUND
`DataParallelController.total_tokens_scheduler(self, req)` (`data_parallel_controller.py:840-847`) reads the
budget's counts before the pick, routes, and takes as winner the rank whose request count
`DPBudget.dispatch` raised (`:138`); a pinned request (`maybe_external_dp_rank_routing`, `:787-800`) changes
no count and is not logged. The hook is applied before the controller binds its dispatch method
(`load_plugins` at `:882`, binding at `:180`). `req` is a `TokenizedGenerateReqInput` (`:376`), whose `rid` is
the client's; estimated_tokens is its `len(input_ids)` (`:843`). The log, `<IVSG_LOG_DIR>/dispatch.jsonl`,
starts with a hooks record (no rank) and holds `pick` records; `ivsg/rank_log.py` gained
`write_controller_log_record` for it, sharing `open_log` and `append_record` with the per-rank writer.
Test: `tests/test_dispatch_log.py`, against a fake controller that routes as SGLang's.*

## client/

Runs on the pod, next to the engine. Async HTTP to the server; every
function that writes takes the run directory.

**`requests.py`** (PLAN §6.3). *B4 added `generate_request_body` (the encoded /generate body, shared by
inject and replay) and `measured_request_indices` (the simulator's measured slice, checked against
System.metrics).* *Review fix (2026-10-20): `simulator_workload_args` writes `repr(float(rate_per_ms))`: a
numpy rate (`analysis/ceiling.py`'s) printed as `np.float64(...)`, which the simulator's argparse rejects.*
```python
def generate_request_list(workload: dict, n_requests: int, rate_per_ms: float,
                          seed: int) -> list[dict]:
    """Draw the replay's requests with thunderagent-replay's RequestGenerator.
    Each has the simulator's Request names: arrival_time (ms), prefix, n_prefill, n_decode (tokens)."""

def simulator_workload_args(workload: dict, n_requests: int, rate_per_ms: float,
                            seed: int) -> list[str]:
    """The simulator arguments that regenerate exactly this list."""

def write_request_list(path: Path, requests: list[dict], simulator_args: list[str],
                       simulator_commit: str) -> None:
    """JSONL: a provenance header line, then one request per line."""

def read_request_list(path: Path) -> tuple[list[dict], dict]:
    """The requests and the provenance header."""

def random_token_ids(request_index: int, n_tokens: int, token_id_range: tuple[int, int],
                     seed: int) -> list[int]:
    """Random ids whose first two encode the request index, so no two requests share a
    radix-tree prefix (D10)."""

def request_id(run_name: str, request_index: int) -> str:
    """Fixed-width id: SGLang aborts by rid prefix, so no id may prefix another."""

def mock_prefix_hints(rid: str, prefix_tokens: int) -> dict:
    """The kv_hints envelope carrying H as a "mock_prefix" action (kv_hints.py:16-40)."""
```

**`engine.py`** (PLAN §6.1, PF4). *B6 wrote the launch half as outlined, plus `pins_kv_pool` and
`running_group_members`: the stop reads the group's live processes from /proc, since a container's
init may never reap orphans and `killpg(group, 0)` passes zombies. Flags merge engine.yaml's, the
platform's `server_flags` (the bring-up's two ranks) and the load's; false drops a flag.* *B4 wrote only what the client calls: `flush_cache`,
`abort_all_requests`, `start_profile`, a new `stop_profile` (an idle engine's window), synchronous with
urllib, and the run directory's subdirectories (`request_metrics/`, `traces/`, `plugin_logs/` =
IVSG_LOG_DIR). The launch half comes with the pod stage, which also fixes the cache layout. Found in
the source: `with_stack` defaults to True unless sent False; a rank past `start_step` starts at its next
forward; the trace is written in the forward after the window; `/flush_cache` also empties the device
allocator cache (`scheduler.py:5363`).*
```python
def build_server_command(engine_config: dict, platform_config: dict, load_name: str,
                         run_dir: Path) -> tuple[list[str], dict[str, str]]:
    """launch_server argv and environment: common flags, the load's overrides, the
    platform's pool unless the load sets pin_kv_pool: false, and per-run paths."""

def start_server(command: list[str], environment: dict[str, str],
                 log_path: Path) -> subprocess.Popen: ...
def wait_until_ready(server_url: str, timeout_s: float) -> None:
    """Poll /ready. Never /health, which injects a request into the scheduler."""
def read_server_info(server_url: str) -> dict:
    """/server_info: resolved server arguments, KV pool, page size, per-rank states."""
def flush_cache(server_url: str, timeout_s: float) -> None:
    """Flush the radix cache once the engine is idle (it refuses while requests run)."""
def abort_all_requests(server_url: str) -> None:
    """End every request, such as a cell's decode population."""
def start_profile(server_url: str, output_dir: Path, start_forward_ct: int, num_steps: int,
                  activities: list[str], profile_id: str) -> None:
    """Kernel trace of num_steps iterations from the absolute start_forward_ct, on
    every rank, without stacks or shapes."""
def stop_server(process: subprocess.Popen, timeout_s: float) -> None: ...
```

**`inject.py`** (PLAN §6.2). *B6 closed the review's pod-time risks: `run_injections` replaces
`send_injections` and waits on the step log before the responses (a request never scheduled sends
none), both against `engine_wait_timeout_s` (was `step_log_timeout_s`); a repeat whose injections
straddle two iterations (cell S: a batch request cannot pin items to different ranks,
`io_struct.py:298, 1031`, and a paused engine holds requests at the tokenizer,
`tokenizer_manager.py:939`) is attempted again, up to `injection_attempts`, every attempt recorded;
`check_requests` fails on a population request prefilled twice (a retraction) or a failed injection,
and every response must report `num_retractions` 0; `run_cells` takes its cells and records file
(PF4's peak cell and PF6's census reuse it) and refuses an existing records file.*
*Implemented in B4 with these changes, all checked in the pinned source:*
- *`StepLogFollower`, a class, replaces `wait_for_iterations(run_dir, n)`: the read positions persist
  between waits. It keeps each rank's latest step row, each request's chunks, and the running
  population, whose requests every wait checks: a population that ended early would idle the engine
  and stall each wait until `step_log_timeout_s`;*
- *request indices run over the whole load, and `run_cells` flushes once, at the start: no flush
  between configurations, since a flush empties the allocator cache and would weigh on the next eager
  forward (an I-alone chunk). The load's first cell must have a population, whose discarded admission
  absorbs that cost;*
- *an injection is over once its chunk rows reach H + C; the overlap scheduler drops a finished
  `max_new_tokens 1` request without a decode (`scheduler.py:1977, 4320-4340`), so an idle engine is
  idle from there. Checked: one chunk of (H, C), inside its window;*
- *windows: on a decoding engine, `profile_lead_iterations` past the logged latest, checked against the
  late start of a rank already there; on an idle engine (I-alone), a trace started at once and stopped
  after the chunk, holding that forward only;*
- *the population wait needs every population request's chunk row as well: the previous
  configuration's last rows can show the same decodes;*
- *`run_cells(engine_config, cells_config, load_name, run_dir)` and the others take what they read
  from engine.yaml; `start_population` returns the tasks by rid; `send_injections` sends a list
  together (cell S), bodies encoded first;*
- *records: `<run_dir>/cells.jsonl` with `injection`, `profile_window` and `config` records (module
  docstring); configs: cells.yaml `token_id_seed`, `profile_lead_iterations`, `step_log_poll_s`,
  `step_log_timeout_s`, engine.yaml `flush_timeout_s`.*
```python
async def start_population(server_url: str, population: dict[int, tuple[int, int]],
                           max_new_tokens: int, token_id_range: tuple[int, int]) -> list[str]:
    """Start each rank's decodes: a mock prefix of context − 1 tokens and 1 new token,
    pinned to the rank. Returns their request ids."""

async def send_injection(server_url: str, rank: int, history_tokens: int, chunk_tokens: int,
                         token_id_range: tuple[int, int]) -> dict:
    """One pinned request: a mock prefix of history_tokens, chunk_tokens new tokens,
    max_new_tokens 1. Returns its client timestamps and meta_info."""

async def wait_for_iterations(run_dir: Path, n_iterations: int) -> int:
    """Block until the step log shows n_iterations more on every rank; returns the last forward_ct."""

async def run_cell_config(server_url: str, cell: dict, config: dict, cells_config: dict,
                          run_dir: Path) -> None:
    """Population, settle steps, plain repeats, profiled repeats (each profile window
    starts at an absolute forward_ct read from the step log), then abort the population."""

async def run_cells(server_url: str, cells_config: dict, load_name: str,
                    run_dir: Path) -> None:
    """Every configuration of every cell assigned to this load, in file order."""
```

**`replay.py`** (PLAN §6.3). *Implemented in B4 with these changes:*
- *`client_session` (no overall timeout, no connection limit: aiohttp's default 100 would hold back a
  32 x 4 population) is shared with inject;*
- *`stream_request(session, body, record)` fills the record in place, so a request still streaming
  when the run stops keeps its tokens; the probe's bodies are encoded at send time, the replay's
  before its clock starts;*
- *both take `run_name` (the rids) and `token_id_seed`; the caller draws the probe's list, longer than
  what completes in the warm-up plus the window;*
- *the server needs `--incremental-streaming-output` (engine.yaml): otherwise each event carries all the
  output so far, O(n²) bytes per request.*
```python
async def stream_request(session: aiohttp.ClientSession, server_url: str, request: dict,
                         token_ids: list[int]) -> dict:
    """One unpinned /generate request with its mock prefix. Records the send time, every
    token's arrival time and the final meta_info."""

async def replay_open_loop(server_url: str, requests: list[dict], measured_indices: range,
                           output_path: Path, token_id_range: tuple[int, int], seed: int) -> None:
    """Send each request at its arrival time; stop once every measured request has completed."""

async def probe_ceiling(server_url: str, requests: list[dict], requests_in_system: int,
                        duration_s: float, output_path: Path,
                        token_id_range: tuple[int, int], seed: int) -> None:
    """Closed loop: keep requests_in_system requests in the system for duration_s,
    recording every completion time."""
```

**`moe_scan.py`** (PLAN §6.5, D16). Runs on one GPU after PF3, before
any engine load. *B6: as outlined; `fused_experts` and `_simulate_balanced_routing` checked in the image;
the global server arguments set as the tuning script sets them. The tuning script's own benchmark
does not fit: it routes all 8 slots to the local experts, 4 x a rank's work.*
```python
def time_expert_compute_ms(iteration_tokens: int, model_config: dict, ep_size: int,
                           repeats: int) -> float:
    """Median time of one rank's MoE expert compute in one iteration (all MoE layers) over
    iteration_tokens gathered tokens: SGLang's fused MoE with the tuned config
    (SGLANG_MOE_CONFIG_DIR) over the rank's local experts, round-robin top-k ids from SGLang's
    own kernel, the other ranks' experts masked as the standard dispatcher does
    (--moe-a2a-backend none)."""

def run_moe_scan(engine_config: dict, preflight_config: dict, output_path: Path) -> None:
    """time_expert_compute_ms at every iteration_tokens of preflight.yaml moe_scan; writes a
    CSV of iteration_tokens, expert_compute_ms."""
```

**`preflight.py`** (PLAN §9). Each check returns the list of its
failures, empty when it passes; `run_stages` stops on any failure.
*B6 departures: `check_topology` (PF1) added; `check_readback` parses the launch command with SGLang's
own parser and compares every flag it sets with /server_info, checks each rank's pool, running-request
cap and `server_env` (SGLANG_EXPOSE_OWN_ENV_VARS), and PF3's loaded MoE config from the server log;
`check_routing_and_plugins` is async and drives the engine (pinned injections, then one request the
load balancer places, for the dispatch log); `peak_memory_cell` and `run_census_window` build PF4's and
PF6's workloads from preflight.yaml in cells notation, run by `inject.run_cells`; PF6 classes the GEMMs
by `positional_kernel_patterns`; PF7's token balance is PF4's readback of the routing override, the
counts being in no log.*
```python
def fit_link_law(nccl_tests_output: Path) -> dict:
    """PF2: t = a + bytes / B per collective."""
def check_readback(server_info: dict, engine_config: dict, platform_config: dict,
                   load_name: str) -> list[str]:
    """PF4: every configured flag and the KV pool per rank, as the engine realised them."""
def check_peak_memory(run_dir: Path, preflight_config: dict) -> list[str]:
    """PF4: free memory at the worst replay iterations; proposes the pool step-down."""
def check_routing_and_plugins(server_url: str, run_dir: Path) -> list[str]:
    """PF5: pinned requests land on their rank, both plugins run on all ranks,
    cached_tokens equals the mock prefix."""
def check_kernel_census(trace_paths: list[Path], kernel_classes_path: Path) -> list[str]:
    """PF6: every kernel of the census window has a class."""
def check_tracing_overhead(iterations: list[dict], tolerance: float) -> list[str]:
    """PF7: equal MoE tokens per rank; traced vs plain step times on the D cells."""
def check_clock_alignment(trace_paths: list[Path], tolerance_us: float) -> list[str]:
    """PF8: one collective's end agrees across ranks."""
```

**`run_stages.py`** (PLAN §6.1, §6.4)
```python
def run_platform(platform_name: str, configs_dir: Path, results_dir: Path) -> None:
    """Run stages.yaml in order: start each stage's engine load, run its steps, stop it.
    A step that completed leaves a marker, so a rerun after a failure resumes."""

def choose_rates(results_dir: Path, replay_config: dict) -> dict[str, float]:
    """Rates per name (req/ms) from the lowest measured ceiling; written next to the
    simulated ceilings."""
```
`python -m client.run_stages --platform rtx6000` is the only command the
pod runs; `pod/stages.sh` wraps it in tmux.
*B6: `python -m client.run_stages <configs_dir> <platform> <results_dir>`. Departures: a run directory per
engine start, `<stage>-<load>-<attempt>`, since a restarted engine's step log starts over; `steps.jsonl`
records each finished step with its run directory, so a step reads earlier ones' outputs wherever they
ran, and each replay is a step of its own; a step that sends requests flushes the cache first; `cells`
reduces its windows to trace_costs.jsonl; `fit` is a spawned process that `choose_rates` joins, or
redoes in a rerun that lost it; the replay's sampled windows (D17: `sample_profile_windows`,
`end_profile_windows`, `replay_with_sampled_windows`) live here, since replay.py cannot import inject.py.
`choose_rates` writes fit/rates.json; there is no separate function.*
*2026-10-21 (A100 bring-up): `sample_profile_windows` reads the step log every `step_log_read_s` while it
waits, and counts its own lead (replay.yaml `sampled_windows.lead_iterations`, not the cells') from the
most advanced rank: parsing a 2-min backlog at once (~180 ms) stalled the replay's loop and made the first
window's start already past when `start_profile` reached the scheduler.*
*2026-10-21 (user, chunk-triggered windows, D17 revised): `sample_profile_windows(follower, engine_config,
sampling, load_name, replay_started, traces_dir, run_name, windows)` samples the next request to arrive
after each interval and places its window from the step log (`read_step_log_until`, `requests_in_flight`,
`window_lead_iterations`); `record_chunk_coverage` adds `sampled_first_chunk_forward_ct`,
`caught_sampled_chunk` and `chunk_forwards` to the window record, which also holds `sampled_rid`,
`engine_idle` and `requested_ns`. `replay.replay_open_loop` resolves `replay_started` with its start_ns and
records; `StepLogFollower` keeps rank 0's latest result times (`median_step_ms`). replay.yaml:
`lead_iterations` becomes `start_delivery_s` + `lead_margin_iterations`, with `pre_arrival_iterations`,
`step_estimate_iterations`, `idle_request_lead_s` and `chunk_delay_iterations` per load.*

## analysis/

Runs on the pod (reducer, ceiling, fit for the simulated ceilings) and on
the dev box.

*Implemented in B5 (2026-10-20) with the changes below, the SGLang facts checked in the pinned source.
Tests: `test_join`, `test_traces`, `test_fit`, `test_ceiling`, `test_to_sim_trace`, and `test_compare`'s
simulated ceiling and real metrics; the ceiling's needs scipy, the trace's visualize part matplotlib
(both in the SGLang image), and skip without them.*
- *`join.py`: `read_plugin_log(run_dir, log_name)` reads any ivsg log (each record with its rank), and
  `iteration_table(step_log_records, mock_prefix_records, profile_windows)`. **The step time is result to
  result, not launch to launch** (PLAN §7.1): the overlap loop launches forward k, then waits for k − 1's
  result (`scheduler.py:2021-2034`), so the period after launch k is forward k − 1's. A forward starts at
  max(its launch, the previous result), both the last rank's. Graph and padding modes stay per rank.*
- *`traces.py`: **forwards and layers are delimited by the MoE collectives**, not by a first kernel (a
  forward's first GPU operation differs between decode, extend and IDLE batches, `overlap_utils.py:87-127`):
  every forward runs `moe_layers` (engine.yaml, 48) gathers and combines on every rank, an idle one included
  (`dp_attention.py:617-689`, `layer_boundary/exit.py:75-94`). Forward k runs from the first kernel after
  k − 1's last combine to its own last combine, so its LM head and sampling count in k + 1; collectives in
  excess of the window's forwards (the end of the forward before it) are dropped; a collective launched as
  several kernels (the combine's grouped ncclReduce, `pynccl.py:254-271`) is merged. Unmatched kernels are
  `moe_compute` inside a MoE phase, `attention_projections` elsewhere. `reduce_traces(profile_windows,
  kernel_classes_path, moe_layers, output_path, delete_traces)` replaces `reduce_rolling_traces`: it
  reduces any profile_window records (the cells' now, the replay's rolling windows once `run_stages` starts
  them) into `<run_dir>/trace_costs.jsonl`, read back by `read_trace_costs`; it adds `layer_barrier_ms`
  (H6) and per-rank waits, transfers and MoE phases.*
- *`fit.py`: `cell_iterations(run_dir)` labels the iteration table with `cells.jsonl` and the trace costs;
  `fit_gathered_law(iterations, phase, staircase_width)` replaces `fit_moe_law` and `fit_ep_transfer_law`
  (one law, of the rows the gather holds, padding included; coupling (d) is the measured phase against the
  law at the iteration's tokens, which the simulator charges), with each phase's spread over the ranks of
  the I iterations; `fit_moe_staircase_width` reads the scan CSV itself. The decode law takes one median
  per configuration and rank; the chunk law one intercept per realised graph mode, and the cost file's
  `latency_prefill` is the mode most chunk iterations ran (the others in the report). `fit_platform(...)`
  runs it all for `run_stages`' `fit` step and writes `<stem>.report.json` next to the cost file (constants,
  residuals, `delta_decode`, coupling terms, hold-out errors). The cells of each regression are module
  constants (PLAN §6.5's table).*
- *`fit.py`, 2026-10-21 (user, after the A100 bring-up): `fit_moe_scan(moe_scan_path, width_candidates)`
  replaces `fit_moe_staircase_width` and gives the whole MoE law, width, intercept and the padded and
  unpadded slopes (`fit_staircase_with_slope`); the law fitted on the cells' M_i is gone, and
  `moe_engine_check(iterations, costs)` reports M_i over the scan's law per gathered Σ instead.
  `fit_gathered_law` becomes `fit_transfer_law(iterations)`, `rank_spread(iterations, phase)` serving both.*
- *Wave attention (decision E, user 2026-10-21; branch `wave-attention` of both repos, not on main).
  Outline. thunderagent-replay `simulator.py` (~45 lines): `CostModel` gains `attn_tile_tokens` (u),
  `attn_wave_slots` (S), `attn_kv_heads` (h_kv), `beta_wave`, `alpha_wave`, `omega_wave` (S = 0: the pairs
  model, as today); `wave_attention_terms(chunks, decode_kv_tokens) -> (prefix_walk_tokens,
  new_walk_tokens, prefix_waves, new_waves)` and `mixed_batch_attention(chunks, decode_kv_tokens)`;
  `Batch.cost` uses the latter for a batch holding a chunk. `analysis/traces.py` (~15): `read_gpu_kernels`
  keeps each kernel's grid and blocks per SM; `iteration_costs` adds per rank `prefill_attention`, FlashInfer's
  paged and ragged prefill kernels (ms, grid, blocks per SM). `analysis/fit.py` (~80):
  `attention_geometry(iterations)` (u, SMs and h_kv from the ragged kernel's grids),
  `fit_wave_attention(iterations, geometry, ctas_per_sm_candidates)` (beta_wave, alpha_wave, omega_wave on
  the chunk rank's two kernels, S = SMs x the best candidate), `fit_wave_chunk_law(iterations)` (gamma and
  latency_prefill per graph mode on A_w minus the two kernels); `worker_cost_ms` calls `Batch.cost`'s
  terms; `fit_platform` writes the wave law, alpha = c_d - gamma (the per-decode term of decode-only
  batches), and keeps the pairs law and its hold-outs in the report. Config: `preflight.yaml`
  `attention_waves.ctas_per_sm_candidates: [1, 2]`. Tests (~60): the wave terms (uniform CTAs reduce to
  waves; decodes ride in the tail-wave slack), recovery of the wave constants, the cost file round trip.*
- *Wave attention, second commit (2026-10-21, the bring-up's replay): FlashInfer splits the paged kernel's
  walks when work is little (a request's small last chunk; 96-130 % over-predicted without it).
  `CostModel` gains `attn_split_tiles` (planner_ctas_per_sm x SMs / KV heads; 0: no split) and
  `attn_min_kv_chunk`; `prefix_tiles_and_walks`, `kv_chunk_tokens` (scheduler.cuh's binary search),
  `prefix_ctas` and `wave_walk` (CTA classes longest first into waves, the two-class rule as its special
  case) build `wave_attention_terms`. `fit_wave_attention(iterations, geometry, attention_waves)` takes
  `preflight.yaml` `attention_waves` (`planner_ctas_per_sm: 2`, `min_kv_chunk_tokens: 128`);
  `wave_law_describes` checks the paged grid against the law's split.*
- *Wave attention on P2 (2026-10-22, branch `worktree-p2-analysis`): every P2 chunk iteration replayed the
  prefill CUDA graph, whose ragged grid x is FlashInfer's padded_batch_size, an upper bound of the tiles
  (40 for 248 or 256 chunk tokens and 8 decodes, 24 tiles; scheduler.cuh `PrefillSplitQOKVIndptr`,
  v0.7.1). `attention_geometry` takes the smallest tile whose counts reach no grid beyond it and equal one
  at least, instead of the tile that equals every grid.*
- *`ceiling.py`: `probe_completion_times_s(path)` reads a probe's records; Student's t comes from scipy.*
- *`compare.py`: `simulated_ceiling(simulator_args, cost_file)` takes the workload's arguments with the
  rest and fails if the run did not saturate; `real_metrics(client_records, start_ns, trace, warmup,
  cooldown)` takes the real run's trace (`to_sim_trace`) for the iteration metrics and the backlog, so they
  follow `System.metrics`' rules exactly; latencies run from the planned arrival; preemptions are SGLang's
  retractions (`meta_info.num_retractions`, `tokenizer_manager.py:2505-2511`).*
- *`to_sim_trace.py`: `build_trace(run_dir, replay_records_path, simulator_args, cost_file)`: the simulated
  twin's arguments give the options, decision codes and load-balancing method, and check the request list
  (no request-list path); `admit` and `worker` come from each request's first chunk in the step log;
  SGLang's delayer reasons map onto the simulator's codes (`DELAYER_REASON_CODES`, 6 for a chunk that
  admits no request). It reads the `pick` records of `plugin_logs/dispatch.jsonl` (`ivsg/dispatch_log.py`).*

*Review fixes (2026-10-20), each with a test:*
- *`traces.py`: layer 0's own work is the GPU-busy time of its segment (the union of its kernels'
  intervals up to its gather), not its wall span: the segment starts with the previous forward's LM head
  and sampling, and an idle GPU between forwards (a host stall, an idle engine under continuous tracing)
  counted as A_w. The other layers keep their wall span: their gaps are the forward's own launch gaps.*
- *`fit.py`: coupling (d) takes only the MAX_LEN iterations that carry padding (Σ padded_tokens >
  Σ local_tokens); the unpadded ones (the D cells, decode-only iterations) made its median 0 by
  construction. `holdout_errors` takes the plain repeats only (PLAN §6.2): neither `profiled` nor
  `profiler_overhead`. Since 2026-10-21 (decision D) it checks the prediction against the GPU time,
  `iteration_gpu_ms` (the device timer's max over the ranks), the step time's error reported next to it.*
- *`join.py`: a `profiler_overhead` flag on the forwards just before and just after each window. SGLang
  starts and stops the profiler (stop, chrome-trace export, barrier) inside `run_batch` of the window's
  first forward and of the one after its last (`scheduler.py:4515`,
  `scheduler_components/profiler_manager.py:448-457`): under the overlap loop that delays the previous
  forward's result (first − 1 and last), and with overlap disabled the forward's own start (first and
  last + 1). A separate flag, since these forwards are not traced.*
- *`to_sim_trace.py`: workers.kv, waiting and usage of iteration k come from the same rank's row k − 1
  (its close follows k's admission and k − 1's frees, the moment of the simulator's Trace.iteration),
  looked up in the raw step rows; a missing row k − 1 fails (the server's warm-up forward precedes any
  replay). After an idle scheduler (the replay's first forward) row k − 1 closed before k's arrivals,
  so that forward shows the queue and KV before them. A request without a dispatch pick (cancelled
  before the controller routed it) gets None in lb_time, lb_candidates, lb_usage and lb_winner, as
  `Trace.write` for a request never assigned.*

**`join.py`** (PLAN §7.1)
```python
def read_step_log(run_dir: Path) -> list[dict]:
    """Every rank's rows."""
def iteration_table(step_rows: list[dict], profile_windows: list[tuple[int, int]]) -> list[dict]:
    """One row per forward_ct: cluster launch-to-launch time, realised graph and padding
    mode, per-rank columns with their device time, and a profiled flag from the client's
    profile windows. Mock-prefix and delayer records go to the rank's next launch."""
```

**`traces.py`** (PLAN §6.5, §7.2)
```python
def load_kernel_classes(path: Path) -> list[tuple[str, re.Pattern]]: ...
def read_gpu_kernels(trace_path: Path) -> list[dict]:
    """GPU kernel events only: name, start_us, duration_us."""
def split_iterations(kernels: list[dict], forward_cts: list[int]) -> dict[int, list[dict]]:
    """Kernels per iteration, delimited by each iteration's first kernel, matched in order."""
def iteration_costs(kernels_by_rank: dict[int, list[dict]],
                    kernel_classes: list[tuple[str, re.Pattern]]) -> dict:
    """Per rank: worker cost A_w and time per kernel group; the transfer phase X and the
    MoE phase M; per collective, wait and transfer (PLAN §6.5, §7.2)."""
def reduce_rolling_traces(trace_dir: Path, run_dir: Path, output_path: Path) -> None:
    """Pod side: rolling-window traces → one row per iteration and rank, then delete the
    raw files (PLAN §7.4)."""
```

**`fit.py`** (PLAN §6.5). Reuses `fit_costs.fit` and `fit_costs.medians`
from thunderagent-replay.
```python
def fit_decode_law(iterations: list[dict]) -> dict:
    """latency (the intercept), per-decode coefficient, beta_decode from the D cells."""
def fit_chunk_law(iterations: list[dict], decode_law: dict) -> dict:
    """latency_prefill (the intercept minus latency, per realised graph mode), gamma, alpha,
    beta from I, I-alone, L."""
def fit_moe_scan(moe_scan_path: Path, width_candidates: range) -> dict:
    """One rank's MoE law from the moe_scan CSV: the candidate width whose law (intercept +
    slope x the tokens padded up to a multiple of it + slope x the tokens) fits best, by relative
    error; with the law's coefficients and residuals."""
def moe_engine_check(iterations: list[dict], costs: simulator.CostModel) -> dict:
    """The cells' MoE phase M_i over the scan's law, per gathered Σ, and its spread over the ranks."""
def fit_transfer_law(iterations: list[dict]) -> dict:
    """ep_transfer_intercept, ep_transfer_per_token from the transfer phase X_i against Σ; and
    the check that transfer and router times are equal across the ranks of an I iteration
    (PLAN §6.5)."""
def coupling_residuals(iterations: list[dict], constants: dict) -> dict:
    """The four coupling terms of PLAN §6.5 (a)-(d)."""
def holdout_errors(iterations: list[dict], constants: dict) -> dict:
    """Predicted step time vs measured GPU time (and step time) for D-skew, S and I-split."""
def write_cost_file(path: Path, constants: dict, kv_pool_tokens: int) -> None:
    """Flat YAML with CostModel keys and memory_capacity, as --config reads it."""
```

**`ceiling.py`** (PLAN §6.3)
```python
def measured_ceiling(completion_times_s: list[float], warmup_s: float, window_s: float,
                     batch_count: int, confidence: float) -> tuple[float, float]:
    """Completions per second in the window, and the lower end of its interval (batch means)."""
def replay_rates(lower_ceilings_per_s: dict[str, float],
                 rate_fractions: dict[str, float]) -> dict[str, float]:
    """Each rate name's fraction of the lowest ceiling, in req/ms."""
```

**`compare.py`** (PLAN §6.3, C3)
```python
def simulate(simulator_args: list[str], cost_file: Path,
             trace_path: Path | None) -> dict:
    """Run thunderagent-replay through simulator.setup and System.run; returns
    System.metrics."""
def simulated_ceiling(policy_args: list[str], workload_args: list[str],
                      cost_file: Path) -> float:
    """Completions per ms of an over-saturated simulated run."""
def real_metrics(client_records: list[dict], iterations: list[dict], warmup: float,
                 cooldown: float) -> dict:
    """The keys of System.metrics, with its window and percentile rules, from a real run."""
def comparison_table(real: dict, simulated: dict) -> list[dict]: ...
```

**`to_sim_trace.py`** (PLAN §7.4)
```python
def build_trace(run_dir: Path, request_list_path: Path, cost_file: Path) -> dict:
    """The simulator's trace JSON for one real run: planned arrivals, steps from the step
    log and traces, workers per iteration, requests from the client records and the
    dispatch log. prefill_share is modelled from the fitted constants."""
def write_trace(trace: dict, path: Path) -> None:
    """Same layout and rounding as Trace.write."""
```

## pod/

*B6: all three as outlined, every path and version from the new `configs/pod.yaml`. Found in the
image: Ray, which the tuning script imports, is missing (installed under `/sgl-workspace/constraints.txt`,
which leaves everything else alone); torch loads the pip NCCL 2.30.7, the system one is 2.28.3, so
nccl-tests links against the pip one and runs with it on LD_LIBRARY_PATH, its version checked; the tuned
config is moved to `<moe_config_dir>/configs/triton_<version>/` under the name the engine looks up.*

*2026-10-21 (user, D11 revised): the study's own image replaces the stock image plus a bootstrap from the
volume; `pod/README.md` is the operator's page. The version check, the installs and the nccl-tests build move
into the image's build; the bootstrap keeps the per-boot work.*

- **`Dockerfile`**: `FROM lmsysorg/sglang@<digest>` (engine.yaml, passed by deploy.sh); ray under the
  image's pins and nccl-tests for `nccl_tests_compute_capabilities`, both from `pod.yaml`; the two
  checkouts, one-commit clones, at `repository` and `simulator_checkout`; `ivsg` installed editable. The
  build fails on another SGLang version or commit, or a missing entry point.
- **`entrypoint.sh`**: `PLATFORM` and `STAGE` (`stages` | `none`) from the pod's template; bootstrap,
  then `stages.sh` if asked, then `sleep infinity` whatever happened (RunPod restarts an exited container).
- **`bootstrap.sh`**: every boot. Links every cache to `/workspace/cache/<gpu_arch>/`; starts sshd before
  the weights, with `PUBLIC_KEY`, host keys kept on the volume, and the boot's environment in
  `~/.ssh/environment` (the image's `.bashrc` returns early when not interactive), without PAM; downloads
  the weights once; logs `du` of every cache.
- **`deploy.sh`**: on the dev box. `image <simulator_checkout>` builds `<image_name>:<commit>-<simulator
  commit>` from the two HEADs; `update <simulator_checkout> <ip> <port>` fetches git bundles into a
  running pod's checkouts, fast-forward only, refused while `client.run_stages` runs.
- **`hardware_checks.sh`**: PF1 topology dump, PF2 nccl-tests sweep
  (sizes from `preflight.yaml`), PF3 MoE tuning with SGLang's tuning
  script over `python -m client.moe_tuning`'s search space (the platform's `moe_tuning_search_space`
  less what overflows shared memory), then `python -m client.moe_scan`, all into the run directory.
- **`stages.sh`**: starts `python -m client.run_stages --platform <name>`
  in a tmux session and writes an EXIT line with the status.

## tests/ (CPU only, not counted)

- the request list equals the simulator's own draw for the same
  arguments;
- `build_server_command` against both platform files and all four loads;
- mock-prefix gate against fake adder, allocator and tree objects: one
  instantiation while the tree holds the prefix, again once evicted, no
  lock taken by the plugin, a turned-away request never admitted (B2);
- every hook target string resolves in the pinned SGLang source (runs
  where SGLang imports, else on the bring-up pod);
- `iteration_table` on synthetic step logs (missing and IDLE rows);
- `split_iterations` and `iteration_costs` on a synthetic trace;
- `fit.py` recovers known constants from synthetic iterations, and a
  known staircase width from a synthetic scan;
- `measured_ceiling` on a synthetic completion stream;
- `real_metrics` equals `System.metrics` on a simulated run converted to
  client records;
- `to_sim_trace` output loads in `visualize.Trace`.

## thunderagent-replay changes (~100 lines)

Landed on thunderagent-replay main on 2026-10-20, after the user's
edits (2ec3f46, ca97df7, fabbb77, 8152ccd, bf39439, e146515).
- **`--lb sglang_total_tokens`** (~70 lines): the rule of
  `LB_TOTAL_TOKENS_VS_SGLANG.md`. `LoadBalancer.assign` picks each
  request from the latest snapshot published before its arrival_time,
  plus the dispatches since. A new `LoadBalancer.after_iteration(workers,
  forward_mode, now)` hook, called by `System.iterate` after the `w.run`
  loop and in the idle branch, publishes snapshots after prefill or idle
  iterations and every 15 decode iterations. `picks` records the loads
  actually used.
- **fixed latency** (user, 2026-10-20):
  `CostModel.latency` + `latency_prefill` replace the per-worker floors;
  `StepLog.dt = latency + attn_max + moe`, written as `steps.latency`.
- **MoE staircase** (user, 2026-10-20): `moe_floor` becomes
  `moe_intercept`, added rather than maxed, and `moe_staircase_width`
  joins: `moe = (moe_intercept + moe_per_token · ⌈Σ / w⌉ · w) / W`.
- **MoE slope** (user, 2026-10-21, `9e566fc`): `moe_per_unpadded_token · Σ`
  joins the parentheses, the slope within a step (default 0).
- **EP transfer** (user, 2026-10-20): `ep_transfer_intercept +
  ep_transfer_per_token · Σ`, once per iteration outside the max over
  workers, for a gathered dispatch; `StepLog.ep_transfer`,
  `steps.ep_transfer`, and its share in the report.
- **`steps.host`** (~30 lines): optional in the trace; `visualize.Trace`
  takes `dt = attn_max + moe + host`, and the views that add
  `attn_max + moe` directly (timeline_focus, attention_slack, memory,
  stalls, usage grid, `parts`, `unserved`) use `dt`, with a `host` entry
  in PARTS.

## Handoff to the implementing session

- **Read first:** PLAN.md §10.1, the guidelines, which are binding; this
  outline; then the PLAN sections each file cites.
- **Order:** PLAN §10.3, B1 to B7. B0 is this outline, approved. The
  `configs/` files come first and are copied from the blocks above.
- **Size check:** if a file grows well past its estimate in the size
  table, stop and agree a change with the user rather than letting the
  total grow.
- **Repositories:**
  - `~/interference-validation` (main, commit directly);
  - thunderagent-replay for `sglang_total_tokens` and `steps.host`, only
    after the user's uncommitted edits to `simulator.py` and
    `visualize.py` have landed;
  - `~/sglang-v0.5.22`, read only.
- **First engine contact** is the 2-GPU bring-up pod (D8, revised in B6). The local
  GPU cannot run the CUDA 13.0 image.
