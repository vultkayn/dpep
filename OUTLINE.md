# B0: code outline, for review before any implementation

> **Status 2026-10-19, draft interrupted (laptop shut down).** Done:
> every section except `ivsg/` (the SGLang plugins), from a reading of
> thunderagent-replay at 34c1868. **Pending:** the SGLang v0.5.22
> source reading that the `ivsg/` section and the HTTP details in
> `client/` depend on. A subagent was answering the six questions under
> "ivsg/" below when the session ended, and its answers were lost. To
> resume: re-run those questions against `~/sglang-v0.5.22`, write the
> `ivsg/` section, correct `client/` where the answers differ, then
> review the outline with the user.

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
| `ivsg/__init__.py` | plugin entry point: registers each process's hooks | 4 | 25 |
| `ivsg/mock_prefix.py` | KV prefixes without compute, at admission | 5 | 130 |
| `ivsg/steplog.py` | one row per rank and iteration | 7.1 | 120 |
| `ivsg/dispatch_log.py` | every load-balancer pick, in the DP controller | 7.4 | 40 |
| `client/requests.py` | the request list, from thunderagent-replay's generator | 6.3 | 50 |
| `client/engine.py` | launch command from configs, start, readback, profile, stop | 6.1, PF4 | 100 |
| `client/inject.py` | populations and injections of the controlled cells | 6.2 | 150 |
| `client/replay.py` | open-loop replay and closed-loop ceiling probe | 6.3 | 150 |
| `client/preflight.py` | PF2 and PF4-PF8 checks | 9 | 100 |
| `client/run_stages.py` | the ordered stages of one platform, resumable | 6.1, 6.4 | 100 |
| `analysis/join.py` | step log rows → one row per cluster iteration | 7.1 | 60 |
| `analysis/traces.py` | kernel classes, worker cost, MoE phase, wait and transfer | 6.5, 7.2 | 200 |
| `analysis/fit.py` | the simulator's constants, residuals, hold-outs | 6.5 | 130 |
| `analysis/ceiling.py` | measured ceiling and replay rates | 6.3 | 40 |
| `analysis/compare.py` | simulator runs and real metrics, side by side (C3) | 6.3 | 110 |
| `analysis/to_sim_trace.py` | real runs in the simulator's trace schema | 7.4 | 120 |
| **Python** | | | **~1,625** |
| `pod/bootstrap.sh` | stock image → ready pod; caches on the volume | 6.1 | 80 |
| `pod/hardware_checks.sh` | PF1 topology, PF2 nccl-tests, PF3 MoE tuning | 9 | 60 |
| `pod/stages.sh` | tmux wrapper around `run_stages`, EXIT lines | 6.4 | 40 |
| **Shell** | | | **~180** |
| `configs/*.yaml` | 7 files | | ~200 |
| thunderagent-replay | `sglang_total_tokens`, `steps.host` | 6.3, 7.4 | ~100 |

The Python total is ~8 % over PLAN §10.3's indicative 1,500. The two
largest files, `traces.py` and `inject.py`, are where a review would
look for cuts first.

## configs/

Seven YAML files. The code reads them and holds no other numbers.

**`engine.yaml`**: the server for every load (PLAN §6.1).
```yaml
model_path: Qwen/Qwen3-30B-A3B-Instruct-2507
random_token_id_range: [0, 151643]   # regular tokens, below the special ones (D10)
server_url: http://127.0.0.1:30000
ready_timeout_s: 1800
server_flags:                  # common to every load; keys are launch_server flags
  tp: 4
  attn_dp_size: 4
  ep: 4
  moe_a2a_backend: none
  attention_backend: flashinfer
  max_running_requests: 512
  context_length: 262144
  enable_dp_lm_head: true
  load_balance_method: total_tokens
  enable_metrics: true
  skip_tokenizer_init: true
server_env:
  SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS: "1"
  SGLANG_ENABLE_METRICS_DEVICE_TIMER: "1"
  SGLANG_ENABLE_METRICS_DP_ATTENTION: "1"
loads:                         # flag overrides per engine load (PLAN §6.1 table)
  large_chunk:     {chunked_prefill_size: 16384, enable_mixed_chunk: true, pin_kv_pool: false}
  sarathi:         {chunked_prefill_size: 2048, enable_mixed_chunk: true}
  baseline:        {}
  prefill_delayer: {enable_prefill_delayer: true}
```
The code adds only per-run paths (metrics export, profiler output,
step-log directory) and the platform's pool.

**`platform_rtx6000.yaml`, `platform_a100.yaml`**: what differs per
platform.
```yaml
name: rtx6000
gpu_arch: sm_120                     # cache directory on the volume
image_digest: sha256:5fc09edb…       # D11
sglang_version: 0.5.22
sglang_commit: baa9befa381511cd4d56f83980951e5a45fffc6d
kv_pool_tokens: 688128               # D6; a100: 524288
mem_fraction_static: null            # written by PF4
replay_rates: [nominal, high]        # a100: [nominal]
probe_requests_in_system: 64         # a100: 48
```

**`cells.yaml`**: the eight cells of PLAN §6.2, 27 configurations. A
population maps a rank (or `all`) to `[decodes, context_tokens]`; an
injection is `[rank, history_tokens, chunk_tokens]`.
```yaml
decode_steps_between_injections: 10
population_settle_steps: 10
profiled_window_iterations: 12
cells:
  - name: D
    load: sarathi
    plain_steps: 50
    profiled_steps: 20
    configs:
      - population: {all: [2, 65536]}
      - population: {all: [8, 16384]}
      # … (8, 49152), (32, 8192)
  - name: I
    load: sarathi
    plain_repeats: 5
    profiled_repeats: 2
    configs:
      - {population: {all: [8, 16384]}, injections: [[0, 0, 16]]}
      # … the other 7 configurations
  # D-skew, D-idle, I-alone, S, I-split (sarathi);
  # L, I-split-large (large_chunk)
```

**`replay.yaml`**: workload, policies, rates and probe (PLAN §6.3).
```yaml
workload:                       # thunderagent-replay distribution strings, D4 caps as hi=
  prefill_dist: lognormal:mu=7.42,sigma=1.07
  decode_dist: loglognormal:mu=1.854,sigma=0.174,hi=8192
  prefix_dist: lognormal:mu=11.156,sigma=0.483,hi=200000
  decode_estimate: mean
requests_per_run: 400
seed: 42
warmup_fraction: 0.1
cooldown_fraction: 0.1
rate_fractions: {nominal: 0.60, high: 0.85}
ceiling_probe: {seed: 43, warmup_s: 180, window_s: 300, batch_count: 10, confidence: 0.90}
simulated_ceiling_rate_per_ms: 2.0e-3   # deliberately above any ceiling
simulator_load_balancer: sglang_total_tokens
policies:                       # engine load and simulator counterpart (PLAN §6.3 table)
  baseline:
    load: baseline
    simulator_args: [--policy, default, --chunk-sizes, "2048", --max-num-batched-tokens, "2048",
                     --no-local-mixed, --global-mixed, --prefill-priority, --max-batch-size, "128",
                     --no-preemption]
  prefill_delayer:
    load: prefill_delayer
    simulator_args: [--policy, prefill-delayer, …same base…, --max-delay-passes, "30",
                     --token-usage-low-watermark, "0", --queue-min-ratio, "0"]
  sarathi:
    load: sarathi
    simulator_args: [--policy, sarathi, --token-budget, "512", --max-batch-size, "128"]
```

**`stages.yaml`**: the run order of PLAN §6.1, 2 → 1 → 3 → 4 → 3 → 1.
```yaml
- {load: null,            steps: [hardware_checks]}      # PF1-PF3
- {load: large_chunk,     steps: [readback, cells]}
- {load: sarathi,         steps: [readback, routing_check, census, cells, overhead_check, ceiling_probe]}
- {load: baseline,        steps: [readback, peak_memory, ceiling_probe]}
- {load: prefill_delayer, steps: [readback, ceiling_probe, choose_rates, replays]}
- {load: baseline,        steps: [readback, replays]}
- {load: sarathi,         steps: [readback, replays]}
```
`cells` runs every cell whose `load` is the stage's; `replays` runs
every policy of `replay.yaml` on that load, at the platform's
`replay_rates`.

**`preflight.yaml`**: the gates' thresholds (PLAN §9).
```yaml
link_law_tokens: [1, 4, 16, 64, 256, 1024, 4096, 16384]
min_free_gib_at_peak: 2
pool_step_tokens: 32768
traced_vs_plain_tolerance: 0.03
clock_skew_tolerance_us: 20
```

**`kernel_classes.yaml`**: kernel-name patterns per group of PLAN §7.2,
in match order, finalised by the PF6 census.

## ivsg/: the SGLang plugins

*(Pending: the v0.5.22 source reading. Questions to answer, with
file:line, under `~/sglang-v0.5.22/python/sglang/srt/`:)*

1. **Plugin mechanism** (`plugins/__init__.py`, `plugins/hook_registry.py`,
   loads at `scheduler.py:6089` and `data_parallel_controller.py:882`):
   - what the entry point must resolve to;
   - the hook registration API and how a target method is named;
   - the callable signature of each hook type (BEFORE / AFTER / AROUND /
     REPLACE);
   - which processes load plugins, how a plugin knows its process and
     DP rank, and any env var that selects plugins.
2. **`mock_prefix` hook targets**, as qualified names with signatures:
   - before the waiting-queue walk offers a request to the PrefillAdder
     (`scheduler.py:~4136-4150`);
   - after `_commit_prefill_admission` (`schedule_policy.py:~1586-1607`);
   - the abort paths (`scheduler.py:~3418-3423`);
   - how to reach, from those hooks: the KV allocator (`alloc`,
     `available_size`), the tree cache (`insert`, `inc_lock_ref`,
     `dec_lock_ref`, `evictable_size`), the page size and the
     PrefillAdder's reserve for running requests;
   - the exact `kv_hints` structure io_struct accepts;
   - `Scheduler._add_request_to_queue` for the later arrival mode.
3. **`steplog` hook targets** for batch launch and result processing
   under the overlap scheduler. Where to read each field:
   - `forward_ct` and the forward mode;
   - graph replayed (decode graph, prefill graph or eager) and the
     padding mode (MAX_LEN / SUM_LEN);
   - local, global and padded tokens;
   - decode count and KV lengths;
   - the chunked request (rid, prefix and extend lengths);
   - the device timer value and when it is ready;
   - waiting queue length and KV tokens in use;
   - the PrefillDelayer's decision per iteration.
4. **`DPBudget.dispatch`**: its signature, the per-rank token and request
   counts, the return value, and whether the controller's plugins can
   hook it.
5. **`/start_profile`** body fields in v0.5.22, whether a GPU-only trace
   is possible (`activities=["CUDA"]`), the file naming per rank, and
   `/stop_profile`.
6. **HTTP API**:
   - `/generate` fields: input_ids, sampling_params, stream,
     routed_dp_rank, kv_hints;
   - the meta_info returned per chunk and at the end;
   - `/flush_cache`, the server-info endpoint, `/health`, and the abort
     endpoint used to end a population.

Planned files, sizes in the table above: `__init__.py` (entry point,
registers hooks per process, reads `IVSG_RUN_DIR` and
`IVSG_MOCK_PREFIX_MODE` from the environment set by `client/engine.py`),
`mock_prefix.py` (PLAN §5), `steplog.py` (PLAN §7.1, including the
PrefillDelayer decision), `dispatch_log.py` (the `DPBudget.dispatch`
picks, for the trace's `lb_*` fields).

## client/

Runs on the pod, next to the engine. Async HTTP to the server; every
function that writes takes the run directory.

**`requests.py`** (PLAN §6.3)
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
```

**`engine.py`** (PLAN §6.1, PF4)
```python
def build_server_command(engine_config: dict, platform_config: dict, load_name: str,
                         run_dir: Path) -> tuple[list[str], dict[str, str]]:
    """launch_server argv and environment: common flags, the load's overrides, the
    platform's pool unless the load sets pin_kv_pool: false, and per-run paths."""

def start_server(command: list[str], environment: dict[str, str],
                 log_path: Path) -> subprocess.Popen: ...
def wait_until_ready(server_url: str, timeout_s: float) -> None: ...
def read_server_info(server_url: str) -> dict:
    """Server arguments and realised settings as the engine reports them."""
def flush_cache(server_url: str) -> None: ...
def start_profile(server_url: str, output_dir: Path, num_steps: int) -> None:
    """GPU-kernel trace of the next num_steps iterations on every rank."""
def stop_server(process: subprocess.Popen, timeout_s: float) -> None: ...
```

**`inject.py`** (PLAN §6.2)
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
    """Population, settle steps, plain repeats, profiled repeats, then abort the population."""

async def run_cells(server_url: str, cells_config: dict, load_name: str,
                    run_dir: Path) -> None:
    """Every configuration of every cell assigned to this load, in file order."""
```

**`replay.py`** (PLAN §6.3)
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

**`preflight.py`** (PLAN §9). Each check returns the list of its
failures, empty when it passes; `run_stages` stops on any failure.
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

## analysis/

Runs on the pod (reducer, ceiling, fit for the simulated ceilings) and on
the dev box.

**`join.py`** (PLAN §7.1)
```python
def read_step_log(run_dir: Path) -> list[dict]:
    """Every rank's rows."""
def iteration_table(step_rows: list[dict]) -> list[dict]:
    """One row per forward_ct: cluster launch-to-launch time, realised graph and padding
    mode, and per-rank columns."""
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
    """Per rank: worker cost A_w and time per kernel group; the MoE phase M; per
    collective, wait and transfer (PLAN §7.2)."""
def reduce_rolling_traces(trace_dir: Path, run_dir: Path, output_path: Path) -> None:
    """Pod side: rolling-window traces → one row per iteration and rank, then delete the
    raw files (PLAN §7.4)."""
```

**`fit.py`** (PLAN §6.5). Reuses `fit_costs.fit` and `fit_costs.medians`
from thunderagent-replay.
```python
def fit_decode_law(iterations: list[dict]) -> dict:
    """floor_decode, per-decode coefficient, beta_decode from the D cells."""
def fit_chunk_law(iterations: list[dict], decode_law: dict) -> dict:
    """floor_prefill (per realised graph mode), gamma, alpha, beta from I, I-alone, L."""
def fit_moe_law(iterations: list[dict], n_workers: int) -> dict:
    """moe_floor, moe_per_token in the simulator's single-GPU convention."""
def coupling_residuals(iterations: list[dict], constants: dict) -> dict:
    """The four coupling terms of PLAN §6.5 (a)-(d)."""
def holdout_errors(iterations: list[dict], constants: dict) -> dict:
    """Predicted vs measured step time for D-skew, S and I-split."""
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

- **`bootstrap.sh`**: on the stock image, checks the SGLang version,
  links every cache to `/workspace/cache/<gpu_arch>/`, installs `ivsg`
  and the client's dependencies, builds nccl-tests if missing, starts
  sshd, and logs `du` of every cache.
- **`hardware_checks.sh`**: PF1 topology dump, PF2 nccl-tests sweep
  (sizes from `preflight.yaml`), PF3 MoE tuning with SGLang's tuning
  script, all into the run directory.
- **`stages.sh`**: starts `python -m client.run_stages --platform <name>`
  in a tmux session and writes an EXIT line with the status.

## tests/ (CPU only, not counted)

- the request list equals the simulator's own draw for the same
  arguments;
- `build_server_command` against both platform files and all four loads;
- mock-prefix gate and lock bookkeeping against fake allocator and tree
  objects;
- `iteration_table` on synthetic step logs (missing and IDLE rows);
- `split_iterations` and `iteration_costs` on a synthetic trace;
- `fit.py` recovers known constants from synthetic iterations;
- `measured_ceiling` on a synthetic completion stream;
- `real_metrics` equals `System.metrics` on a simulated run converted to
  client records;
- `to_sim_trace` output loads in `visualize.Trace`.

## thunderagent-replay changes (~100 lines)

These touch `simulator.py` and `visualize.py`, where your working copy
has uncommitted edits, so they wait for those edits to land.
- **`--lb sglang_total_tokens`** (~70 lines): the rule of
  `LB_TOTAL_TOKENS_VS_SGLANG.md`. `LoadBalancer.assign` picks each
  request from the latest snapshot published before its arrival_time,
  plus the dispatches since. A new `LoadBalancer.after_iteration(workers,
  forward_mode, now)` hook, called by `System.iterate` after the `w.run`
  loop and in the idle branch, publishes snapshots after prefill or idle
  iterations and every 15 decode iterations. `picks` records the loads
  actually used.
- **`steps.host`** (~30 lines): optional in the trace; `visualize.Trace`
  takes `dt = attn_max + moe + host`, and the views that add
  `attn_max + moe` directly (timeline_focus, attention_slack, memory,
  stalls, usage grid, `parts`, `unserved`) use `dt`, with a `host` entry
  in PARTS.
