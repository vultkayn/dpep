# agentic_prefill

The experiments of [PROTOCOL.md](PROTOCOL.md) (agentic append-prefills on 8×A100), on SGLang v0.5.22 with this
repository's plugins (`ivsg`). This folder holds its first step, **E2 on the small model, without the S-IND
control** (PROTOCOL.md, "Schedule"): `node/` sets up the node, `e2/` runs E2 on it.

The node is operated by hand: every step below is one command, run from this checkout on the node's host. The
node: 8× A100-SXM4-80GB on NVLink, Docker 29, driver 575.57.08 (as reported before the first run).

## Node

`node/env.sh` holds the layout; set any of its variables before a step to move it. Defaults: the data directory
`IV_DATA=~/iv-data` (JIT caches, tuned MoE configs, results), one container `iv-agentic` of the SGLang image with
this checkout bind-mounted at `/opt/interference-validation`, so that a `git pull` on the host reaches the
container without a rebuild. The container runs as root: the results on the host are root's. The weights stay
in the host's Hugging Face hub (`IV_HF_HUB`, by default where the host's `hf` puts them): the host downloads them
(step 3, from the endpoint given), and the container reads that hub as its own, offline. A user outside the docker
group runs the steps as themself: `env.sh` then calls docker through sudo (the password once per step).

| Step | Command | Time (estimates) | What to check |
|---|---|---|---|
| 0 | `bash agentic_prefill/node/00_check_host.sh` | ~3 min, plus the image pull | ends with `PASSED`; copy back its terminal lines from `driver` on (the FAIL lines in full) |
| 1 | `bash agentic_prefill/node/01_pull_image.sh` | ~20 GB, once | the digest is local (step 0 pulls it too if missing) |
| 2 | `bash agentic_prefill/node/02_start_container.sh` | ~1 min | ends with the SGLang version, commit and plugin checks |
| 3 | `bash agentic_prefill/node/03_download_model.sh <hf endpoint>` | ~61 GB, 10-20 min | every shard resolves offline in the container |
| 4 | `bash agentic_prefill/node/04_tune_moe.sh` | ~5-10 min | a config `E=16,N=768,device_name=NVIDIA_A100-SXM4-80GB.json` in `$IV_DATA/moe_configs` |

**Step 0 decides whether the node can run the image.** The image (`lmsysorg/sglang:v0.5.22`) is built for CUDA
13.0 only, and driver 575 natively supports CUDA 12.9. CUDA 13 runs on an older driver only through forward
compatibility, which NVIDIA does not support on branch R575 (a feature branch). If step 0's GPU check fails at
CUDA initialisation, it prints that diagnosis: the fix is a driver of branch R580 or later on the host. No CUDA
12.9 build of SGLang v0.5.22 exists, and the plugins are written against this one.

Step 4 is optional: without it SGLang warns at every engine start ("Using default MoE kernel config") and E2 runs
with a slower MoE (`e2.yaml` `engine.require_tuned_moe: true` makes that a failure).

`bash agentic_prefill/node/collect_results.sh <dir under $IV_DATA/results>` packs results to send back (traces
left out unless `--with-traces`).

## E2: controlled misalignment

Every attention-DP replica decodes the same population (8 decodes per GPU at 16K context: 32, 16, 8 per replica
at d = 2, 4, 8) and receives one append-prefill of P = 2,000 new tokens after K = 48K cached ones every M
forwards, at offset 0 (aligned) or r·M/d (staggered). Total work is identical in both arms. The sweep:
S-D2, S-D4, S-D8 × c ∈ {64, 512, 4096} × M ∈ {8, 32, 128} × both arms × 3 repeats, mixed batching
(`--enable-mixed-chunk`), with the cells where a prefill's ⌈P/c⌉ chunks fill the whole interval skipped (c = 64 at
M = 8 and 32): **126 measured runs on 9 engine starts, ~3.5 h (estimate)**.

| Command | What it does |
|---|---|
| `python3 -m agentic_prefill.e2.plan full` | the plan, skipped cells, KV need per replica, time estimate (CPU only, anywhere) |
| `bash agentic_prefill/e2/run_on_node.sh smoke` | **first**: one engine (S-D4, c = 512, M = 32), both arms, traced, ~15 min |
| `bash agentic_prefill/e2/summarize_on_node.sh smoke --traces` | its summary, and whether the kernel traces split at attention TP 2 |
| `bash agentic_prefill/e2/run_on_node.sh full` | the sweep, detached; the same command resumes it |
| `tail -f $IV_DATA/results/e2/full/driver-*.log` | progress: one line per run (injections, late ones, step time) |
| `bash agentic_prefill/e2/stop_on_node.sh` | stops the driver and its server |
| `bash agentic_prefill/e2/summarize_on_node.sh full [--traces]` | `runs.csv`, `cells.csv`, `summary.txt` |

Send back `$IV_DATA/results/e2/<campaign>/` (`collect_results.sh e2/<campaign>`): the driver log, `steps.jsonl`,
`failures.jsonl` if any, and per engine start its `server.log`, `readback.json`, `records.jsonl` and plugin logs.

### How a run places its prefills

The driver (`e2/run.py`) sends each injection ahead of time (≥0.4 s), pinned to its replica. The new forward gate
(`ivsg/forward_gate.py`) holds it in the replica's waiting queue until that replica's scheduler builds the target
forward, so the forward number, not the client's timing, decides the placement. The cached context is a mock prefix
(`ivsg/mock_prefix.py`): one per replica, KV slots without compute, then served from the radix cache by every
injection after the first. The step log (`ivsg/steplog.py`) records which forward ran every chunk. A run fails, and
is retried once on a fresh engine, if any of these happens:
- more than 2% of its injections missed their forward;
- an injection's first chunk did not find its 48K context cached;
- a decode was retracted;
- the population ended before the abort.

What the run measures, over its whole measured window (≥1,024 forwards, ≥16 injections per replica):
- f and ρ against H2's prediction;
- iteration times and the TBT distribution;
- time per output token and decode throughput;
- server-side TTFT of the injections;
- padding share and CUDA-graph share.

It also measures I(t), from kernel traces of one period after the window in repeat 0. `e2/summarize.py`'s docstring
defines each metric and its sample.

### Choices the protocol leaves open (change them in `e2/e2.yaml`)

- **Model**: Qwen3-Coder-30B-A3B-Instruct first, in place of the protocol's Qwen3-30B-A3B-Instruct-2507 and with
  its architecture (48 full-attention layers, 128 experts, 4 key-value heads, so the same MoE tuning shape). The
  protocol's row also lists Qwen3.5-35B-A3B, a hybrid model
  (30 of 40 layers linear attention) whose recurrent state the mock prefixes do not build. The driver refuses hybrid
  models until that is solved.
- **Population**: 8 decodes per GPU at 16K tokens, the same load per GPU at every d (H2's condition). E2 does not
  fix B or K_d.
- **Batching**: mixed only. `batching: [mixed, separate]` adds SGLang's default prefill-only batches (E3 crosses
  both).
- **Saturated cells skipped**: when ⌈P/c⌉ ≥ M, every iteration carries a chunk in both arms, so the arms cannot
  differ (`pacing.skip_saturated`).

### Engine

Every engine takes `configs/engine.yaml`'s image, plugins, environment and server flags, then the following, which
`e2/run.py`'s `engine_configs` adds:
- the layout's `--tp-size 8 --attn-dp-size d --ep-size 8`;
- `--max-running-requests 512` (global);
- the chunk budget, `--chunked-prefill-size d·(c + B_r)`: SGLang divides it by d and, in a mixed batch, counts the
  running decodes against it, so each chunk holds c new tokens;
- SGLang's default KV pool. The readback fails if a replica's pool cannot hold its population, the 48K context and
  one injection.

### Plugin changes for this step

- `ivsg/forward_gate.py`: new. It releases a request at its rank's forward F, and `steplog` tells it every launch.
- `ivsg/rank_log.py`: at attention TP t > 1, only each replica's first TP rank writes the plugin logs; before this,
  t processes appended the same rows to one file.
- `analysis/traces.py`: at t > 1, one trace per replica (its first TP rank's) instead of an arbitrary one.
- `client/requests.py`: the forward gate's action; the simulator is imported only where it is used, so the node
  needs no thunderagent-replay checkout.

Tests: `python -m unittest discover -s tests` (the driver against `tests/fake_engine.py`, a CPU stand-in for the
server and its step log, in `tests/test_agentic_e2.py`).
