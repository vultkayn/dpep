# agentic_prefill

The experiments of [PROTOCOL.md](PROTOCOL.md) (agentic append-prefills on 8×A100), with this repository's plugins
(`ivsg`). This folder holds its first step, **E2 on the small model, without the S-IND control** (PROTOCOL.md,
"Schedule"): `node/` sets up the node in Docker, on the SGLang v0.5.22 image; `native/` sets it up without Docker,
on the user's SGLang with the port of ATOM's PrefillDelayer ("Node without Docker"); `e2/` runs E2 on either.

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
| 4 | `bash agentic_prefill/node/04_tune_moe.sh` | ~25 min (24.8 measured) | a config `E=16,N=768,device_name=NVIDIA_A100-SXM4-80GB.json` in `$IV_DATA/moe_configs` |

**Step 0 decides whether the node can run the image.** The image (`lmsysorg/sglang:v0.5.22`) is built for CUDA
13.0 only, and driver 575 natively supports CUDA 12.9. CUDA 13 runs on an older driver only through forward
compatibility, which NVIDIA does not support on branch R575 (a feature branch). The driver stays as it is (user,
2026-12-08), and the node does run CUDA 13.0 programs (torch 2.11.0+cu130); if step 0's GPU check fails at CUDA
initialisation, it prints how to put a CUDA 13 libcuda on the library path. No CUDA 12.9 build of SGLang v0.5.22
exists, and the plugins are written against this one.

Step 4 is optional: without it SGLang warns at every engine start ("Using default MoE kernel config") and E2 runs
with a slower MoE (`e2.yaml` `engine.require_tuned_moe: true` makes that a failure).

`bash agentic_prefill/node/collect_results.sh <dir under $IV_DATA/results>` packs results to send back (traces
left out unless `--with-traces`).

## Node without Docker

Docker is not needed: the driver starts SGLang as `<its own python> -m sglang.launch_server`, so any Python holding
SGLang and the `ivsg` plugins runs E2. `native/` runs the steps above on the host, as its user, with the user's
SGLang in place of the image: branch `atom-prefill-delayer` (upstream main 352956dc34 of 2026-11-30, and one commit,
`--enable-atom-prefill-delayer`, a port of ATOM's PrefillDelayer, Python only), pinned by its commit in
`native/native.yaml`. SGLang is installed from a wheel of that commit into a uv virtual environment of Python 3.12
(the image's); every dependency is a prebuilt wheel from PyPI. No published wheel holds the port (the newest
release is v0.5.22, and SGLang publishes no wheel per commit), so step 1 builds the wheel once from a checkout of
the branch (`IV_SGLANG_SRC`, default `~/sglang-atom-prefill-delayer`), or takes one built elsewhere. The wheel
carries SGLang's Rust extensions (radix tree, server), compiled for CPython 3.12 and linked against the build host's
glibc: build it on the node, or on a host with a glibc no newer than the node's (not this dev box: glibc 2.43).

`native/env.sh` holds the layout: everything under `$IV_DATA/native/` (`venv/`, `wheels/`, JIT caches, tuned MoE
configs, `results/`), apart from `node/`'s files (root's, and results of another SGLang); the weights stay in the
shared hub `IV_HF_HUB`, so that weights `node/`'s step 3 downloaded are not fetched again.

What the host needs, which the image provided:
- **CUDA 13.0 on the node's driver 575.57.08**, which stays as it is: SGLang ships only CUDA 13.0 builds (v0.5.22,
  and main since: torch 2.14.1, flashinfer `[cu13]`; CUDA 12 ended with PyTorch 2.14), and the node runs CUDA 13.0
  programs on that driver through NVIDIA's forward-compatibility libcuda,
  `/usr/local/cuda-13.0/compat/libcuda.so.580.159.04` (torch 2.11.0+cu130, user, 2026-12-08). `native/env.sh` puts
  that directory (`IV_CUDA_COMPAT_DIR`) first on `LD_LIBRARY_PATH` whenever its libcuda is newer than the driver,
  whatever the calling shell's path; step 0 says which libcuda SGLang gets, step 2 checks CUDA 13.0 runs with it;
- **a CUDA 13.0 toolkit**, for the nvcc of SGLang's JIT kernels: `IV_CUDA_HOME`, default `/usr/local/cuda-13.0`,
  which the node has (nvcc release 13.0, user, 2026-12-08); its `bin/` goes ahead of `PATH`, so the nvcc 12.0 on the
  node's PATH, older than the wheels' CUDA and refusing gcc 13.3, is never used. A host without one: NVIDIA's runfile
  installs the toolkit alone, without root or driver, `sh cuda_13.0.*_linux.run --silent --toolkit
  --toolkitpath=$HOME/cuda-13.0`, then `IV_CUDA_HOME=$HOME/cuda-13.0`;
- uv, git, and access to PyPI (or a mirror: `UV_DEFAULT_INDEX` or `UV_INDEX_URL`) and to flashinfer.ai's index
  (flashinfer-cubin, as in the image; not on PyPI past 0.6.9, so step 1 takes it from flashinfer.ai whatever the
  mirror), whose links download from github.com. Behind a proxy that blocks them, as the node's: download
  `flashinfer_cubin-<flashinfer's version>-py3-none-any.whl` (~1.8 GB for 0.7.5.post1) on another host, copy it
  into `~/dpep-iv-data/native/wheels`, and step 1 installs it from there;
- to build the wheel on the node, rustup (`curl https://sh.rustup.rs -sSf | sh -s -- -y --profile minimal`): step 1
  builds with the checkout's Rust (`rust/rust-toolchain.toml`, 1.92), whatever the default toolchain.

The branch reaches the node on a clone of upstream (352956dc34 is on upstream main), either from a GitHub fork or
as a bundle; either way only its one commit travels. A fork of the public repository is public: for a private port,
use the bundle.

```
# from a fork (dev box): the push sends only what the fork lacks, once the fork's tip is known locally
gh repo fork sgl-project/sglang --clone=false --default-branch-only
git -C ~/sglang-atom-prefill-delayer remote add fork git@github.com:<you>/sglang.git
git -C ~/sglang-atom-prefill-delayer fetch fork main
git -C ~/sglang-atom-prefill-delayer rev-list --count fork/main..atom-prefill-delayer   # 1: only the port is sent
git -C ~/sglang-atom-prefill-delayer push -u fork atom-prefill-delayer
# from a fork (node)
git clone https://github.com/sgl-project/sglang ~/sglang-atom-prefill-delayer
git -C ~/sglang-atom-prefill-delayer fetch https://github.com/<you>/sglang.git atom-prefill-delayer:atom-prefill-delayer
git -C ~/sglang-atom-prefill-delayer checkout atom-prefill-delayer

# as a bundle (47 KB)
git -C ~/sglang-atom-prefill-delayer bundle create atom.bundle 352956dc34..atom-prefill-delayer   # dev box
scp atom.bundle <node>:
git clone https://github.com/sgl-project/sglang ~/sglang-atom-prefill-delayer                      # node
git -C ~/sglang-atom-prefill-delayer fetch ~/atom.bundle atom-prefill-delayer:atom-prefill-delayer
git -C ~/sglang-atom-prefill-delayer checkout atom-prefill-delayer
```

The clone needs SGLang's full history and its v* tags (a plain clone has both): the wheel's version, such as
0.5.23.dev3675+gf434170b9, counts from the highest tag, and its `+g<hash>` names the commit. Step 1 and every E2
start check it against `native.yaml`; a new commit of the branch is a new pin there, then step 1 again.

| Step | Command | Time (estimates) | What to check |
|---|---|---|---|
| 0 | `bash agentic_prefill/native/00_check_host.sh` | seconds | its warnings: each names what to fix |
| 1 | `bash agentic_prefill/native/01_install_sglang.sh [<wheel>]` | ~10-20 min of build, ~15 GB of wheels | ends with the plugins' hook targets resolving and `Rust TreeCore: bundled` |
| 2 | `bash agentic_prefill/native/02_check_gpus.sh` | ~3 min | ends with `PASSED` |
| 3 | `bash agentic_prefill/native/03_download_model.sh <hf endpoint>` | ~61 GB, 10-20 min, beside step 1 | every shard resolves offline |
| 4 | `bash agentic_prefill/native/04_tune_moe.sh` | ~25 min (24.8 measured) | a config `E=16,N=768,device_name=NVIDIA_A100-SXM4-80GB.json` in `$IV_DATA/native/moe_configs` |

E2 then runs as in "E2" below, through `native/`: `e2_run.sh smoke|full [--foreground]`, `e2_stop.sh`,
`e2_summarize.sh <campaign> [--traces]`, `collect_results.sh e2/<campaign>`, with the results in
`$IV_DATA/native/results/e2/<campaign>/`, beside `sglang_pip_freeze.txt`. The driver is the same `e2/run.py`, given
the native paths (`--moe-config-dir`) and the installed build's version (`--sglang-version`), which the readback
then requires in place of the image's 0.5.22. Every process match (stop, already running) is restricted to the
user's own processes.

**The plugins on main.** `ivsg` was written against v0.5.22. Every attribute it hooks exists on the branch with the
same signature, and the readback's fields and log lines are there too; step 1 checks that the hook targets resolve.
What changed beneath them (the run loop's bookkeeping, the radix cache, now a unified cache on a Rust TreeCore) is
tested only by the smoke campaign, whose checks fail a run if an injection missed its forward or did not find its
context cached: run it first.

### Phase 1 check of the ATOM delayer port

Before phase 2 of the port (DP prefill cost balancing) builds on it, `native/p1_check.sh` checks phase 1 (the
interval policy) on this build, after steps 0-4, with SGLang alone (no ivsg plugin): six engines of the small model,
S-D4 under mixed and separate batching without a delayer, with SGLang's and with ATOM's (a decode interval of 4
under separate batching, where it arms), and TP 8 with the interval. Each runs `sglang.benchmark.serving` at 2, 32
and 128 requests in flight, a client killed mid-run, and gsm8k. `agentic_prefill/p1_check.py` then checks:
- no hang;
- the delayer's decisions identical on every TP rank;
- the leader-only all-reduce, and no failed collective;
- the interval armed;
- accuracy against no delayer.

~90 min (estimate). gsm8k's questions come from GitHub once (`IV_GSM8K`: a local copy). Each arm asks the first 200
of its 1,319 (`P1_GSM8K_QUESTIONS=<n>` for n of them, the first n lines of the file enough); the accuracy check's
tolerance, 0.04 at 200 questions (~2 standard errors), scales as 1/√n. The test is `tests/test_p1_check.py`, against
`tests/fake_p1_sglang.py`.

| Command | What it does |
|---|---|
| `bash agentic_prefill/native/p1_check.sh run` | every arm, detached; the same command resumes (finished arms skipped) |
| `bash agentic_prefill/native/p1_check.sh stop` | stops the driver, its client and its server |
| `bash agentic_prefill/native/p1_check.sh summary` | the summary again (the run ends with it) |
| `bash agentic_prefill/native/p1_check.sh commands` | each arm's server and client commands, running nothing |

Type back `$IV_DATA/native/results/p1_check/summary.txt`, from `P1 CHECK` to `VERDICT`.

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
