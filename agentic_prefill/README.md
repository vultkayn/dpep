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
SGLang and the `ivsg` plugins runs E2. `native/` runs the steps above on the host, as its user, with the user's SGLang
in place of the image: branch `sarathi-tcp-slo` (upstream main 352956dc34 of 2026-11-30, and six commits, Python only:
`--enable-atom-prefill-delayer`, a port of ATOM's PrefillDelayer; its DP prefill cost balancing, on by default with
that flag; its cost gate, by default on with the balancing; `--tcp-slo-cost-model`, the simulator's policy
sarathi-tcp-slo; two fixes of the balancing, which cut one token off some chunks and could cut two prompts in a pass), pinned by its commit in
`native/native.yaml` (the pins before held the first commits: f434170b93 one, 3153ef0dfb two until 2026-12-16,
83c3d06119 three until 2026-12-17, b384a9872a four and 768019c107 five until 2026-12-18). SGLang is installed from a wheel of that commit
into a uv virtual environment of Python 3.12 (the image's); every dependency is a prebuilt wheel from PyPI. No
published wheel holds the port (the newest release is v0.5.22, and SGLang publishes no wheel per commit), so step 1
builds the wheel once from a checkout of the branch (`IV_SGLANG_SRC`, default `~/sglang-atom-prefill-delayer`), or
takes one built elsewhere. The wheel carries SGLang's Rust extensions (radix tree, server), compiled for CPython 3.12
and linked against the build host's glibc: build it on the node, or on a host with a glibc no newer than the node's
(not this dev box: glibc 2.43).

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
as a bundle; either way only its four commits travel. A fork of the public repository is public: for a private port,
use the bundle.

```
# from a fork (dev box): the push sends only what the fork lacks, once the fork's tip is known locally
gh repo fork sgl-project/sglang --clone=false --default-branch-only
git -C ~/sglang-atom-prefill-delayer remote add fork git@github.com:<you>/sglang.git
git -C ~/sglang-atom-prefill-delayer fetch fork main
git -C ~/sglang-atom-prefill-delayer rev-list --count 352956dc34..sarathi-tcp-slo   # 4: only the ports are sent
git -C ~/sglang-atom-prefill-delayer push -u fork sarathi-tcp-slo
# from a fork (node)
git clone https://github.com/sgl-project/sglang ~/sglang-atom-prefill-delayer
git -C ~/sglang-atom-prefill-delayer fetch https://github.com/<you>/sglang.git sarathi-tcp-slo:sarathi-tcp-slo
git -C ~/sglang-atom-prefill-delayer checkout sarathi-tcp-slo

# as a bundle (~110 KB)
git -C ~/sglang-atom-prefill-delayer bundle create tcp-slo.bundle 352956dc34..sarathi-tcp-slo   # dev box
scp tcp-slo.bundle <node>:
git clone https://github.com/sgl-project/sglang ~/sglang-atom-prefill-delayer                    # node
git -C ~/sglang-atom-prefill-delayer fetch ~/tcp-slo.bundle sarathi-tcp-slo:sarathi-tcp-slo
git -C ~/sglang-atom-prefill-delayer checkout sarathi-tcp-slo
```

A node whose checkout is at an earlier pin (f434170b93, 3153ef0dfb, 83c3d06119, b384a9872a, 768019c107) needs the new commits and a
new wheel (~10-20 min, estimate). Installing it replaces SGLang in the one venv every experiment uses: not while a
driver runs, and not before a campaign begun on the earlier pin has ended, since it could then not resume. A checkout
of this repository still pinned to the earlier one (branches `e3-delay-bounds` and `hybrid-qwen35`: 83c3d06119) then
refuses to start its engines. To run it again, check out its pin in `~/sglang-atom-prefill-delayer` and run its step 1:
no build, the wheel made before is still in `$IV_DATA/native/wheels`. The same way back here.

```
git -C ~/sglang-atom-prefill-delayer fetch https://github.com/<you>/<fork>.git sarathi-tcp-slo
git -C ~/sglang-atom-prefill-delayer checkout 933a16b73c836eef88636a5506333b2a812bb646
bash agentic_prefill/native/01_install_sglang.sh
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
| 5 | `bash agentic_prefill/native/05_install_mooncake.sh` | ~1 min, E4 only | ends with `its transfer engine loads` |

E2 then runs as in "E2" below, through `native/`: `e2_run.sh smoke|full [--config <e2.yaml>] [--foreground]`, `e2_stop.sh`,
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

Type back `$IV_DATA/native/results/p1_check/summary.txt`, from `P1 CHECK` to `VERDICT`. It passed on the node
(2026-12-10, f434170b93, six arms). On the pinned build its ATOM arms turn phase 2's balancing off.

### Phase 2 check: DP prefill cost balancing

Before E3 runs its ATOM arms, `native/p2_check.sh` checks phase 2 on S-D4, 512 tokens per replica, with phase 1's
driver and clients: ATOM's delayer with balancing off, then on (and the cost gate with it) at token weight w = 5235 (the
z-grid's fit: `e3/e3.yaml`, `work_aware`), under separate and mixed batching; then E3's `atom` arm (a decode interval
of 4, the 5 s queue limit, the cost gate without balancing). One more client, `agentic_prefill/p2_skew.py`, makes the
replicas prefill the same 4K new tokens after 2K, 16K, 32K and 64K cached ones. Beside phase 1's checks:
- no balancing line where it is off, one on every TP rank where it is on;
- the same cost target on every rank at the same step, the same counters on a replica's TP ranks;
- the 64K replica above the target under the skewed client: its chunks are cut;
- the skewed contexts found cached;
- the cost gate on where the arm has it, and a warning if it released nothing;
- accuracy against balancing off.

It also prints the skewed client's TTFT and ITL per replica, balancing off against on: the effect to expect, not a
check. ~90 min (estimate). It refuses to resume beside another build's finished arms: move its results away first.

| Command | What it does |
|---|---|
| `bash agentic_prefill/native/p2_check.sh run` | the five arms, detached; the same command resumes (finished arms skipped) |
| `bash agentic_prefill/native/p2_check.sh run d4-sep-atom-i4-q5000-g5235 d4-sep-atom-i4-q5000-w5235` | after a p2_check that passed on 3153ef0dfb: E3's `atom` and `work_aware` arms only (~35 min). 83c3d06119 changes the delayer only where its cost gate is on, 768019c107 only where chunk costs are exchanged: these two arms |
| `bash agentic_prefill/native/p2_check.sh stop`, `summary`, `commands` | as `p1_check.sh`'s |

Type back `$IV_DATA/native/results/p2_check/summary.txt`, from `P2 CHECK` to `VERDICT`.

### sarathi-tcp-slo check

Before E3 runs its `tcp_slo` arms, `native/tcpslo_check.sh` checks the policy's port on S-D4 under mixed batching, 4,096
tokens per replica (E3's), with phase 1's driver and clients and phase 2's skewed client. Three engines: no delayer (the
reference); the policy with a TTFT objective of 5 s and no TBT cap (E3's arm); the same with its default TBT cap, 10
decode-only passes. The ivsg step log is on, and `agentic_prefill/tcp_slo_log.py` reads every pass from it. Beside phase
1's checks:
- every replica planned the same pass (the policy itself stops the server if the ranks' plans differ);
- no pass ran more than its plan, and at most 2% of those with chunks ran less (a warning past it);
- accuracy against no delayer.

It also prints how often each rule let the chunks run, the planning time, how busy the GPUs were, and the cost model's
pass times over the measured ones. These are for information here: gsm8k needs the real expert routing, and the model
describes balanced experts. E3's `smoke_tcp_slo` compares them under E3's routing. ~50 min (estimate).

| Command | What it does |
|---|---|
| `bash agentic_prefill/native/tcpslo_check.sh run` | the three arms, detached; the same command resumes (finished arms skipped) |
| `bash agentic_prefill/native/tcpslo_check.sh stop`, `summary`, `commands` | as `p1_check.sh`'s |

Type back `$IV_DATA/native/results/tcpslo_check/summary.txt`, from `TCPSLO CHECK` to `VERDICT`.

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
  protocol's row also lists Qwen3.5-35B-A3B, a hybrid model: "E1 and E2 on a hybrid model" below.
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

## E1: chunk cost against cached context

The time Δ a prefill chunk of c new tokens adds to a decode iteration, against the prefill's cached context K
(PROTOCOL.md "E1", H1 and H1b), on S-D4 with one replica active (user, 2026-12-11; the protocol's schedule, step 2).
Replica 0 decodes B requests at context K_d and receives the injected prefill. Replicas 1-3 hold no request and run
IDLE forwards in DP attention's lockstep. `e1/e1.yaml` holds the grids, `e1/plan.py` the engines and runs, `e1/run.py`
the driver, `e1/summarize.py` the analysis. Each run starts a fresh population of B decodes at K_d on replica 0 (mock
prefixes) and lets it settle (16 forwards). It then places its events, each held by the forward gate
(`ivsg/forward_gate.py`) until its forward, with decode-only forwards before the first (≥32, which give T_dec) and
between them (24):
- an **injection run** places 2 or 3 append-prefills of P new tokens after K cached ones, ⌈P/c⌉ chunks on
  consecutive forwards. The context of K is a mock prefix, cached after its first use, as an agent's turns reuse
  theirs. K = 0 is the protocol's control for a chunk's fixed cost (lost CUDA graphs, launch overhead);
- a **phantom run** places 1 or 2 phantom decodes: one more decode of context K beside the B (a mock prefix of
  K − 1 tokens, one new token, 69 output tokens). It is the protocol's control for the reading of cached KV.

Each engine start first runs an unmeasured warm-up at its largest (P, K) (JIT compiles, allocator growth). A run
fails, and is retried once on a fresh engine, if an event missed its cached context, ran off replica 0 or before its
forward, if two events overlapped, if a request was retracted or if the population ended before the abort; an event
that reached its forward late is recorded, not failed. The step log (`ivsg/steplog.py`) times every forward and
records which forward ran every chunk.

**Engines.** One per (batching, c), since the chunk budget is a launch flag, and for mixed batching one per B too:
SGLang counts the running decodes against a mixed batch's budget, so a chunk of c needs a budget of c + B per replica
(`--chunked-prefill-size` 4(c + B)), while a separate engine's is c whatever B. The rest is E2's ("Engine" above).
The readback fails if replica 0's KV pool cannot hold the population, one event and its context (~184K tokens in
smoke, ~204K in small).

| Campaign | Grid (B = 8, K_d = 16K) | Size (estimates) |
|---|---|---|
| `smoke` | mixed, c = 512, P = 2,000, K ∈ {0, 48K}, phantom K = 48K; 2 injections, 1 phantom per run | 1 engine, 3 measured runs (2 injection, 1 phantom), ~10 min plus ~10 min of JIT compiles at the first start |
| `small` | mixed and separate, c ∈ {64, 512, 2048} (2048: P = 2,000 in one chunk), P ∈ {2,000, 4,000}, K ∈ {0, 16K, 32K, 64K}, phantom K ∈ {16K, 32K, 64K}; 3 injections, 2 phantoms per run | 6 engines, 51 measured runs (48 injection, 3 phantom), ~0.8 h |

| Command | What it does |
|---|---|
| `python3 -m agentic_prefill.e1.plan small` | the plan: engines, runs, KV need, time estimate (CPU only, anywhere) |
| `bash agentic_prefill/native/e1_run.sh smoke` | **first**: one engine, both kinds of run, detached (`--foreground` keeps it in the terminal) |
| `bash agentic_prefill/native/e1_summarize.sh smoke` | its summary |
| `bash agentic_prefill/native/e1_run.sh small` | the small grid, detached; the same command resumes it (finished runs skipped) |
| `tail -f $IV_DATA/native/results/e1/<campaign>/driver-*.log` | progress: one line per run (events, late ones, step time) |
| `bash agentic_prefill/native/e1_stop.sh` | stops the driver and its server; the run in progress is rerun on resume |
| `bash agentic_prefill/native/e1_summarize.sh small` | `chunks.csv`, `injections.csv`, `cells.csv`, `phantoms.csv`, `fits.csv`, `h1.csv`, `summary.txt` |

`e1_run.sh` refuses to start while an E1, E2 or z-grid driver or an SGLang server of the user's runs.

Type back the whole `summary.txt` (`$IV_DATA/native/results/e1/<campaign>/`; the CSVs stay on the node). It holds:
- per cell (batching, c, K): T_dec, Δ median and max, W = Σ Δ_j per prefill and W / T_dec (in place of PPD's
  averaged time per output token), TTFT, TBT p99, the largest gap;
- the cost model Δ = a + γc + δc(K_j + c/2) + ηK_j, fitted per (batching, B, K_d), K_j the chunk's cached prefix.
  H3's α is this fit's γ;
- the phantom-decode control: Δ of one more decode of context K, and its fit a_p + η_p K;
- H1: the minimum TTFT at ε ∈ {0.1, 0.25, 0.5}, measured, predicted (from the W fit; from the chunk fit where a group
  has fewer cells than the W fit's 4 parameters, as in smoke; only over the chunk sizes measured) and H1's bound, against
  S_first = 1 s + 0.5 ms·P. A "holds" says whether it comes from the context: not where H1 holds at K = 0 too, whose cause
  is a chunk's own cost, such as an eager chunk's launch. In `small` the chunks of c = 512 and 2048 are eager, so
  `small_graphs` (below) is the campaign that tells the two apart. "open": no measured c meets both bounds, but one under
  the smallest measured may;
- H1b: Sarathi-Serve's budget τ* at K = 0 (gap target 5 T_dec) and its violations at K ≥ 32K, in GPU time: a forward's
  wall interval holds the launch of the next one, not its own;
- the cells not measured and each failure.

### Choices the protocol leaves open (change them in `e1/e1.yaml`)

- **Model**: Qwen3-Coder-30B-A3B-Instruct, E2's, in place of the protocol's Qwen3-30B-A3B-Instruct-2507.
- **Deployment**: S-D4 with replica 0 active and the others idle, in place of S-1 (one engine, t = e = 4).
- **Contexts**: synthetic random ids, as the protocol asks, so their lengths are exact; the cached ones are mock
  prefixes (KV slots without compute), one per K, the same in every run of an engine.
- **Experts**: `SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS=1`, as the protocol asks, already set by `configs/engine.yaml`.
- **Grid**: B = 8 and K_d = 16K only; P ∈ {2,000, 4,000} in small, two values so that the W fit tells γ P from a
  constant per prefill.
- **No kernel traces**: the step log times every forward (result to result, and the device timer's GPU time).

Not done yet: the protocol's full grid (B up to 64, K_d = 48K, P from 500 to 4,000; B = 64 at K_d = 48K needs ~3.1M
KV tokens, above a replica's pool), the large models, and PPD's comparison of time per output token averaged over
whole requests (W / T_dec per cell instead). E1b, below, measures the propagation to the other replicas.

## E1 and E2 on a hybrid model

`e1/e1_qwen35.yaml` and `e2/e2_qwen35.yaml` repeat E1 and E2 on Qwen3.5-35B-A3B: 30 of its 40 layers are linear
attention, whose cost does not depend on the context, 10 are full attention, and every layer has a MoE (256 experts).
Grids, pacing and analysis are those of `e1.yaml` and `e2.yaml`, so the two models compare cell by cell. The results
go to their own campaigns. Status: both smokes ran on the node (2026-12-17).

**The mock state.** SGLang's radix tree holds, for a hybrid model, KV per token and one recurrent state per cached
prefix, and a prefix is a hit only with its state. `ivsg.mock_prefix` therefore gives a mock prefix of K tokens K KV
slots and one slot of SGLang's state pool, neither computed. Admission copies that state into the request's own slot,
as for any hit, so every injection on a context shares its one mock state. A request waits while the pool cannot hold
the mock state and what its batch takes (3 slots per request: its working state and two checkpoints), which SGLang's
own admission does not count. The drivers check on the engine that each injection's first chunk starts at token K: a
missing state would fail the run ("context not cached").

On the node, natively only (the Docker image's v0.5.22 has another tree, and the drivers refuse it), with the SGLang
of `native/native.yaml`:

```
bash agentic_prefill/native/03_download_model.sh https://huggingface.co Qwen/Qwen3.5-35B-A3B   # 72 GB, once
bash agentic_prefill/native/04_tune_moe.sh Qwen/Qwen3.5-35B-A3B       # once, ~25 min: E=32,N=512; optional
bash agentic_prefill/native/e1_run.sh qwen35_smoke --config agentic_prefill/e1/e1_qwen35.yaml
bash agentic_prefill/native/e1_summarize.sh qwen35_smoke
bash agentic_prefill/native/e2_run.sh qwen35_smoke --config agentic_prefill/e2/e2_qwen35.yaml
bash agentic_prefill/native/e2_summarize.sh qwen35_smoke --traces
bash agentic_prefill/native/trace_census.sh qwen35_smoke              # the kernel names, to check kernel_classes.yaml
```

then `qwen35_small_graphs` (E1, ~0.8 h) and `qwen35_full_eager` (E2, ~3.5 h), both estimated with Qwen3-Coder's
iteration times; `small_graphs` (`e1.yaml`) and `full_eager` (`e2.yaml`) are the same on Qwen3-Coder.

**Why not `qwen35_small` and `qwen35_full`**, which repeat Qwen3-Coder's `small` and `full` as they are: they leave
SGLang to choose which chunk forwards replay a prefill CUDA graph, and the smokes show that this choice decides the
result.
- E1: SGLang captures no graph for a full mixed chunk (c + B tokens), so it runs eagerly. At c = 512 its GPU time is
  111 ms at K = 0 and at K = 48K, the CPU launch hiding the context's cost, while the last chunk (464 tokens, on a
  graph) takes 45 and 58 ms. `small_graphs` captures a graph for every size that the chunk forwards run
  (`--cuda-graph-bs-prefill`). A graph pads every replica to the chunk's rows, idle ones too.
- E2: on a model with recurrent states, a replica that only decodes while another runs a chunk refuses the prefill
  graph (SGLang's `dp_attn.py`, `_local_prefill_cuda_graph_vote`). Every staggered chunk is then eager, while the
  aligned arm replays graphs where the size fits (c = 64 at S-D2 and S-D4, and the last chunk of c = 512), so the arms
  differ by more than the placement. `full_eager` turns the prefill graphs off in both (`--disable-prefill-cuda-graph`).

`chunk_graph_share` (E1's `cells.csv`, E2's `runs.csv`, both summaries) gives the share of chunk forwards on a graph:
1 in `small_graphs`, 0 in `full_eager`.

After the first smoke, check:
- `readback.json`: no failure. "N running requests at most" means that SGLang lowered its cap because the state pool
  is too small (it serves a fifth of its slots): raise `mem_fraction_static`;
- `plugin_logs/mock_prefix/rank0.jsonl`: one `instantiated` record per decode, phantom and context, no `turned_away`, and
  `free_state_slots` far above 0;
- the trace census, after a change of SGLang: `configs/kernel_classes.yaml`'s names for the linear attention come from
  its source. The smoke of 2026-12-17 confirmed them: 36 forwards x 40 layers x 2 collectives, and no linear-attention
  kernel unmatched.

What differs from Qwen3-Coder besides the attention (from SGLang's source, not measured):
- a state takes 64 MB per GPU at attention TP 1, 32 at TP 2, 16 at TP 4, and KV 20 KiB per token over the replica
  (96 for Qwen3-Coder);
- a decode copies its state every 256 tokens (`--mamba-track-interval`). A population's decodes start together, so they
  all copy in the same forward: an iteration in 256 is longer. A chunk copies it once too;
- the server runs text only, so no vision tower takes memory and flashinfer's prefill path is Qwen3-Coder's. The
  configs declare it in the model's config (`--json-model-override-args '{"language_model_only": true}'`), because
  SGLang refuses `--language-model-only` for this model. Each rank then warns of the checkpoint's 333 `visual.*`
  tensors, "not found in params_dict", while it loads: expected.

E1b, E4 and the z-grid still refuse hybrid models: they have not been prepared for them. E3 takes them ("E3 on the
hybrid models").

### Qwen3.5-122B-A10B, the large model

In place of the protocol's MiniMax-M2.5 (user, 2026-12-18), on its large layouts L-D4 and L-D2 and its large-model grids;
no S-D8. Same architecture as the 35B, larger: 36 linear attention layers of 48, 250 GB of weights, ~34 GB per GPU on L-D4.
Nothing of it has run on the node yet: the smoke campaigns first.

| Campaign | What | Size (estimates) |
|---|---|---|
| E1 `qwen122_smoke`, `qwen122_graphs` (`e1/e1_qwen122.yaml`) | L-D4, c in {64, 256, 512, 2048, 4096}, P in {1000, 4000}, K in {0, 16K, 32K, 64K}, B = 8, with prefill graphs | 10 engines, 83 runs, ~2 h |
| E2 `qwen122_smoke`, `qwen122_full_eager` (`e2/e2_qwen122.yaml`) | L-D2 and L-D4, M in {8, 32, 128}, c in {64, 512, 4096}, prefills eager | 6 engines, 84 runs, ~3.7 h |

At most 128 requests run at once (256 for the other models), because a request needs state slots (75 MB each at attention
TP 2, 38 at TP 4) and the weights leave less room. On L-D4 at c = 4,096, SGLang's own memory reserve would leave too few:
those engines set `--mem-fraction-static 0.74`.

## E1b: propagation to the other replicas

How much of a prefill chunk's cost Δ reaches the replicas that do not run it, and why (PROTOCOL.md "E1b", the
bridge to H2): E1's injections repeated on S-D2, S-D4 and S-D8, the small model only (the protocol's L-D2 and L-D4 are
later work). Every replica decodes B_r = 8 requests per GPU at K_d = 16K (B_r = 32, 16, 8: E2's population, H2's
equal load per GPU), each pinned to its replica. Replica 0 alone receives the append-prefills of P new tokens after K
cached ones, ⌈P/c⌉ chunks on consecutive forwards, paced as in E1 (settle 16 forwards, ≥32 decode-only ones for
T_dec, 24 between injections, each held by the forward gate until its forward). `e1b/e1b.yaml` holds the grids,
`e1b/plan.py` the engines and runs, `e1b/run.py` the driver, `e1b/windows.py` the trace reduction, `e1b/summarize.py`
the analysis.

**What it measures.** The step log (`ivsg/steplog.py`) times every forward on every replica: Δ_r, the time a chunk
forward takes over a decode-only one, for the active replica and for the others (their mean and max), their ratio, W per
prefill, TTFT, and the TBT of the other replicas' decodes during an injection. SGLang launches a forward before it handles
the result of the one before, so an eager chunk's slow launch falls in the iteration before it, on every replica, as all
of them run eagerly if one must. Hence Δ, the ratio and the fits are in GPU time, a forward's own; W, TTFT, the longest
iteration and TBT, in wall time, count the first chunk's launch (`launch_act`, `launch_oth`) too. Without GPU times in the
step log Δ is in wall time, and the summary says so. The log also records each rank's graph mode
(decode graph, prefill graph, eager) and padded rows. In this SGLang build a chunk on one replica takes the decode
graph from every replica: the decodes run as 1-token extends in the prefill graph (or eager), MAX_LEN-padded to the
chunk's rows, which is where the lost graphs and the padding come from.

**The barrier split.** The last injection of each run is traced (GPU kernels, every rank): a profile window of 6
forwards before its first chunk, its chunks and 4 after. When the engine stops, the driver reduces each window to
per-rank, per-forward costs (`analysis/traces.py`, E2's split) in `trace_costs.jsonl`. It then deletes the traces, but
keeps those of a window that failed to reduce (`keep_traces: true` keeps them all). For each chunk forward and other
replica, against that replica's decode-only forwards in the window:
- **wait**: the change in its time at the MoE gather and combine, waiting for the slowest rank's compute;
- **graph**: the change in its own pre-barrier work for the same decodes, without its decode graph (lost CUDA
  graphs, with the padded rows' own work in MAX_LEN);
- **padding**: the padded rows' share of the expert phase and its transfer, an upper bound (linear in rows), at most
  the change in that phase;
- **expert**: the rest of that phase's change, the chunk's tokens on this GPU's experts (a lower bound);
- **other**: the remainder of Δ (LM head, sampling; host time too if Δ is in wall time).

It also gives the active replica's pre-barrier latency (own work) and the imbalance max / mean of the ranks' own work.
The profiler's overhead on Δ is reported per cell; the untraced injections give the step-log statistics and the fits.

**Engines.** One per (layout, batching, c): a mixed chunk needs a budget of c + B_r per replica
(`--chunked-prefill-size` d(c + B_r)). The rest is E2's ("Engine" above). The readback fails if replica 0's KV pool
cannot hold its population, one injection and its context (~600K tokens on S-D2, ~334K on S-D4, ~201K on S-D8), or
another replica's its population. Each engine start first runs an unmeasured warm-up at the largest K (JIT
compiles, allocator growth).

| Campaign | Grid (8 decodes per GPU, K_d = 16K, mixed, P = 2,000) | Size (estimates) |
|---|---|---|
| `smoke` | S-D2, S-D4, S-D8; c = 512; K ∈ {0, 64K}; 2 injections per run | 3 engines, 6 measured runs (6 traced), ~0.3 h plus ~10 min of JIT compiles at the first start |
| `small` | S-D2, S-D4, S-D8; c ∈ {64, 512, 2048}; K ∈ {0, 32K, 64K}; 3 injections per run | 9 engines, 27 measured runs (27 traced), ~0.9 h |
| `moe_smoke` | S-D4; c = 512; P = 4,096; K = 32K; m ∈ {1, 4} replicas prefilling together; 2 injections per run | 1 engine, 2 measured runs (2 traced), ~0.1 h plus the JIT compiles |
| `moe` | S-D4, S-D8; c ∈ {64, 128, 256, 512, 1024, 2048}; P = 4,096; K = 32K; m ∈ {1, 2, 4, 8} up to d; 3 injections per run | 12 engines, 42 measured runs (42 traced), ~1.3 h |

| Command | What it does |
|---|---|
| `python3 -m agentic_prefill.e1b.plan small` | the plan: engines, runs, trace windows, KV need, time estimate (CPU only, anywhere) |
| `bash agentic_prefill/native/e1b_run.sh smoke` | **first**: the three layouts, detached (`--foreground` keeps it in the terminal) |
| `bash agentic_prefill/native/e1b_summarize.sh smoke` | its summary (reduces any window the driver left) |
| `bash agentic_prefill/native/e1b_run.sh small` | the small grid, detached; the same command resumes it (finished runs skipped) |
| `tail -f $IV_DATA/native/results/e1b/<campaign>/driver-*.log` | progress: one line per run, one per engine's trace reduction |
| `bash agentic_prefill/native/e1b_run.sh moe_smoke`, then `moe` | the MoE phase against c and m ("The MoE phase", below), resumed the same way |
| `bash agentic_prefill/native/e1b_stop.sh` | stops the driver and its server; the run in progress is rerun on resume |
| `bash agentic_prefill/native/e1b_summarize.sh small` | `chunks.csv`, `injections.csv`, `cells.csv`, `barrier.csv`, `fits.csv`, `moe.csv`, `moe_forwards.csv`, `summary.txt` |

`e1b_run.sh` refuses to start while an E1, E1b, E2, E3 or z-grid driver or an SGLang server of the user's runs.

Type back the whole `summary.txt` (`$IV_DATA/native/results/e1b/<campaign>/`; the CSVs stay on the node; for `moe`, down to "the propagation from"
is enough, with its last lines if runs are missing). It holds:
- the MoE phase per cell (layout, c, m), below;
- propagation per cell (layout, c, K): T_dec, Δ of the active replica and of the others, their ratio, the first chunk's
  launch on both, then on the others the longest iteration's added time, W, W / T_dec and the gaps over the gap target
  5 T_dec;
- latency per cell: TTFT, and the TBT of the other replicas' and of the active replica's decodes, mean / p50 / p75 /
  p99 / max;
- the graph and padding modes of the chunk forwards, and the padded share of their gathered rows;
- the barrier split per cell (sampled: the traced injections), with the active replica's pre-barrier latency, the
  imbalance and the profiler's overhead;
- E1's cost model Δ = a + γc + δc(K_j + c/2) + ηK_j, fitted per layout for Δ_active and for Δ_other;
- the runs not measured, each failure, and the trace windows that did not reduce (with their errors).

### The MoE phase: the router against the chunk size, the MoE against the aligned prefills

The campaigns `moe_smoke` and `moe` (`e1b/moe_phase.py`; user, 2026-12-16) add one variable to E1b's runs: m, the
number of replicas that prefill together. Each injection is m equal prefills, one per replica from replica 0 on, all
held by the forward gate until the same forward, so their chunks run side by side. m needs no engine of its own: the m
values of a (layout, c) share one start. P = 4,096 is a multiple of every c, so every chunk is full. One K is enough for
the MoE phase, which sees the new rows only.

The table (`moe.csv`; every traced forward in `moe_forwards.csv`) gives per (layout, c, m), m = 0 being decode-only:
- **router**: the gate's matrix product, then the softmax and top-k (one kernel);
- **MoE**: the rest of the phase between the gather and the combine, **without the router**; **experts** is its part
  from the sort of the rows by expert on. Every GPU routes all the gathered rows, while the experts' work is spread
  over the 8 GPUs. `moe.csv` has the two together as `moe_phase_ms`;
- **pre_pf, pre_dec**: the pre-barrier latency of a replica that prefills, and of one that only decodes: its own work in
  each layer up to the gather. **The router is not in it**: SGLang gathers, then routes (`models/qwen3_moe.py`:
  `ffn_boundary.prepare`, then `mlp`: gate, top-k, experts). The summary checks this on every traced forward; if it
  finds a router kernel before a gather it says so and adds the two latencies without it (`pre_pf-r`, `pre_dec-r`);
- **iter**: one forward's latency (its GPU time and a decode-only forward's host time), and **e2e**: a prefill's
  end-to-end latency, its first chunk's launch included (mean, p50, p75, p99), from the step log of the untraced
  injections;
- **rows | gathered**: the real rows, and those the router and the experts run on.

**The simulated routing does not shorten the router.** `SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS=1` (`configs/engine.yaml`)
keeps the gate and the top-k and overwrites their result with one more kernel (`layers/moe/topk.py` `select_experts`,
then `apply_routing_simulation`). In the October A100 traces (SGLang v0.5.22, d = 4, t = 1, the variable read back as
"1" on every rank; `results/a100/4-sarathi-5`, 32 windows) all three run in each of the 70,272 layer passes: ~0.59 ms
per forward for the router against ~10 ms for the MoE, and 0.07 ms for the overwrite. The router is short because it is
cheap. The summary prints the same check for its own traces. The softmax weighs the 8 chosen experts only, with or
without the variable: the model renormalizes them (`norm_topk_prob`), so the sum over the 128 cancels out.

**Read the MoE against `gathered`, not against m.** In SGLang's prefill graph a chunk forward gathers in MAX_LEN: every
replica's rows are padded to the capture bucket of the largest one, so d × bucket(c + B_r) rows reach the MoE whatever
m. With DP attention the padded rows are not masked (`forward_batch_info.py` `moe_num_token_non_padded` returns None),
so they cost as much as real ones. The prefill graph covers every c of the grid (`memory_hook.py`: its largest size is
`--chunked-prefill-size`). From the code, then, the MoE latency should be flat in m, one prefill alone paying for d:
aligning prefills would save whole MoE phases rather than lengthen one. This is a reading of the code, not yet a
measurement. It would grow with m in an eager forward (SUM_LEN, real rows only).

### Choices the protocol leaves open (change them in `e1b/e1b.yaml`)

- **Model and layouts**: Qwen3-Coder-30B-A3B-Instruct on S-D2, S-D4 and S-D8; the large model's L-D2 and L-D4 later.
- **Load**: every replica decodes 8 per GPU at K_d = 16K, so that only the injection differs between replicas.
- **Grid**: mixed batching only (`batching: [mixed, separate]` adds SGLang's prefill-only batches), P = 2,000.
- **Traces**: one injection per run, so that the profiler does not touch the others; GPU activity only.
- **Padding**: bounded, not measured: a kernel's cost on its padded rows is not in the traces.

Not done yet: the large models, the separate batching, and a fit of the split's parts against (c, K).

## E3: alignment policies under agentic load

PROTOCOL.md "E3" (H2, H3), step 3 of its schedule: the small model on S-D4 only, ATOM's port in SGLang rather than
ATOM itself. The factorial: batching {separate, mixed} × alignment {none, SGLang's PrefillDelayer, the ATOM port, the
ATOM port with its DP prefill cost balancing}, each delayer at the settings a campaign lists. The load is TraceLab coding-agent sessions: they arrive as a Poisson process
of rate λ (sessions/s), and within a session each turn is issued closed loop, once the previous turn's last token has
arrived plus its recorded tool time. `e3/e3.yaml` holds the arms, the workload, the campaigns and the targets;
`e3/sessions.py` the workload; `e3/plan.py` the engines and runs; `e3/run.py` the driver; `e3/metrics.py`,
`e3/trajectories.py`, `e3/summarize.py` and `e3/figures.py` the analysis.

**Workload** (`e3/workload/`: thunderagent-replay's TraceLab v0.0.2 session file, sha256 checked, with its report;
8,395 sessions):
- Every session starts from a pre-warmed 32K context (the protocol's "Regime" option). It is a mock prefix at its
  first turn only, so a context evicted later is computed again. Its first 8,571 (Claude Code) or 3,072 (Codex) tokens
  are the same for every session of the source: the system prompt and tool schemas.
- Turn j brings P = min(new tokens, 4,000) and O = min(output, 4,096). Its prompt is the previous prompt, the ids the
  engine returned, and P new ids, so the radix cache serves the whole previous turn.
- A session ends before its first turn whose cached context passes 100K (`max_cached_tokens`).
- Result (`python3 -m agentic_prefill.e3.sessions`): 13.6 turns per session on average; P median 804, mean 1,548
  (22% at the 4,000 cap, every first turn among them); K median 54K, p90 83K, 30% of turns past 64K; O median 212,
  mean 456.
- Session i of a run is pinned to replica i mod 4.
- One seed gives the same sessions, arrivals (scaled by 1/λ) and token ids in every arm and at every λ, so comparisons
  are paired.

**A run**: the cache flushed, 10 min of warm-up, 10 min measured (the turns issued in it; user, 2026-12-17; the
protocol's 3 + 5 min before, when the sessions were still filling the engine), then the replay goes on until
every measured turn has ended (≤ 3 min; a turn still running then is censored), then everything is aborted. During the
warm-up, turns follow a reference schedule: the previous turn's reference issue, plus a reference TTFT + (O − 1)
reference TPOT, plus the tool time, and never before the previous turn has ended. A session's first turn past the
warm-up waits for both its closed-loop time and its reference time; later turns are closed loop. No turn is issued
before the window that the reference does not place there, and the sessions that ran ahead do not all start at the
window's opening. So every arm of a (seed, λ) has issued the same turns when the window opens (the protocol's "same
requests alive at end of warm-up"). Turns the previous one's end pushes past the warm-up are
counted (`spilled`) and not measured. The pilot (closed loop from the start) measures the reference times.

**Per engine start**, before its runs, two steps run:
- the T_dec probe: one request decoding alone after a 32K prefix. S_gap = 5 T_dec, the protocol's default.
- the engine warm-up: 60 s of sessions, not measured, for JIT compiles.

**Whether an engine holds a load** (`analysis.overload`, `metrics.load_metrics`), without a latency target. It does not
if over a quarter of the sessions started pile up, or if over 10 requests wait for admission when the window closes.
This is the criterion of thunderagent-replay's sweeps, made to work in a short run:
- The simulator takes the slope of the active sessions over hours. Over 10 min, that slope is mostly the luck of the
  draw: seed 0's sessions give +0.18 to +0.20 at 0.168/s on an engine without any load effect. So the slope of the same
  sessions at a constant pace, the run's own during its warm-up, is subtracted.
- In simulated runs of 10 + 10 min (separate-none, 184 runs) it flags, at c = 512, 0 of 72 runs up to 0.17/s, 10 of 12
  at 0.24 and all above; at c = 4096, 0 of 32 up to 0.14/s, 6 of 8 at 0.17 and all above.
- **What it cannot see:** an overload that takes longer than the run. Simulated over 2-3 h, the same engines hold 0.15/s
  or more (c = 512) and 0.10 (c = 4096), roughly two thirds of what they hold for 20 min: past that, the active sessions'
  contexts slowly outgrow the KV pools, and then all collapses. A knee here is a 20 min knee.

Every run reports it: active sessions at the window's start and end, pile-up, requests waiting (LOAD in the summary).

**Targets** (`analysis.targets`): a turn meets one if its TTFT ≤ S_first(P) = 1 s + 0.5 ms·P and the 99th percentile
of its own gaps ≤ 5 T_dec. Two looser pairs check that the ranking holds. Γ is the λ where the share of measured turns
meeting the strict target crosses 0.95, per GPU.

| Campaign | What | Size (estimates) |
|---|---|---|
| `smoke` | separate-atom and mixed-none, c = 512, one short run each (λ 0.2, 30 s + 60 s); fails a run if < 90% of later turns find their context cached | 2 engines, ~15 min |
| `pilot` | separate-none at c = 512 and 4096, the highest and the lowest capacity of `load_sweep`'s engines in the simulator: λ × 1.4 from 0.14/s until one λ is held and the next one is not, then a bisection. Writes `pilot.json`: both knees (the highest λ held), T_dec, the reference TTFT and TPOT | 2 engines, ~3 h |
| `smoke_work_aware` | smoke's short runs on separate- and mixed-workaware, after `native/p2_check.sh`, before `small` | 2 engines, ~15 min |
| `small` | 8 arms (2 batchings × none, sglang-p30, atom-f0.9-t200, workaware-f0.9-t200-w5235), c = 512, λ = 0.6, 0.8, 1.0, 1.2 × the lowest knee, seed 0; S_gap from the pilot's T_dec | 8 engines, 32 runs, ~12 h |
| `load_sweep` | separate-none, mixed-none, separate-sglang-p30, separate-atom-f0.9-t200, separate-workaware-f0.9-t200-w5235 × c ∈ {512, 4096}, and sarathi-tcp-slo at c = 4096 with TTFT objectives of 5 s and 2 s, each at 0.67 and 0.92 × the lowest knee and 1.3 × the highest (every engine overloaded), seed 0. Work-aware and sarathi-tcp-slo were added on 2026-12-18: beside results without them, only their 4 engines run (below), ~4.6 h | 12 engines, 36 runs, ~14 h |
| `sweep` | later: c ∈ {64, 512, 4096} × (separate-none, mixed-none, and under separate batching the delayers' sweeps: SGLang 6/30/150 passes; ATOM fill 0.3/0.6/0.9 × ticks 6/30/200, fill 0.9 only at c = 64; work-aware fill 0.9 × ticks 6/30/200), and sarathi-tcp-slo at c = 4096, at the lowest knee; needs `pilot`, not `small`. Run on 2026-12-16 at the old pilot's 0.026/s, near idle (at c = 512, 98% of the forwards without a prefill): it does not tell the policies apart | 47 engines, ~21 h |
| `smoke_tcp_slo` | `tcp_slo`'s engine with the 5 s objective, one short run (λ 0.4, 60 s + 60 s), after `native/tcpslo_check.sh`: the policy beside the mock prefixes, and its cost model's pass times against the node's. Past 10% (median), correct the model before `tcp_slo` (below). Needs no pilot | 1 engine, ~10 min |
| `tcp_slo` | sarathi-tcp-slo at `load_sweep`'s second load (0.92 × the lowest knee), c = 4,096, TTFT objectives of 5 s and 2 s, beside its references on the same build: mixed-none at c = 4,096 (the paired comparisons') and 512, separate-atom-f0.9-t200 at 4,096. Needs the pilot of 2026-12-17 or later. `load_sweep`'s other loads can be added to its `loads`: the same command then runs only those, ~4 h | 5 engines, 5 runs, ~2.2 h |

| Command | What it does |
|---|---|
| `python3 -m agentic_prefill.e3.plan <campaign> [--pilot <pilot.json>]` | the plan, flags, time estimate (CPU only) |
| `bash agentic_prefill/native/overnight.sh run [--small] [--skip-check] [--skip-qwen35]` | all of it, then E2 on Qwen3.5-35B-A3B, in one detached sequence, ~19 h: the install if needed, `smoke`, `smoke_work_aware`, p2_check on E3's two ATOM arms (each skipped if done), `pilot` (unless one is valid already), `load_sweep`, their summaries and figures; last, `e2_run.sh qwen35_full_eager --config agentic_prefill/e2/e2_qwen35.yaml` (~3.5 h), even if E3 stopped early. That step's code is on branch `hybrid-qwen35`, which the script fetches into a worktree of its own (`$IV_DATA/native/checkouts/hybrid-qwen35`) and checks before it detaches; your checkout stays on its branch. If that p2_check does not pass, `load_sweep_plain` runs in place of `load_sweep`: the same engines with ATOM's delayer without cost gate, interval and queue limit, the settings p2_check passed on 3153ef0dfb. Another build's results, an old pilot and the campaigns that took their loads from it are set aside (renamed) first. `report.txt` in `$IV_DATA/native/results/overnight/<time>/` tells what happened; `overnight.sh stop` ends it |
| `bash agentic_prefill/native/e3_run.sh smoke` | **first**, after E1: two engines, every step of the driver, detached (`--foreground` keeps it) |
| `bash agentic_prefill/native/e3_summarize.sh smoke` | its summary |
| `bash agentic_prefill/native/e3_run.sh pilot load_sweep` | the pilot, then the sweep at its knees, one detached driver; the same command resumes (finished runs and pilot steps are skipped) |
| `bash agentic_prefill/native/e3_run.sh load_sweep --accept-other-build` | the work-aware arm beside a `load_sweep` measured on 83c3d06119 (the night of 2026-12-17): the finished runs are kept; work-aware's 6 and sarathi-tcp-slo's 6 run, ~4.6 h. `weekend.sh` does it after the checks of both policies. The flag is needed because the builds differ (`native/native.yaml` tells how: the other arms run alike). Not `overnight.sh run`, which sets another build's results aside and runs the whole campaign again |
| `bash agentic_prefill/native/e3_run.sh smoke_tcp_slo`, then `tcp_slo` | sarathi-tcp-slo. `tcp_slo` takes its load from the `pilot.json` there is, the overnight sequence's, though an earlier build measured it |
| `tail -f $IV_DATA/native/results/e3/driver-*.log` | progress: per run, its measured turns, active sessions, pile-up, held or OVERLOADED, TTFT p90, TBT p99, hit share |
| `bash agentic_prefill/native/e3_stop.sh` | stops the driver and its server; the run in progress is rerun on resume |
| `bash agentic_prefill/native/e3_summarize.sh pilot` (then `load_sweep`) | `summary.txt`, `runs.csv`, `digest.csv`, and the agentic metrics' `thoughts.csv`, `trajectories.csv`, `thought_bins.csv`; for `smoke_tcp_slo` and `tcp_slo`, `plans.txt` too |
| `bash agentic_prefill/native/e3_figures.sh load_sweep [--install-matplotlib]` | the figures, `<campaign>/figures/*.png`, drawn on the node; then `digest.csv` printed. Works on the results of `sweep` too |

`e3_run.sh` refuses to start while an E1, E2, E3 or z-grid driver or an SGLang server of the user's runs (E1's
scripts refuse while E3 runs, too). Only a few KB of text leave the node: send back `digest.csv`
(`$IV_DATA/native/results/e3/<campaign>/`, a row per run, ~6 KB for `load_sweep`; `summarize.py` `DIGEST_COLUMNS`), and
`plans.txt` of a campaign with sarathi-tcp-slo (PLANS below, ~1 KB a run). The whole `summary.txt` beside it holds:
- the pilot: per engine, λ → held or overloaded, and the knee;
- LOAD: per run, the active sessions, the pile-up, the requests waiting, held or overloaded;
- LATENCY: per arm and λ, TTFT, TPOT, normalized latency, e2e and TBT as mean/p50/p75/p99;
- SLO AND FRONT: attainment for the three targets, TTFT p90 against TBT p99 (the protocol's front), TBT p99.9, a
  turn's largest gap, censored and spilled turns, context hit share, the delay at admission (meta_info queue time);
- GOODPUT Γ: per arm and target;
- MECHANISM, from the step log over every forward of the window:
  - f and ρ against H2's f_al and f_un, and the share of forwards with k replicas running a chunk;
  - I_tok and I_work, H3's imbalance, w0 = the work-aware arm's token weight (`analysis.work_weight_tokens`);
  - padding share, CUDA-graph share, iteration p50/p99, the KV peak;
- REALIZED DELAY, per arm with a delayer, from its decision at every scheduling pass of the window: the holds, their
  passes and ms, the ms per held pass, the share of the held passes that ATOM's decode interval held, the share of the
  window held, what released them and how many reached the
  policy's cap, and per turn the ms held before its first token. An engine measured before the step log had ATOM's
  decisions shows "no decision logged";
- PLANS, per sarathi-tcp-slo arm, over every pass of the window (`tcp_slo_log.py`): whether the replicas planned the
  same passes and ran the chunks planned, what let the chunks run, the planning time, the cost model's pass times over
  the measured ones (passes without and with chunks, and these by size), and the factors that would fit the model
  (`refit`);
- PAIRED BOOTSTRAP: each arm against separate-none, or the campaign's `reference_arm` (Δ attainment, TTFT p90, TBT p99
  with 95% intervals);
- TRAJECTORIES, THOUGHTS, PAIRED TRAJECTORIES: the agentic metrics (below);
- the runs not measured and each failure.

`e3_summarize.sh` also writes two tables that stay on the node (`e3/series.py` defines them; they need no rerun, the turn
logs hold all of it): `requests.csv`, a row per turn with its issue and end in the run, TTFT, TPOT, e2e (p), p*, P and P*,
and for a turn cut off the time it had spent; and `series.csv`, the same metrics over the run's time, in trailing windows
of 60 s, with the token gaps as they happen, dP/dP* (the turns still waiting included) and p and P over the reference
arm's on the same thoughts. Their p* needs E1's fit, as `thoughts.csv`'s.

The figures (`e3/figures.py`; none uses a latency target): active sessions over the run; replicas prefilling in the same
forward; forwards with a prefill over the load; what a delayer's holds cost the first token; TTFT p90 against a turn's
largest token gap; TTFT by new tokens; TTFT against throughput; the distributions of TTFT, of the largest gap, of TPOT
and of e2e. From `requests.csv` and `series.csv` (so after `e3_summarize.sh`), a figure per chunk size over the run's time:
each request's TPOT and e2e, an arm per row; their rolling medians and the token gaps as they happen; p/p*, dP/dP* and
P/P*; p and P against the reference arm's on the same thoughts. And the distributions of p/p*, P/P* and of the two ratios
to the reference arm.

Every turn is logged in `turns/<run>.jsonl.gz` (arrival, replica, TraceLab session and row, turn, P, K, O, the
engine's cache hit, every token's time), the protocol's replay log, so a run can be replayed in the simulator later.

### Agentic metrics (`e3/trajectories.py`)

They are the metrics of thunderagent-replay's trajectory views (its `TRAJECTORY_REPLAY.md`, "Trajectory payload
views"), from the turn log alone, so they need no new run. A trajectory is a session; a thought is one of its turns
(h cached, ι new, o output tokens), followed by an action (its tool time).

- **Per thought:** p is its time in the run. p\* = f(h, ι) + μ (o − 1) is its time served alone, the same in every arm:
  - f is E1's chunk cost summed over the prefill's chunks of 512 (`analysis.prefill_chunk_tokens`). It comes from the W
    fit of E1 `small`'s **separate** runs, where a chunk's forward holds the chunk alone. Without that `fits.csv`, the
    summary gives no p\*; the paired ratios do not need it. Past E1's largest context (64K) f extrapolates the fit;
    the summary prints the share of such turns (~30% at the 100K cap).
  - The work-aware arm shares it: a replica that prefills alone is never cut, since the cost target is a mean over the
    replicas that prefill.
  - μ is T_dec, the probe's lone decode.
  - E1 times the engine and E3 the client: f leaves out the request's way to the scheduler (~10 ms per 50K-token
    body). TTFT/f is a little high under ~100 new tokens, equally in every arm.
- **Per trajectory:** P is its LLM time, C its span (LLM plus tool time), P\* and C\* their best efforts.
- **Samples:** the thoughts are the measured turns. The trajectories are the sessions that arrive in the window.
- **Sessions cut off:** the drain waits for the measured turns, not for the sessions, so many trajectories end
  unfinished, the long ones most. The arms are therefore compared over the thoughts that every arm of the same (λ, seed)
  completed, and each arm against separate-none over the thoughts both completed. The share of complete ones is printed.
- **THOUGHTS** also gives TTFT and TTFT/f by new tokens (< 100, 100-1K, ≥ 1K): where a delayer holds small prefills.
  It gives p/p\* with μ_run as well, the run's own decode-only pace, which leaves the average decode batching out of
  the slowdown but differs between arms.
- **PAIRED TRAJECTORIES:** P, C, p and TTFT against separate-none on the same sessions and turns, with neither f nor μ.
- The CSVs use the simulator's column names (`trajectory_table`), times in ms. `a` is the action as it happened for a
  thought of a trajectory, the planned tool time for the others.
- The simulator's tables are on other sessions (no cap on new tokens, up to 196K of context): compare the two only
  after simulating E3's workload.

### E3 on the hybrid models

`e3/e3_qwen35.yaml` (S-D4) and `e3/e3_qwen122.yaml` (L-D4, then L-D2) repeat `pilot`, `small` and `load_sweep`, after a
smoke campaign, under the names `qwen35_*`, `qwen122_*` and `qwen122_d2_*`. Each model and layout has its own pilot, whose
knees set its loads:
`bash agentic_prefill/native/e3_run.sh qwen35_smoke --config agentic_prefill/e3/e3_qwen35.yaml`. What differs from `e3.yaml`:

- **No sarathi-tcp-slo**: its SGLang port refuses a model with recurrent states (and user, 2026-12-18).
- **Hits**: a turn resumes from the last recurrent state saved in the turn before, up to ~320 tokens before its end, so a hit
  that short counts as the whole context (`workload.hit_slack_tokens`).
- **w is an estimate, not a measurement**: 35,000 (35B) and 48,000 (122B), Qwen3-Coder's 5,235 scaled by the models'
  dimensions (the configs have the sums). The cost balancing and the cost gate depend on it: a z-grid on each model would
  measure it.
- **Prefill graphs**: SGLang chooses, as for Qwen3-Coder. A chunk's pass is eager unless every replica has a chunk, so
  aligning the prefills gains that too on these models.

### The weekend

`native/weekend.sh` runs all of it in one detached sequence (user, 2026-12-18); `agentic_prefill/weekend.py` holds the grids
and plans them. The hours are the planners' estimates, with `load_sweep`'s 24 runs of 2026-12-17 and both pilots done:

| Grid | What | Estimate |
|---|---|---|
| `full` | the checks and smokes; `load_sweep`, `sweep`; E4 `repeat`; on the 35B E2 and E3's pilot, `small`, `load_sweep`; on the 122B E1, E2 and E3's three on L-D4, then on L-D2 | ~127 h |
| `cut` | the same without `small` (whose separate arms at c = 512 `load_sweep` has, at other loads) and L-D2's E3, and `sweep` at c = 512 only (plus sarathi-tcp-slo and its references at 4,096), last | ~64 h |
| `cut-first` | `cut`, then what `full` adds to it | ~127 h |

```bash
git fetch && git checkout weekend-60h && git pull             # this repository
git -C ~/sglang-atom-prefill-delayer fetch && git -C ~/sglang-atom-prefill-delayer checkout 933a16b73c
bash agentic_prefill/native/weekend.sh plan --grid cut-first  # the steps and their hours; runs nothing
bash agentic_prefill/native/weekend.sh run --grid cut-first   # checks, then detaches; --hours 60 to stop by itself
bash agentic_prefill/native/weekend.sh stop                   # the same run command resumes
```

Before it, download the 122B (250 GB), which can go on beside the first steps:
`bash agentic_prefill/native/03_download_model.sh <hf endpoint> Qwen/Qwen3.5-122B-A10B`.

A policy whose check fails is left out, a model whose smoke fails is skipped, and the rest runs: `report.txt` in
`$IV_DATA/native/results/weekend/<time>/` says so on its `!!` lines. Read it once the checks and smokes are over, ~3.5 h after
the start. If sarathi-tcp-slo's cost model is more than 10% off, the sequence corrects it itself
(`results/e3/tcp_slo_costs_refit.json`). `report.txt` ends with the files to send back and their sizes.

### sarathi-tcp-slo in E3

The policy runs the decodes in every pass, as the mixed arms do, and plans the replicas' chunks together. It packs them
into passes whose replicas cost the same, and lets such a pass wait until the total wait of its requests equals the stall
it adds to the decodes (ski rental), or until a TTFT objective requires it. Every replica computes the same plan from the
states they exchange at each pass; SGLang's admission still checks the KV. The code is the simulator's policy, checked
pass by pass against it (thunderagent-replay, branch `tcp-slo-port`).

- **Its cost model** (`e3/tcp_slo_costs.json`) holds the simulator's constants for this model on S-D4: measured on 4
  GPUs, carried to 8 GPUs and attention TP 2 by the simulator's scaling rules. Against the node's z-grid fit, a line
  in the chunk's tokens, its time of a chunk before the barrier is up to 17% lower at most sizes, but 34% higher at 1,024
  tokens: the model counts waves of 432 tokens. The MoE and the transfers over 8 GPUs are not measured.
- **If `smoke_tcp_slo` warns** that the pass times are more than 10% off, its `refit` line has the factors that correct
  each part of the model: send back `plans.txt`, so that the corrected file is committed here. Its command:
  `python3 -m agentic_prefill.tcp_slo_log scale agentic_prefill/e3/tcp_slo_costs.json <new.json> latency=...
  prefill=... decodes=... chunks=... tokens=... moe=...`. To check the new file, move `$IV_DATA/native/results/e3/smoke_tcp_slo`
  away (mv) and run the campaign again, since a finished run is skipped; then `tcp_slo`.
- **Mock prefixes**: a session's first turn has its 32K prefix in the cache only from its admission, after the policy
  planned it. `ivsg.mock_prefix` tells the policy that the prefix is cached, so it plans the turn's new tokens alone.

### Choices the protocol leaves open (change them in `e3/e3.yaml`)

- **Model and layout**: Qwen3-Coder-30B-A3B-Instruct on S-D4, E1's and E2's. Fake expert routing:
  `SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS=1` (configs/engine.yaml).
- **Chunk budget**: c per replica in both modes (`--chunked-prefill-size` 4c). A mixed batch counts its decodes
  against it (Sarathi-Serve's token budget, P1's and P2's Sarathi), so its chunk holds c − B_r tokens. At c = 64 a
  mixed replica with 64 decodes or more has no room for a chunk.
- **Routing**: sessions pinned round robin, since SGLang's DP controller is not cache-aware.
- **Knee** (user, 2026-12-17): the load the unaligned engines hold (above), not the one where a latency target's
  attainment crosses 0.95. That pilot found 0.026/s, near idle, whatever the capacity: the pass of one 512-token chunk
  (70-87 ms) is longer than the strict target's gap (5 T_dec, 50 ms), so the target fails once ~1% of the passes carry
  a chunk. E4 keeps the attainment pilot: no prefill ever runs on its decode servers.
- **Resuming**: by engine and run name only, so a campaign refuses to run beside finished runs of another λ or window
  (`run.check_plan`), and a `pilot` beside the steps of the old one: move them away (`overnight.sh` does).
- **ATOM's queue limit** (user, 2026-12-16): 5 s, its agentic recipe's (`max_queue_ms`, off by default): a replica with
  a prefill to admit and a request that arrived 5 s ago releases every replica. An age, not a hold's length: with a
  backlog older than 5 s ATOM's arms no longer coalesce (REALIZED DELAY's `queue_ms` releases). SGLang's delayer has no
  such limit (its `max_delay_ms` is its queue trigger's, off here) and stays as SGLang ships it: past the knee it still
  holds up to its pass cap.
- **ATOM's arms** (user, 2026-12-16): its `interval` policy with a decode interval of 4, its agentic recipe's
  (`recipes/Agentic-Qwen3.5.md`; its default is 0), and the cost gate, on by default in ATOM; the rest at its
  defaults. ATOM runs the gate with cost balancing only; here `atom` has it without (`--atom-prefill-delayer-cost-gate
  on`), so that `atom` and `work_aware` differ by the balancing alone, at each tick cap of `sweep` (6, 30, 200) and in
  `small` (200). The interval protects decode after every chunk
  that ran without decodes: with B chunks, a turn waits 4 (B - 1) more passes for its first token. At c = 64 a turn of
  P = 4,000 takes 63 chunks and 248 protected passes, which alone outlast its strict TTFT target (3 s) once a decode
  pass takes over 12 ms; at 15 ms that holds for 31% of the workload's turns, at 20 ms for 40%. At c = 512 (28 passes) and
  4,096 (none) it holds for no turn up to 33 ms.
- **Batching under a delayer** (`sweep`'s `exclude`; user, 2026-12-16): each delayer under its own system's default,
  separate for both (SGLang's `enable_mixed_chunk`, ATOM's `enable_mixed_prefill_decode`: off). `small` keeps the
  protocol's factorial, both modes under every alignment; the decode interval never arms in its mixed arms.
- **The delayers' caps** (`sweep`; user, 2026-12-16): SGLang's `max_delay_passes` and ATOM's `ttft_max_ticks` bound the
  same thing, the scheduler passes a prefill may be held. SGLang's 6/30/150 are the protocol's 200/1,000/5,000 ms at an
  assumed 33 ms a pass; ATOM's are 6 and 30, matched to SGLang's, and 200, its default, in place of the protocol's
  20/200/400. ATOM also releases on fill, on 10 passes without new work, on a chunked prefill held 100 passes and at 90%
  KV, so its cap is reached less often, and its cap does not count the decode interval's passes: compare the arms by their
  REALIZED DELAY, not their caps. `small` compares each
  delayer at its default, 30 passes against 200.
- **ATOM's fill target at c = 64** (`sweep`'s `exclude`; user, 2026-12-16): 0.9 only. 86% of the workload's turns have
  P ≥ 0.9 c there, so a replica with any prefill nearly always fills its chunk and 0.3 and 0.6 would repeat 0.9's runs
  (P ≥ 0.9 c for 59% of turns at c = 512, 24% at 4,096).
- **sarathi-tcp-slo's settings** (`tcp_slo`): two TTFT objectives, 5 s (the simulator's runs) and 2 s (within the strict
  target's S_first, 1 to 3 s); no TBT cap, as in the simulator's runs; c = 4,096, since the policy sizes its chunks by
  cost and a small budget would do it in its place; a prefill predicted to miss its objective by more than 20% of it has
  no deadline any more (`late_tolerance`, the simulator's default, not tuned), so that a backlog does not end every wait.
- **Context cap**: 100K (user, 2026-12-16), past the protocol's 32K-64K regime. It was 64K before: results from
  before the change are another workload, and a campaign resumes by engine and run name only, so move its old results
  directory away first. E1 measured up to K = 64K: past it, the agentic metrics' f extrapolates its fit. The
  z-grid, whose fit gives w0 (I_work) and the work-aware arm's token weight, goes to 128K.
- **One build per campaign**: a campaign refuses to resume beside finished runs of another SGLang build (the version
  in each engine's readback.json), unless given `--accept-other-build`.
- **Turns within a session** replay prefix_valid's full reuse; resets and compactions (1% of the file's turns) are
  replayed as full reuse with their new tokens capped.

### Future extension: KV in host memory (HiCache)

Not in any campaign yet, and no config turns it on. Past the knee, sessions lose their KV to eviction and recompute it. With
SGLang's HiCache, a copy of every cached token stays in host memory, and a turn whose context left the GPUs reloads it
instead. The question for E3: does an alignment policy still gain, and where does the knee move, once evictions cost a
reload? The settings below were chosen on 2026-12-18, from measurements on this node and runs of the simulator
(thunderagent-replay: `cost-calibration/README.md`, "Copies to and from host memory"; `THUNDERAGENT_OFFLOAD_PLAN.md`).

Flags, over `engine.server_flags`:

| Flag | Value | Why |
|---|---|---|
| `enable_hierarchical_cache` | `true` | HiCache, GPU and host memory only, without a storage backend |
| `page_size` | `64` | SGLang's default, 1, saves 2.6 times slower (below); its HiCache guide also sets 64 |
| `hicache_size` | `112` | GB per GPU: 900 of the node's 1,600 GB over 8 GPUs. ~2.3M tokens per S-D4 replica, 2.5 times its KV pool. Overrides `hicache_ratio`. A host pool must be larger than the GPUs', whose content it duplicates |
| `hicache_write_policy` | `write_through`, the default | KV is copied when it enters the cache, so that evicting it later costs nothing |
| `hicache_io_backend`, `hicache_mem_layout` | `kernel`, `page_first`, the defaults | those measured |

Speeds with them, GB/s per GPU, saving / loading:

| copies | one GPU | all 8, one direction | all 8, both at once |
|---|---|---|---|
| plain copies, the hardware's reach | 26.0 / 26.3 | 10.7 / 12.2 | 8.6 / 5.7 |
| HiCache, pages of 64 | 25.0 / 25.6 | 7.8 / 11.4 | 5.0 / 10.9 |
| HiCache, pages of 1 | 11.0 / 24.5 | 3.0 / 11.4 | 2.5 / 11.2 |

A 100K context (9.8 GB, half on each GPU of an S-D4 replica) then reloads in ~0.43 s. It arrives layer by layer during the
turn's first pass, and the other replicas wait for it at every MoE layer: a stall that an alignment policy does not see.

**Sessions must stay on their replica.** Each GPU's host pool is its own, so a session that moves finds nothing. E3 pins
its sessions, which is enough. Behind sglang-router, raise the time after which it forgets a session from 600 s to an hour
(`--policy sticky --sticky-idle-secs 3600`): in the simulator (8 replicas of one GPU, near saturation) the default made
Sarathi's median slowdown about 2.5 times larger. `--policy session_aware` moves turns under load, which costs their KV.

What to settle first:
- **Pages of 64 or 1.** 64 is the recommendation, but the simulator's pilot found the same slowdowns with the slower saves
  of pages of 1 (it does not count the GPU time of the copies). Pages of 1 would avoid the next two points.
- **References**: the same engines without HiCache, also at `page_size: 64`. The campaigns so far ran with 1.
- **Chunks** that do not finish their prompt are cut to a multiple of 64 tokens (`schedule_policy.py`): a mixed engine's
  chunk of c − B_r tokens loses up to 63, and at c = 64 it cannot start a prefill beside any decode. Leave c = 64 out.
- **`tcp_slo`** cannot run with it yet: the port refuses HiCache, and any page size but 1.
- **The hit check** (`metrics.py`) allows the 64 tokens by which a hit is rounded down, but counts a reload as a hit. The
  share reloaded is in the responses' `meta_info.cached_tokens_details` (`device`, `host`), not recorded yet. The agentic
  metrics' f takes the whole context as already on the GPU, so a reload counts as slowdown.
- **Loads**: above the knee, where contexts outgrow the KV pools. Below it nothing is evicted, and HiCache only adds copies.
- **Mock prefixes** (`ivsg.mock_prefix`) enter the cache directly. Their copies to host memory are untested.
- **Engine starts** take longer: the host pools are pinned first (155 GB took under 29 s in all on this node).

### Not done yet

- The GPU check of the work-aware arm's build (`native/p2_check.sh`, above), and sarathi-tcp-slo's
  (`native/tcpslo_check.sh`).
- ATOM's adaptive policy (phase 3): the protocol sweeps `interval` and `adaptive`.
- Three seeds per load.
- The S-IND control.
- A measured w for the hybrid models.
- I(t) from compute times (kernel traces); the summary gives the work and token imbalance.
- Cache-residency variants: host-memory cache ("Future extension" above), a cap on concurrent sessions. At the knee, the
  sessions' contexts may pass a replica's KV pool. The hit share and KV peak show whether eviction sets the knee.

Tests: `tests/test_agentic_e3.py`. It runs the driver against `tests/fake_engine.py` with its prefix cache on (each
turn's prompt the previous prompt and output, found cached, pinned; the same warm-up in both arms; resume; pilot.json
→ a campaign from the pilot; a failed hit check retried), plus the plans, the workload, the load criterion, the search,
the bootstrap and, where matplotlib is, the figures.
`tests/test_weekend.py` runs `native/weekend.sh` with stand-ins for its drivers and checks.
`tests/test_tcp_slo_log.py` checks the analysis of sarathi-tcp-slo's plans and the refit on synthetic step logs.

## E4: prefill-pool variance

PROTOCOL.md "E4" (H4), step 4 of its schedule: the small model, disaggregated. A configuration is a **cluster** of SGLang
servers on the 8 GPUs, a prefill pool and a decode pool: 1P3D, 2P2D, 3P1D (every server (d, t, e) = (1, 2, 2)) and 2P-D4
(two such prefill servers, one decode server (4, 1, 4)). Each is driven by E3's TraceLab sessions, replayed three ways.
Two questions: does the prefill pool's queue Q_P(t) vary more under the closed loop than under a Poisson control, and what
does each later turn cost in recomputed tokens and bytes sent. `e4/e4.yaml` holds the clusters, the campaigns and the
analysis; `e4/plan.py` the servers and runs; `e4/run.py` the driver; `e4/metrics.py` (every definition) and
`e4/summarize.py` the analysis; `ivsg/pd_log.py` logs each request's arrival and transfer on its prefill server.

**The path of a turn.** The driver sends it to both servers of its session's pair at once, as SGLang's routers do (sessions
are spread over the pairs round robin, no router). The decode server allocates the KV, the prefill server computes what its
cache lacks and sends the KV, the decode server streams the output. The KV goes through **Mooncake's transfer engine over
the node's NVLink** (`MC_INTRANODE_NVLINK`, SGLang's `INTRA_NODE_NVLINK` memory pool).

From SGLang's source at the pinned commit, two of the protocol's "Checks before running":
- decode servers keep no prefix cache between turns unless `--disaggregation-decode-enable-radix-cache` is given, so each
  turn's whole context is sent again (the `decode_cache` campaign measures both);
- the previous output never reaches the prefill server's cache, so each later turn computes it again, with its P new tokens.

The third, whether the KV does go over NVLink, only the node tells. At every cluster start the **link probe** times a 96K
context from each prefill server to each decode server, and refuses the cluster below 10 GiB/s per GPU
(`engine.min_link_gb_s`).

**The three replays** (the cache flushed before each; 3 min of warm-up, 5 min measured, then at most 3 min for the measured
turns to end):
- `closed`: E3's sessions. A turn is issued once the previous one's last token has arrived, plus its tool time.
- `open`: the same sessions and arrivals, every turn at its original offset in the trace, whatever became of the previous
  one (Crossflow's method). `e4/recorded_times.py` extracts the durations of the recorded calls; 235 of 138,068 turns
  have none and take the median, 5.2 s.
- `poisson`: the closed run's own requests as single turns: as many, in the same order, each with the context, the computed
  tokens and the output length it had, on the same pair. Only the arrival times are redrawn, uniformly within the warm-up
  and within the window, which is a Poisson process given its count. So the control differs from the closed loop by its
  timing alone (the protocol's note under "Replay modes").

| Campaign | What | Size (estimates) |
|---|---|---|
| `smoke` | 2P2D and 2P-D4, the three replays at λ 0.2 (30 s + 60 s); fails a run if < 90% of later turns find their previous prompt on the prefill server | 2 clusters, ~30 min |
| `pilot` | 2P2D closed loop: λ doubled from 0.2/s until attainment (E3's strict target) drops below 0.95, then 2 bisections. Writes `pilot.json`, the knee | 1 cluster, ~30 min |
| `first` | the part of `small` that tests H4 on one cluster: 2P2D, closed and poisson, at the 4 loads | 1 cluster, 8 runs, ~1.3 h |
| `small` | the protocol's grid: 4 clusters × λ = 0.6, 0.8, 1.0, 1.2 × the knee × 3 replays, seed 0 | 4 clusters, 48 runs, ~7.7 h |
| `repeat` | `small` with seed 1 | 4 clusters, 48 runs, ~7.7 h |
| `decode_cache` | 2P2D closed loop with and without the decode servers' prefix cache, at 0.6 and 1.0 × the knee | 2 clusters, 4 runs, ~50 min |

| Command | What it does |
|---|---|
| `python3 -m agentic_prefill.e4.plan <campaign> [--pilot <pilot.json>]` | the servers, runs and time estimate (CPU only) |
| `bash agentic_prefill/native/01_install_sglang.sh` | once, after this checkout is pulled: checks that `pd_log`'s hook targets exist in the installed SGLang (the wheel is not rebuilt) |
| `bash agentic_prefill/native/05_install_mooncake.sh` | once: Mooncake in SGLang's venv; names the host libraries to install, if any |
| `bash agentic_prefill/native/04_tune_moe.sh --ep-size 2` (then `4`) | optional, ~25 min each: the fused MoE's tuned config at E4's EP sizes; without it the MoE is slower and each server warns |
| `bash agentic_prefill/native/e4_run.sh smoke` | **first**: every step of the driver, the links included |
| `bash agentic_prefill/native/e4_run.sh pilot first` | the pilot, then `first` at its knee, detached; the same command resumes |
| `bash agentic_prefill/native/e4_summarize.sh first` | H4 on 2P2D, with its noise, before the rest of the grid |
| `bash agentic_prefill/native/e4_run.sh small` | the 40 runs of the grid `first` did not do (~6.5 h) |
| `bash agentic_prefill/native/e4_run.sh repeat decode_cache` | the second seed, the decode servers' cache |
| `bash agentic_prefill/native/e4_stop.sh` | stops the driver and its servers; the run in progress is rerun on resume |
| `bash agentic_prefill/native/e4_summarize.sh small repeat` | both campaigns as one: `runs.csv`, `summary.txt` in the first |

**`first` is not redone by `small`.** Its 8 runs are `small`'s own, under the same names in the same directory
(`results/e4/small/`), so `small` skips them, as a resumed campaign skips its finished runs, and `e4_summarize.sh small`
reads them all as one grid. It starts 2P2D again for its 4 open runs only. This holds as long as a run is the same
experiment: if the knee (`pilot.json`), the durations or the workload changed in between, `small` refuses to start, and says
which. It does not see a change of the engine, so tune the MoE before `first`, or after the whole grid, not in between. To
lengthen the windows after `first`, give them a campaign of their own name.

Type back the whole `summary.txt` (`$IV_DATA/native/results/e4/<campaign>/`, `small/` for `first`). It holds:
- H4: per cluster, λ and seed, the CV of Q_P(t) closed / control, the protocol's verdict (falsified within 10%), and the
  noise of that ratio (below). "past capacity", no verdict, where the control was offered more tokens than the pool could
  compute in the window (load ≥ 1): it piles up while the closed loop slows itself down;
- QUEUE: Q_P(t) in tokens and in requests, every 100 ms: mean, CV, CV around the linear trend, p99/p50, share of time
  empty, drift, autocorrelation at 1, 10 and 60 s;
- ARRIVALS: D(w) at w = 1, 10, 60 s, and over what independent arrivals of the same sizes give (1 = Poisson);
- DEMAND: r*(w), and the share of windows missed by more than 25%, by the cluster's own ratio and by the best static one;
- ROUND TRIP: per later turn, tokens recomputed, GiB sent, transfer time;
- STAGES, LATENCY, LINKS, the runs not measured and each failure.

**Read the verdict with its noise.** The CV of a 5-minute queue is itself random. In a simple queue model fed with these
sessions (two first-come-first-served prefill servers, 24 seeds), two Poisson controls of the same requests differ by more
than 10% in 0, 7 and 18 cases of 24 at 0.3, 0.66 and 0.88 of the pool's capacity. So at the higher loads one run falls on
either side of the protocol's 10% by chance. The summary gives each ratio its noise, from redrawing the control 40 times
through such a model at the run's measured speed. If the noise is not well below 0.1 where it matters, more seeds or longer
windows (`pacing.measured_s`) are needed, not another reading of the same runs.

### Choices the protocol leaves open (change them in `e4/e4.yaml`)

- **Q_P(t)** counts every token that has reached the prefill server and is not computed yet, the running chunk included,
  and the requests waiting for their decode server to allocate KV (STAGES shows how many do): past its KV capacity, the
  decode pool also fills the prefill queue.
- **Chunk budget**: 8,192 per replica, SGLang's default. A later turn computes at most 4,000 + 4,096 tokens, one chunk.
- **Knee**: 2P2D's under the closed loop; the other clusters run the same λ, so that they are compared at equal demand. 1P3D
  may then be past its capacity, and its queue grow over the window: read `drift` and the detrended CV.
- **r\*(w)** needs the GPU time per token of each pool: measured over the campaign's runs, for decode at its cheapest
  run (the largest batches).
- **Transfer**: Mooncake, SGLang's default backend. NIXL is the fallback (`transfer.backend: nixl`, not installed or tried).
- **Expert routing and sessions**: E3's, with its 100K context cap.

### Not done yet

- Anything on a GPU. The driver and the analysis are tested against fake servers only. The smoke campaign tells whether
  Mooncake uses NVLink on this driver, whether the staging buffer works over it (2P-D4, whose pools differ in attention
  TP), and whether mock prefixes are sent like computed ones.
- HiCache with the decode servers writing their KV to it (`--disaggregation-decode-enable-offload-kvcache`): the prefill server
  would load the previous output instead of computing it again, which removes H4's recomputation. A later variant,
  with E3's HiCache settings ("Future extension" there); SGLang needs the same `--page-size` on both sides.
- More than two seeds; the large models (L-PD).

Tests: `tests/test_agentic_e4.py` (the plans, the metrics on cases worked by hand, the driver against fake prefill and
decode servers in the three replays, resume, `first` then the whole grid, finished runs of other settings refused, a pilot
and a campaign from it, a slow link refused, a server that does not start) and `tests/test_pd_log.py`.

## Z-grid: is the pre-barrier latency bilinear in (context, chunk)?

The pre-barrier latency z of a chunk of c new tokens after π cached ones is a worker's own time before the
iteration's barrier (the MoE dispatch): its attention and its per-token work. The question: at long enough π, is
z = a + b c + e π + f c π, the causal attention's c² term marginal? Then a shift δz between two chunks at one π is
proportional to their δc (slope b + f π), and between two contexts at one c proportional to δπ (slope e + f c).
`zgrid/` answers it on one grid (`zgrid/zgrid.yaml`: π ∈ {0, 2K, 4K, 8K, 16K, 32K, 64K, 128K} × 14 chunk sizes from
64 to 4096), from the simulator's cost model and on the node, with the same CSVs and plots. The asked view is
|z₁ − z₂| (x) against |c₁ − c₂| (y), every pair of chunks at one π, on linear axes. Each π's line is its pairs'
two-segment fit: two rays through the origin joined at a knee, δz = s₁ δc up to it and s₂ beyond, the knee placed by
least squares. Proportional shifts make one straight ray, s₂ / s₁ = 1; a c² term bends it outward (s₂ > s₁). A second
row zooms in on π ≤ 8K, whose shifts the long contexts' scale squeezes against the y axis. The dual view is
|π₁ − π₂| with iso-c lines (zoomed on c ≤ 512). `*_z_vs_c.png` shows z itself against c, a line per π (zoomed
likewise, and a third row on every π at c < 512; on the node, the simulator's z on the same cells dashed), and a last plot the causal kernel's share of z
against π.
`zgrid/bilinear.py` holds the analysis: pairs, slices, the bilinear and two-segment fits, and the plots.

### From the simulator

`python -m agentic_prefill.zgrid.simulate` (dev box: numpy, matplotlib, `~/thunderagent-replay`; ~5 s) evaluates
`CostModel.pre_barrier_latency([(c, π)], [])`, one chunk alone in its batch, at each layout with both A100 fits (the
wave law, current, and the pairs law, the pod's), carried by `for_deployment`. It writes `zgrid/sim/`: `sim_grid.csv`
(z and its parts: the cached-prefix kernel, the new-token causal kernel, γ c, the attention-TP collectives),
`sim_pairs.csv`, `sim_slices.csv`, `sim_fits.csv`, `sim_segments.csv`, `summary.txt` and the plots `sim_<law>_*.png`. Fit over π ≥ 8K
(thunderagent-replay bf35c0e, whose cost model is main's):

| Law, layout | bilinear fit: R², \|rel err\| median / max | δz vs δc at one π ≥ 8K, off proportional: median / max | δz vs δπ at one c: median / max | causal kernel / z, max at π ≥ 8K / ≥ 32K |
|---|---|---|---|---|
| wave, S-D8 | 0.982, 6.0 % / 38.5 % | 8.8 % / 530 % | 0.1 % / 174 % | 16.8 % / 5.9 % |
| wave, S-D4 | 0.971, 5.4 % / 37.6 % | 10.7 % / 1105 % | 0.2 % / 426 % | 15.1 % / 6.7 % |
| wave, S-D2 | 0.969, 3.7 % / 30.3 % | 12.7 % / 237 % | 0.4 % / 426 % | 13.5 % / 9.3 % |
| pairs, S-D8 | 0.9994, 1.2 % / 13.3 % | 3.0 % / 18.4 % | 0 / 0 (exact) | 20.1 % / 7.6 % |
| pairs, S-D4 | 0.9995, 1.1 % / 11.4 % | 2.9 % / 16.8 % | 0 / 0 | 18.2 % / 7.4 % |
| pairs, S-D2 | 0.9995, 1.0 % / 9.3 % | 2.7 % / 14.3 % | 0 / 0 | 15.4 % / 6.8 % |

The two-segment fits (`sim_segments.csv`), s₂ / s₁ over the levels: the pairs law 1.02-1.22 along c at π ≥ 8K (its
c² term) and 1.00 along π; the wave law 0.50-1.19 along c (the staircase, below) and 0.42-0.98 along π, its knee at
δπ = 4K. z rises faster below π = 4K, most at small c (c = 64 at t = 4: +0.67 ms per 2K up to 4K, +0.08 ms from 4K
to 8K).

- **Claim 2, δz ∝ δπ at one c, holds.** It is exact in the pairs law. In the wave law it holds to a median of 0.1-0.4 %;
  its maxima are pairs of small c next to π = 0, where FlashInfer's KV split changes.
- **The causal (quadratic) term is marginal at long context in both laws.** From π = 32K it is at most 6-9 % of z (c =
  4096), and it falls as c/π: in the pairs law it is α c / 2β π = 0.74 c / π of the cached-prefix attention.
- **Claim 1, δz ∝ δc at one π, holds in the pairs law** to within that term. **The wave law adds a staircase that does
  not fade with π.** Each wave of the prefix kernel's CTAs (108 SMs) walks the whole prefix, so z steps up by a whole
  walk where the chunk's CTAs open a wave, and stays flat between steps. At t = 1, π = 128K: z = 223 ms at c = 384-432,
  442-447 ms from 448 to 864, 666 ms at 896. Steps come every wave unit (432 tokens at t = 1, 864 at t = 2, 1728 at
  t = 4; `CostModel.wave_chunk_unit`, the simulator's `--align-chunks`), with KV-split steps below it. So δz ∝ δc holds
  between wave-aligned chunk sizes, while an off-aligned chunk sits up to 30-38 % above the bilinear fit. That gap
  grows with π, since a step costs β_wave π. The grid's 384 | 448 and 832 | 896 straddle these steps, so that the node
  says whether the real kernels have them. P2's calibration fitted the wave law within ~5 % at H = 32K and 128K, so
  the steps are likely real.

### On the node

| Command | What it does |
|---|---|
| `bash agentic_prefill/native/zgrid_run.sh smoke` | **first**: every layout's engine and trace split on 6 cells, one repeat, ~20 min (estimate) |
| `bash agentic_prefill/native/zgrid_summarize.sh smoke` | its summary |
| `bash agentic_prefill/native/zgrid_run.sh full [--layouts S-D8]` | the grid: 112 cells x 2 repeats per layout, ~20 min per layout (estimate); the same command resumes it |
| `tail -f $IV_DATA/native/results/zgrid/<campaign>/driver-*.log` | progress: one line per engine start |
| `bash agentic_prefill/native/zgrid_stop.sh` | stops the driver and its server |
| `bash agentic_prefill/native/zgrid_summarize.sh full` | the CSVs, the plots, `summary.txt`, `grid.txt` |

A failed run restarts its layout's engine for the cells left, up to 3 failed runs per layout. The cell in progress
then runs last, and after a second failure it is left for a rerun of the campaign, so a cell that crashes the server
costs no other cell. The driver's log prints each failure's cell and server.log's lines on it.

Type back the whole `summary.txt`. After the layouts it lists the cells not measured and each failure: its engine
start, its cell, the driver's error and server.log's lines on it (the first traceback, the out-of-memory, CUDA, NCCL
or watchdog lines). The plots and CSVs
stay on the node, in `$IV_DATA/native/results/zgrid/<campaign>/`: `measured_dz_vs_dc.png` is the asked view, with
the simulator's two-segment fits on the same cells dashed. `measured_dz_vs_dc_signed.png` is the same view with
signed differences, z₁ − z₂ against c₁ − c₂, each pair in both orders and its fits through the origin both ways: a
pair whose larger chunk ran faster falls in the upper-left quadrant (and, mirrored, the lower-right). To redraw them on the dev box, paste back `grid.txt` (the medians, 3 lines per π
and layout) and run `python -m agentic_prefill.zgrid.summarize --from-grid grid.txt --out <dir>`. The plots need
matplotlib, which SGLang's venv may lack: without it the summary says so, and the CSVs and `grid.txt` are written all
the same.

What a cell measures (`zgrid/run.py`'s docstring):
- **Engine.** One engine per layout: E2's flags, separate batching (SGLang's default), and a per-replica chunk budget
  of 4096, so every injection is one chunk. Every c of the grid is a prefill CUDA-graph capture size, so the chunk's
  rank runs no pad rows. S-D8 runs at `--mem-fraction-static 0.5`, E2's (`zgrid.yaml`
  `engine.mem_fraction_static_by_engine`): SGLang's own, 0.351 there, leaves ~5 GB of KV margin on free GPUs.
- **Cells.** P2's cells driver (`client/inject.py` `run_cells`) runs one cell per (π, c): E2's decode population on
  every replica but replica 0, then profiled injections on replica 0 (a mock prefix of π tokens, c new ones). Replica
  0 holds nothing else, so the chunk is alone in its batch (P2's I-split); the other replicas keep the forwards
  running. The injection's admission gate opens at a forward its release file names, 4 past the step log's latest
  (`ivsg/admission_gate.py`), so every process of replica 0's attention-TP group admits it in the same pass. Opened
  by the file's mere appearance, it once landed between their walks of the waiting queue at S-D2, and SGLang failed
  ("negative dimension -4064" in `ForwardBatch._pad_inputs_to_size`; smoke, 2026-12-10).
- **z.** The chunk forward's worker cost A_w on replica 0's first GPU (`analysis/traces.py`): per layer, from its first
  kernel to its gather's start, summed.
- **Kernels.** The new-token causal part is FlashInfer's ragged prefill kernel, the cached-prefix part the paged one.
- **Modes.** The graph and padding modes come from the step log.
- **Traces.** Each window's traces are deleted once reduced (`keep_traces` keeps them). A window that does not split
  keeps them for `native/trace_census.sh`, and the summary counts it.

At attention TP t > 1, A_w ends where the attention-TP group's reduce-scatter starts. The simulator's z includes that
collective (`attn_tp_transfer`, estimated: 1.58 ms + 0.0034 ms x (1 - 1/t) per token, linear in c), so its dashed
lines sit slightly above the measured ones there.

Tests: `tests/test_zgrid.py` runs the driver against `tests/fake_engine.py`, with synthetic traces of a known
bilinear z that the reduction and the fit must recover. It also covers a resumed campaign, a failed run that
restarts its engine for the cells left, a window that does not split, and the `grid.txt` round trip.
