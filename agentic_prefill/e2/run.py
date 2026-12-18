"""E2's driver (e2.yaml, plan.py): a campaign's engines in order, each started, read back, warmed up, its runs
run, then stopped. In SGLang's Python, from the checkout: in the container (e2/run_on_node.sh starts it) or in the
native environment without Docker (native/e2_run.sh, which passes the last two options):
    python -m agentic_prefill.e2.run <campaign> [--config agentic_prefill/e2/e2.yaml] [--results-dir /workspace/results/e2]
        [--moe-config-dir <node.yaml moe_config_dir>] [--sglang-version <configs/engine.yaml sglang_version>]

A run: a fresh population of B_r decodes per replica at K_d, pinned (mock prefixes, ivsg.mock_prefix), settled; then
each round places one injection per replica, P new tokens after the replica's shared context of K tokens, pinned
and held by ivsg.forward_gate until its rank builds the forward base + k M + o_r. Every request is sent
send_lead_s ahead (at least min_send_lead_iterations forwards), so the gate, not the client's timing, sets the
forward; the step log says which forward ran each chunk, and a run fails if more than max_late_fraction of its
injections missed their forward. After the last injection's chunks and tail_iterations, a traced run waits for its
profile window, then the population is aborted and the run's records are checked and written.

Under <results_dir>/<campaign>/:
- plan.json, e2.yaml, engine.yaml: the plan and the configs as run; checkout.txt: this checkout's commit;
- steps.jsonl: one line per run attempt: engine, run, status (finished, failed), engine_dir, time. A rerun of the
  campaign skips the finished runs and retries the others;
- failures.jsonl: each failed run or engine start, with its traceback;
- <engine>-<attempt>/: one engine start (client/engine.py's layout): server_command.json, server.log,
  readback.json, plugin_logs/ (the step log, mock_prefix, forward_gate), traces/<profile_id>/, and records.jsonl,
  appended per run once its checks pass:
  - engine: the engine's spec, launch flags and KV need per replica;
  - injection: run, round, rank, rid, target_forward_ct, send_forward_ct (the step log's latest at the send),
    send_ns, response_ns (host monotonic clock, as the plugins' logs), meta_info, chunks ([forward_ct,
    prefix_tokens, chunk_tokens] each, from the step log), late_forwards (first chunk's forward - target);
  - profile_window: run, profile_id, trace_dir, first_forward_ct, last_forward_ct;
  - run: the RunSpec's fields, population, base_forward_ct, window_first/last_forward_ct (the measured forwards),
    first_forward_ct (the population's sends), settled_forward_ct, last_forward_ct (before the abort),
    step_ms_estimate, send_lead_iterations, injections, late_injections, start_ns, end_ns.
"""
import argparse
import asyncio
import itertools
import json
import math
import shutil
import signal
import subprocess
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import yaml

from agentic_prefill.e2 import plan as e2_plan
from client import engine, inject
from client import requests as client_requests
from client.replay import client_session

REPOSITORY = Path(__file__).resolve().parents[2]
NODE_CONFIG = REPOSITORY / "agentic_prefill" / "node" / "node.yaml"
DEFAULT_RESULTS_DIR = Path("/workspace/results/e2")
RECORDS_FILE = "records.jsonl"
SHARED_CONTEXT_INDEX = 10 ** 7   # token-id indices of the replicas' shared contexts: above any request index of an
                                 # engine (a few thousand), so no request's ids share their first two (D10)
TOKEN_ID_SEED = 0                # configs/cells.yaml token_id_seed


@dataclass
class EngineHandle:
    """A started engine: its URL, its run directory, and what stops it."""
    server_url: str
    run_dir: Path
    stop: Callable[[], None]
    process: object = None


@dataclass
class Launcher:
    """How the driver starts, reads back and stops an engine: SGLang's by default, a fake one in the tests."""
    start: Callable[[dict, dict, str, Path], EngineHandle]   # (engine_config, platform_config, load, run_dir)
    readback: Callable[[EngineHandle, dict, dict, dict, e2_plan.EngineSpec, list], dict]
    check_model: Callable[[str], None]


@dataclass
class EngineRunState:
    """What the runs of one engine start share."""
    handle: EngineHandle
    spec: e2_plan.EngineSpec
    config: dict                 # the campaign's resolved e2.yaml
    engine_config: dict
    session: object
    follower: inject.StepLogFollower
    request_indices: itertools.count = field(default_factory=itertools.count)
    shared_context_json: dict[int, bytes] = field(default_factory=dict)   # rank → its context's ids, as JSON items


# ----------------------------------------------------------------------------------------------- the engine


def engine_configs(config: dict, spec: e2_plan.EngineSpec, node: dict) -> tuple[dict, dict]:
    """configs/engine.yaml with the model, e2.yaml's server flags, the layout's and the load's (one load per engine,
    named as the engine, without a pinned KV pool, with its mem_fraction_static if e2.yaml sets one: plan.py
    mem_fraction_static), and a platform config for client/engine.py and client/preflight.py: the node's tuned-MoE
    directory, no flag overrides. node: node.yaml's keys, and optionally
    sglang_version, the SGLang version the readback requires in place of engine.yaml's (the image's): the native
    environment's build of another SGLang."""
    engine_config = yaml.safe_load((REPOSITORY / "configs" / "engine.yaml").read_text())
    engine_config["model_path"] = config["model_path"]
    engine_config["sglang_version"] = node.get("sglang_version") or engine_config["sglang_version"]
    engine_config["server_flags"] = {**engine_config["server_flags"], **config["engine"]["server_flags"],
                                     "tp_size": spec.tp_size, "attn_dp_size": spec.attn_dp_size,
                                     "ep_size": spec.ep_size}
    load = {**spec.load_flags(), "pin_kv_pool": False}
    if (fraction := e2_plan.mem_fraction_static(config, spec)) is not None:
        load["mem_fraction_static"] = fraction
    engine_config["loads"] = {spec.name: load}
    platform_config = {"name": node["name"], "server_flags": {}, "moe_config_dir": node["moe_config_dir"],
                       "kv_pool_tokens": None, "mem_fraction_static": None}
    return engine_config, platform_config


def start_sglang(engine_config: dict, platform_config: dict, load_name: str, run_dir: Path) -> EngineHandle:
    """client/engine.py's start: the command written to server_command.json, the server started, ready."""
    command, environment = engine.build_server_command(engine_config, platform_config, load_name, run_dir)
    (run_dir / "server_command.json").write_text(json.dumps(command))
    process = engine.start_server(command, environment, run_dir / "server.log")
    stop = lambda: engine.stop_server(process, engine_config["stop_timeout_s"], engine_config["server_poll_s"])
    try:
        engine.wait_until_ready(engine_config["server_url"], process, engine_config["ready_timeout_s"],
                                engine_config["server_poll_s"], run_dir / "server.log",
                                engine_config["ready_idle_timeout_s"])
    except BaseException:
        stop()
        raise
    return EngineHandle(engine_config["server_url"], run_dir, stop, process)


def readback_sglang(handle: EngineHandle, engine_config: dict, platform_config: dict, config: dict,
                    spec: e2_plan.EngineSpec, runs: list) -> dict:
    """PF3 and PF4's readback (client/preflight.py check_readback) and each replica's KV pool against the engine's
    need (plan.capacity_tokens). The missing tuned MoE config is a warning unless engine.require_tuned_moe. Writes
    readback.json; fails on a failure."""
    from client import preflight   # analysis.traces, numpy: the container's
    server_info = engine.read_server_info(handle.server_url)
    command = json.loads((handle.run_dir / "server_command.json").read_text())
    server_log = (handle.run_dir / "server.log").read_text(errors="replace")
    failures = preflight.check_readback(server_info, command, server_log, engine_config, platform_config, False)
    moe = [failure for failure in failures if "tuned config" in failure]
    warnings = [] if config["engine"]["require_tuned_moe"] else moe
    failures = [failure for failure in failures if failure not in warnings]
    need = e2_plan.capacity_tokens(config, spec, runs)
    capacities = [state["memory_usage"]["token_capacity"] for state in server_info["internal_states"]]
    failures += [f"rank {rank}: KV pool {capacity:,} tokens < {need:,} needed at mem_fraction_static "
                 f"{server_info.get('mem_fraction_static')}: raise e2.yaml engine.mem_fraction_static_by_engine "
                 f"{spec.name}" for rank, capacity in enumerate(capacities) if capacity < need]
    report = {"failures": failures, "warnings": warnings, "kv_need_tokens": need, "kv_capacity_tokens": capacities,
              "server_info": server_info}
    (handle.run_dir / "readback.json").write_text(json.dumps(report, indent=1, default=str))
    for warning in warnings:
        print(f"    warning: {warning}", flush=True)
    assert not failures, failures
    return report


def model_layer_types(model_path: str) -> set[str]:
    """The kinds of layers of a downloaded model, as its config.json names them (its text model's, if multimodal):
    "full_attention", "linear_attention" (a hybrid model's, whose cache is a recurrent state, e.g. Qwen3.5's), ...;
    full attention alone if it names none."""
    from huggingface_hub import snapshot_download
    config = json.loads((Path(snapshot_download(model_path, local_files_only=True)) / "config.json").read_text())
    layer_types = {"full_attention"}
    for section in (config, config.get("text_config") or {}):
        layer_types |= set(section.get("layer_types") or [])
        if "full_attention_interval" in section:
            layer_types.add("linear_attention")
    return layer_types


def check_full_attention_model(model_path: str) -> None:
    """Fail on a model with other layers than full attention, for the experiments prepared for those alone (E1b, E4,
    the z-grid): E1, E2 and E3 take hybrid models (check_mock_prefix_model)."""
    others = model_layer_types(model_path) - {"full_attention"}
    assert not others, (model_path, "has layers this experiment is not prepared for", sorted(others))


def check_mock_prefix_model(model_path: str) -> None:
    """Fail on a model whose mock prefixes ivsg.mock_prefix cannot build: layers other than full attention (KV slots)
    and linear attention (a recurrent state), or a hybrid model on an SGLang without the tree calls its state needs
    (v0.5.22, the Docker image's)."""
    layer_types = model_layer_types(model_path)
    others = layer_types - {"full_attention", "linear_attention"}
    assert not others, (model_path, "has layers whose cache ivsg.mock_prefix does not build", sorted(others))
    if "linear_attention" in layer_types:
        from sglang.srt.mem_cache.unified_cache.components.mamba import MambaComponent
        assert hasattr(MambaComponent, "_try_alloc_mamba_slot"), (
            model_path, "is a hybrid model: run it on native/native.yaml's SGLang (native/e1_run.sh, e2_run.sh, e3_run.sh)")


SGLANG = Launcher(start_sglang, readback_sglang, check_mock_prefix_model)


# ----------------------------------------------------------------------------------------------- one run


def injection_body(state: EngineRunState, rid: str, rank: int, request_index: int, release_forward_ct: int) -> bytes:
    """The /generate body of an injection: the replica's shared context (its K ids, the mock prefix) and P ids of
    its own, pinned to the replica, max_new_tokens 1, held until release_forward_ct. The context's JSON is built
    once per replica: ~50K ids take ~10 ms to encode, a forward's worth of the client's loop."""
    injection = state.config["injection"]
    token_id_range = tuple(state.engine_config["random_token_id_range"])
    if rank not in state.shared_context_json:
        context = client_requests.random_token_ids(SHARED_CONTEXT_INDEX + rank, injection["cached_tokens"],
                                                   token_id_range, TOKEN_ID_SEED)
        state.shared_context_json[rank] = json.dumps(context)[1:-1].encode()
    # The first two of the own ids encode the request index: no two injections share more than the context.
    own = client_requests.random_token_ids(request_index, injection["new_tokens"], token_id_range, TOKEN_ID_SEED)
    body = client_requests.generate_request_body(rid, [], injection["cached_tokens"], 1, stream=False,
                                                 routed_dp_rank=rank, release_forward_ct=release_forward_ct)
    placeholder = b'"input_ids": []'
    assert body.count(placeholder) == 1, body[:200]
    return body.replace(placeholder, b'"input_ids": [' + state.shared_context_json[rank] + b", "
                        + json.dumps(own)[1:-1].encode() + b"]")


def prune_injection_tasks(follower: inject.StepLogFollower) -> None:
    """Keep only the pending injections in follower.injection_tasks, re-raising a finished one's error:
    StepLogFollower.check_requests visits them all at every poll."""
    for task in follower.injection_tasks:
        if task.done():
            task.result()
    follower.injection_tasks = [task for task in follower.injection_tasks if not task.done()]


async def run_one(state: EngineRunState, run: e2_plan.RunSpec, records_path: Path) -> dict:
    """One run (module docstring). Appends its records to records_path once its checks pass; returns its run
    record. Fails if the population does not decode whole until its abort, if a request was retracted, if an
    injection did not run as its chunks after the cached context on its rank, or if too many were late."""
    config, follower, session = state.config, state.follower, state.session
    pacing, injection, population = config["pacing"], config["injection"], config["population"]
    spec, server_url = state.spec, state.handle.server_url
    d = spec.attn_dp_size
    started_ns = time.monotonic_ns()
    run_label = f"{run.name}"   # the rids' prefix; the request index keeps them unique within the engine
    expected_decodes = [spec.decodes_per_replica] * d

    follower.read_new_rows()
    first_forward_ct = follower.latest_forward_ct() + 1
    follower.population = inject.start_population(
        session, run_label, [(spec.decodes_per_replica, population["context_tokens"])] * d, state.request_indices,
        run.population_max_new_tokens, tuple(state.engine_config["random_token_id_range"]), TOKEN_ID_SEED)
    await follower.wait_until(lambda: all(rid in follower.chunks for rid in follower.population)
                              and follower.decodes_per_rank() == expected_decodes, f"running population of {run.name}")
    await follower.wait_for_iterations(run.settle_iterations)
    settled_forward_ct = follower.latest_forward_ct()
    step_ms = follower.median_step_ms(min(16, run.settle_iterations - 1))
    lead = max(pacing["min_send_lead_iterations"], math.ceil(pacing["send_lead_s"] * 1000 / step_ms))
    base = follower.latest_forward_ct() + lead + 2
    window_first, window_last = run.window(base)
    traced = run.traced_window(base)
    targets = sorted((base + k * run.interval + offset, rank, k)
                     for k in range(run.rounds) for rank, offset in enumerate(run.offsets))

    profile = None
    if traced:
        profile_id = f"{spec.name}-{run.name}"
        window = {"record": "profile_window", "run": run.name, "profile_id": profile_id,
                  "trace_dir": str(state.handle.run_dir / engine.TRACES_SUBDIR / profile_id),
                  "first_forward_ct": traced[0], "last_forward_ct": traced[1]}
        # Requested now for a window rounds ahead; in a thread, while the sends go on.
        profile = asyncio.create_task(asyncio.to_thread(
            engine.start_profile, server_url, Path(window["trace_dir"]), traced[0], traced[1] - traced[0] + 1,
            state.engine_config["profile_activities"], profile_id))

    injections = []
    for target, rank, round_index in targets:
        await follower.wait_until(lambda: follower.latest_forward_ct() >= target - lead, f"send of forward {target}")
        prune_injection_tasks(follower)
        request_index = next(state.request_indices)
        rid = client_requests.request_id(run_label, request_index)
        record = {"record": "injection", "run": run.name, "round": round_index, "rank": rank, "rid": rid,
                  "target_forward_ct": target, "send_forward_ct": follower.latest_forward_ct()}
        body = injection_body(state, rid, rank, request_index, target)
        follower.injection_tasks.append(asyncio.create_task(inject.post_timed(session, body, record)))
        injections.append(record)
    context_and_new = injection["cached_tokens"] + injection["new_tokens"]
    await follower.wait_until(lambda: all(follower.prefilled_tokens(record["rid"]) == context_and_new
                                          for record in injections), f"last injection's chunks of {run.name}")
    await asyncio.wait_for(asyncio.gather(*follower.injection_tasks), pacing["engine_wait_timeout_s"])
    follower.injection_tasks = []
    if traced:
        await profile
    # The measured window ends with its last period, which may outlast the last chunks; the trace is written in
    # the forward after its window, before it runs (client/engine.py start_profile); then the tail.
    end_forward_ct = max(follower.latest_forward_ct(), window_last, traced[1] + 1 if traced else 0) + run.tail_iterations
    await follower.wait_until(lambda: follower.latest_forward_ct() >= end_forward_ct, f"end of {run.name}")
    last_forward_ct = follower.latest_forward_ct()
    follower.check_requests()
    assert follower.decodes_per_rank() == expected_decodes, (run.name, follower.decodes_per_rank())
    population_tasks, follower.population = list(follower.population.values()), {}
    engine.abort_all_requests(server_url)
    responses = await asyncio.wait_for(asyncio.gather(*population_tasks), pacing["engine_wait_timeout_s"])
    assert all(response["meta_info"]["num_retractions"] == 0 for response in responses), (run.name, "retraction")

    late = 0
    for record in injections:
        chunks = follower.chunks[record["rid"]]
        assert record["meta_info"]["num_retractions"] == 0, record
        assert all(chunk["rank"] == record["rank"] for chunk in chunks), (record["rid"], chunks)
        assert chunks[0]["prefix_tokens"] == injection["cached_tokens"], (record["rid"], "context not cached", chunks)
        assert sum(chunk["chunk_tokens"] for chunk in chunks) == injection["new_tokens"], (record["rid"], chunks)
        record["chunks"] = [[chunk["forward_ct"], chunk["prefix_tokens"], chunk["chunk_tokens"]] for chunk in chunks]
        record["late_forwards"] = chunks[0]["forward_ct"] - record["target_forward_ct"]
        assert record["late_forwards"] >= 0, (record["rid"], "ran before its forward gate opened", record)
        late += record["late_forwards"] > 0
    assert late <= pacing["max_late_fraction"] * len(injections), (run.name, f"{late} of {len(injections)} "
                                                                   "injections missed their forward: raise send_lead_s")
    run_record = {"record": "run", **asdict(run), "population": [spec.decodes_per_replica, population["context_tokens"]],
                  "base_forward_ct": base, "window_first_forward_ct": window_first,
                  "window_last_forward_ct": window_last, "first_forward_ct": first_forward_ct,
                  "settled_forward_ct": settled_forward_ct, "last_forward_ct": last_forward_ct,
                  "step_ms_estimate": step_ms, "send_lead_iterations": lead, "injections": len(injections),
                  "late_injections": late, "start_ns": started_ns, "end_ns": time.monotonic_ns()}
    assert last_forward_ct >= window_last, (run.name, "the measured window did not end before the abort")
    inject.append_records(records_path, [*injections, *([window] if traced else []), run_record])
    return run_record


# ----------------------------------------------------------------------------------------------- the campaign


def read_steps(campaign_dir: Path) -> list[dict]:
    path = campaign_dir / "steps.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def append_line(path: Path, record: dict) -> None:
    with path.open("a") as output:
        output.write(json.dumps(record, default=str) + "\n")


def log(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def checkout_commit() -> str:
    result = subprocess.run(["git", "-C", str(REPOSITORY), "describe", "--always", "--abbrev=12", "--dirty"],
                            capture_output=True, text=True)
    return result.stdout.strip() or f"unknown ({result.stderr.strip()})"


async def run_engine_runs(state: EngineRunState, runs: list[e2_plan.RunSpec], campaign_dir: Path,
                          failed_attempts: dict[str, int]) -> None:
    """The engine's runs in order, warm-up runs first, until one fails: its failure is recorded and counted in
    failed_attempts (a warm-up run's against every measured run, which could not run), and the engine is to be
    restarted for the rest."""
    records_path = state.handle.run_dir / RECORDS_FILE
    async with client_session(state.handle.server_url) as session:
        state.session = session
        try:
            for run in runs:
                log(f"  {state.spec.name} {run.name}")
                try:
                    run_record = await run_one(state, run, records_path)
                except Exception:   # noqa: BLE001: recorded, then the engine is restarted
                    for name in [other.name for other in runs if not other.warmup] if run.warmup else [run.name]:
                        failed_attempts[name] = failed_attempts.get(name, 0) + 1
                    append_line(campaign_dir / "failures.jsonl", {"engine": state.spec.name, "run": run.name,
                                                                  "engine_dir": str(state.handle.run_dir),
                                                                  "traceback": traceback.format_exc(),
                                                                  "time": time.time()})
                    if not run.warmup:
                        append_line(campaign_dir / "steps.jsonl", {"engine": state.spec.name, "run": run.name,
                                                                   "status": "failed",
                                                                   "engine_dir": str(state.handle.run_dir),
                                                                   "time": time.time()})
                    log(f"  FAILED {run.name}: {traceback.format_exc().strip().splitlines()[-1]}")
                    return
                if not run.warmup:
                    append_line(campaign_dir / "steps.jsonl", {"engine": state.spec.name, "run": run.name,
                                                               "status": "finished",
                                                               "engine_dir": str(state.handle.run_dir),
                                                               "time": time.time()})
                log(f"    {run_record['injections']} injections, {run_record['late_injections']} late, "
                    f"step ~{run_record['step_ms_estimate']:.1f} ms, lead {run_record['send_lead_iterations']} "
                    "forwards")
        finally:
            pending = [*state.follower.population.values(), *state.follower.injection_tasks]
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)


def finished_runs(campaign_dir: Path) -> set[tuple[str, str]]:
    return {(step["engine"], step["run"]) for step in read_steps(campaign_dir) if step["status"] == "finished"}


def run_campaign(campaign: str, config_path: Path, results_dir: Path, launcher: Launcher = SGLANG,
                 node: dict | None = None) -> dict:
    """Every engine of the campaign with runs left (module docstring): an engine is started again after a failed
    run, for the runs left, while a run has attempts left (pacing.run_attempts); an engine that fails to start or
    to read back is skipped. Returns {finished, total, not_finished}: the campaign's measured runs."""
    config = e2_plan.read_config(config_path)
    campaign_plan = e2_plan.plan(config, campaign)
    resolved = campaign_plan.config
    node = node or yaml.safe_load(NODE_CONFIG.read_text())
    campaign_dir = results_dir / campaign
    campaign_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, campaign_dir / "e2.yaml")
    shutil.copyfile(REPOSITORY / "configs" / "engine.yaml", campaign_dir / "engine.yaml")
    (campaign_dir / "checkout.txt").write_text(checkout_commit() + "\n")
    (campaign_dir / "plan.json").write_text(json.dumps(
        {"engines": [asdict(spec) for spec in campaign_plan.engines],
         "runs": {name: [asdict(run) for run in runs] for name, runs in campaign_plan.runs.items()},
         "skipped": campaign_plan.skipped}, indent=1))
    print(e2_plan.describe(campaign_plan), flush=True)
    launcher.check_model(resolved["model_path"])
    max_attempts = resolved["pacing"]["run_attempts"]
    for spec in campaign_plan.engines:
        runs = campaign_plan.runs[spec.name]
        failed_attempts: dict[str, int] = {}
        while True:
            finished = finished_runs(campaign_dir)
            pending = [run for run in runs if not run.warmup and (spec.name, run.name) not in finished
                       and failed_attempts.get(run.name, 0) < max_attempts]
            if not pending:
                break
            attempt = len(list(campaign_dir.glob(f"{spec.name}-*"))) + 1
            run_dir = campaign_dir / f"{spec.name}-{attempt}"
            (run_dir / engine.PLUGIN_LOGS_SUBDIR).mkdir(parents=True)
            engine_config, platform_config = engine_configs(resolved, spec, node)
            log(f"engine {spec.name} (attempt {attempt}): {len(pending)} runs left")
            try:
                handle = launcher.start(engine_config, platform_config, spec.name, run_dir)
            except Exception:   # noqa: BLE001: an engine that does not start skips its runs
                append_line(campaign_dir / "failures.jsonl", {"engine": spec.name, "run": None,
                                                              "engine_dir": str(run_dir),
                                                              "traceback": traceback.format_exc(), "time": time.time()})
                log(f"FAILED to start {spec.name}: {traceback.format_exc().strip().splitlines()[-1]}; "
                    "its runs skipped")
                break
            engine_failed = False
            try:
                launcher.readback(handle, engine_config, platform_config, resolved, spec, runs)
                inject.append_records(run_dir / RECORDS_FILE, [{
                    "record": "engine", **asdict(spec), "load_flags": spec.load_flags(),
                    "kv_need_tokens": e2_plan.capacity_tokens(resolved, spec, runs)}])
                follower = inject.StepLogFollower(run_dir / engine.PLUGIN_LOGS_SUBDIR / "steplog",
                                                  spec.attn_dp_size, resolved["pacing"]["step_log_poll_s"],
                                                  resolved["pacing"]["engine_wait_timeout_s"])
                state = EngineRunState(handle, spec, resolved, engine_config, None, follower)
                asyncio.run(run_engine_runs(state, [run for run in runs if run.warmup] + pending, campaign_dir,
                                            failed_attempts))
            except Exception:   # noqa: BLE001: a readback failure skips the engine's runs
                append_line(campaign_dir / "failures.jsonl", {"engine": spec.name, "run": None,
                                                              "engine_dir": str(run_dir),
                                                              "traceback": traceback.format_exc(), "time": time.time()})
                log(f"FAILED {spec.name}: {traceback.format_exc().strip().splitlines()[-1]}; its runs skipped")
                engine_failed = True
            finally:
                handle.stop()
            if engine_failed:
                break
    finished = finished_runs(campaign_dir)
    measured = [(name, run.name) for name, runs in campaign_plan.runs.items() for run in runs if not run.warmup]
    summary = {"finished": sum(1 for key in measured if key in finished), "total": len(measured),
               "not_finished": [f"{name} {run}" for name, run in measured if (name, run) not in finished]}
    log(f"campaign {campaign}: {summary['finished']} of {summary['total']} runs finished"
        + (f"; not finished: {summary['not_finished']} (rerun the campaign to retry them)"
           if summary["not_finished"] else ""))
    return summary


def raise_on_sigterm(signal_number, frame) -> None:
    """SIGTERM as SystemExit, so that the engine's finally stops the server (its own process group)."""
    raise SystemExit(128 + signal_number)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("campaign")
    parser.add_argument("--config", type=Path, default=e2_plan.DEFAULT_CONFIG)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--moe-config-dir", help="the tuned fused-MoE configs' directory (SGLANG_MOE_CONFIG_DIR), "
                                                 "in place of node.yaml's container path")
    parser.add_argument("--sglang-version", help="the SGLang version the readback requires, in place of "
                                                 "configs/engine.yaml's (the image's)")
    arguments = parser.parse_args()
    signal.signal(signal.SIGTERM, raise_on_sigterm)
    node_config = yaml.safe_load(NODE_CONFIG.read_text())
    node_config["moe_config_dir"] = arguments.moe_config_dir or node_config["moe_config_dir"]
    node_config["sglang_version"] = arguments.sglang_version
    outcome = run_campaign(arguments.campaign, arguments.config.resolve(), arguments.results_dir, node=node_config)
    raise SystemExit(0 if not outcome["not_finished"] else 1)
