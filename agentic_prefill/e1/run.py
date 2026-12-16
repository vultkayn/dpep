"""E1's driver (e1.yaml, plan.py): a campaign's engines in order, each started, read back, warmed up, its runs run,
then stopped. In SGLang's Python, from the checkout (native/e1_run.sh passes the last two options):
    python -m agentic_prefill.e1.run <campaign> [--plan] [--config agentic_prefill/e1/e1.yaml]
        [--results-dir /workspace/results/e1] [--moe-config-dir <dir>] [--sglang-version <version>]

A run (plan.py's docstring): a fresh population of B decodes at K_d pinned to the active replica (mock prefixes,
ivsg.mock_prefix), none on the others, which run IDLE forwards; settled; then its events, each pinned to the active
replica and held by ivsg.forward_gate until its forward: base + k period, base at least baseline_iterations
decode-only forwards after the settle. An injection is the replica's context of K ids for this K (the mock prefix,
cached after its first use, as an agent's turns reuse theirs) and P ids of its own, max_new_tokens 1; a phantom is
K - 1 ids of mock prefix and one new id, max_new_tokens L, which ends by itself. Every event is sent send_lead_s
ahead (at least min_send_lead_iterations forwards), so the gate, not the client's timing, sets its forward; a late
one (it reached its rank after its forward's pass) is recorded, not failed. After the last event, tail_iterations,
then the population is aborted and the run's records are checked and written. No kernel traces: the step log times
every forward (its result-to-result interval, and the device timer's GPU time).

Under <results_dir>/<campaign>/:
- plan.json, e1.yaml, engine.yaml: the plan and the configs as run; checkout.txt: this checkout's commit;
- steps.jsonl: one line per measured run attempt: engine, run, status (finished, failed), engine_dir, time. A rerun
  of the campaign skips the finished runs and retries the others;
- failures.jsonl: each failed run or engine start: engine, attempt, engine_dir, status (failed, start_failed,
  readback_failed), run (the run in progress, if a run failed), traceback, server_log (zgrid/run.py
  server_error_lines: server.log's lines on the failure), time;
- <engine>-<attempt>/: one engine start (client/engine.py's layout): server_command.json, server.log, readback.json,
  plugin_logs/ (the step log, mock_prefix, forward_gate), and records.jsonl, appended per run once its checks pass:
  - engine: the engine's spec, launch flags, the active rank and the active replica's KV need;
  - injection: run, index, rank, rid, new_tokens, cached_tokens, target_forward_ct, send_forward_ct (the step log's
    latest at the send), send_ns, response_ns (host monotonic clock, as the plugins' logs), meta_info, chunks
    ([forward_ct, prefix_tokens, chunk_tokens] each, from the step log), expected_chunks (whether they are
    plan.chunk_split's), late_forwards (first chunk's forward - target);
  - phantom: run, index, rank, rid, cached_tokens, max_new_tokens, target_forward_ct, send_forward_ct, send_ns,
    response_ns, meta_info, admission_forward_ct (its one-token chunk's forward, which emits its first token),
    last_decode_forward_ct (admission + L - 1), late_forwards;
  - run: the RunSpec's fields, chunk_tokens, batching, active_rank, population ([B, K_d]), base_forward_ct,
    first_forward_ct (the population's sends), settled_forward_ct, last_forward_ct (before the abort),
    step_ms_estimate, send_lead_iterations, late_events, start_ns, end_ns. Forwards settled_forward_ct + 1 ..
    base_forward_ct - 1 are the baseline's, decode-only.
"""
import argparse
import asyncio
import itertools
import json
import math
import shutil
import signal
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from agentic_prefill.e1 import plan as e1_plan
from agentic_prefill.e2 import plan as e2_plan
from agentic_prefill.e2 import run as e2_run
from client import engine, inject
from client import requests as client_requests
from client.replay import client_session

DEFAULT_RESULTS_DIR = Path("/workspace/results/e1")
RECORDS_FILE = "records.jsonl"
SHARED_CONTEXT_INDEX = e2_run.SHARED_CONTEXT_INDEX   # the context of K ids uses index SHARED_CONTEXT_INDEX + K
TOKEN_ID_SEED = e2_run.TOKEN_ID_SEED


@dataclass
class EngineRunState:
    """What the runs of one engine start share."""
    handle: e2_run.EngineHandle
    spec: e2_plan.EngineSpec
    config: dict                 # the campaign's resolved e1.yaml
    engine_config: dict
    session: object
    follower: inject.StepLogFollower
    request_indices: itertools.count = field(default_factory=itertools.count)
    context_json: dict[int, bytes] = field(default_factory=dict)   # K → the context's ids, as JSON items


# ----------------------------------------------------------------------------------------------- the engine


def readback_sglang(handle: e2_run.EngineHandle, engine_config: dict, platform_config: dict, config: dict,
                    spec: e2_plan.EngineSpec, runs: list) -> dict:
    """e2/run.py readback_sglang's checks (client/preflight.py check_readback), and the active replica's KV pool
    against its need (plan.py capacity_tokens). Writes readback.json; fails on a failure."""
    from client import preflight
    server_info = engine.read_server_info(handle.server_url)
    command = json.loads((handle.run_dir / "server_command.json").read_text())
    server_log = (handle.run_dir / "server.log").read_text(errors="replace")
    failures = preflight.check_readback(server_info, command, server_log, engine_config, platform_config, False)
    moe = [failure for failure in failures if "tuned config" in failure]
    warnings = [] if config["engine"]["require_tuned_moe"] else moe
    failures = [failure for failure in failures if failure not in warnings]
    need = e1_plan.capacity_tokens(runs)
    capacities = [state["memory_usage"]["token_capacity"] for state in server_info["internal_states"]]
    active = config["active_rank"]
    if capacities[active] < need:
        failures.append(f"rank {active}: KV pool {capacities[active]:,} tokens < {need:,} needed at "
                        f"mem_fraction_static {server_info.get('mem_fraction_static')}: raise e1.yaml "
                        f"engine.mem_fraction_static_by_engine {spec.name}")
    report = {"failures": failures, "warnings": warnings, "kv_need_tokens": need, "kv_capacity_tokens": capacities,
              "server_info": server_info}
    (handle.run_dir / "readback.json").write_text(json.dumps(report, indent=1, default=str))
    for warning in warnings:
        print(f"    warning: {warning}", flush=True)
    assert not failures, failures
    return report


SGLANG = e2_run.Launcher(e2_run.start_sglang, readback_sglang, e2_run.check_full_attention_model)


# ----------------------------------------------------------------------------------------------- one run


def injection_body(state: EngineRunState, rid: str, request_index: int, run: e1_plan.RunSpec,
                   release_forward_ct: int, rank: int | None = None) -> bytes:
    """The /generate body of an injection: the context of K ids (the mock prefix; one per K, the same in every run
    of the engine) and P ids of its own, pinned to the active replica (or to `rank`, E1b's), max_new_tokens 1, held
    until release_forward_ct. The context's JSON is built once per K: ~50K ids take ~10 ms to encode."""
    token_id_range = tuple(state.engine_config["random_token_id_range"])
    rank, cached = state.config["active_rank"] if rank is None else rank, run.cached_tokens
    # The first two of the own ids encode the request index: no two injections share more than the context.
    own = client_requests.random_token_ids(request_index, run.new_tokens, token_id_range, TOKEN_ID_SEED)
    if not cached:
        return client_requests.generate_request_body(rid, own, 0, 1, stream=False, routed_dp_rank=rank,
                                                     release_forward_ct=release_forward_ct)
    if cached not in state.context_json:
        context = client_requests.random_token_ids(SHARED_CONTEXT_INDEX + cached, cached, token_id_range,
                                                   TOKEN_ID_SEED)
        state.context_json[cached] = json.dumps(context)[1:-1].encode()
    body = client_requests.generate_request_body(rid, [], cached, 1, stream=False, routed_dp_rank=rank,
                                                 release_forward_ct=release_forward_ct)
    placeholder = b'"input_ids": []'
    assert body.count(placeholder) == 1, body[:200]
    return body.replace(placeholder, b'"input_ids": [' + state.context_json[cached] + b", "
                        + json.dumps(own)[1:-1].encode() + b"]")


def phantom_body(state: EngineRunState, rid: str, request_index: int, run: e1_plan.RunSpec,
                 release_forward_ct: int) -> bytes:
    """The /generate body of a phantom decode: K ids of its own, the first K - 1 a mock prefix, pinned to the active
    replica, max_new_tokens L, held until release_forward_ct."""
    token_ids = client_requests.random_token_ids(request_index, run.cached_tokens,
                                                 tuple(state.engine_config["random_token_id_range"]), TOKEN_ID_SEED)
    return client_requests.generate_request_body(rid, token_ids, run.cached_tokens - 1, run.phantom_max_new_tokens,
                                                 stream=False, routed_dp_rank=state.config["active_rank"],
                                                 release_forward_ct=release_forward_ct)


def check_injection(record: dict, run: e1_plan.RunSpec, spec: e2_plan.EngineSpec, active: int,
                    follower: inject.StepLogFollower) -> None:
    """Add the injection's chunks, expected_chunks and late_forwards to its record. Fails if it was retracted, ran
    off the active replica, missed its cached context, did not prefill its P tokens, or ran before its gate."""
    chunks = follower.chunks[record["rid"]]
    assert record["meta_info"]["num_retractions"] == 0, record
    assert all(chunk["rank"] == active for chunk in chunks), (record["rid"], chunks)
    assert chunks[0]["prefix_tokens"] == run.cached_tokens, (record["rid"], "context not cached", chunks)
    assert sum(chunk["chunk_tokens"] for chunk in chunks) == run.new_tokens, (record["rid"], chunks)
    record["chunks"] = [[chunk["forward_ct"], chunk["prefix_tokens"], chunk["chunk_tokens"]] for chunk in chunks]
    record["expected_chunks"] = ([chunk["chunk_tokens"] for chunk in chunks]
                                 == e1_plan.chunk_split(run.new_tokens, spec.chunk_tokens))
    record["late_forwards"] = chunks[0]["forward_ct"] - record["target_forward_ct"]
    assert record["late_forwards"] >= 0, (record["rid"], "ran before its forward gate opened", record)


def check_phantom(record: dict, run: e1_plan.RunSpec, active: int, follower: inject.StepLogFollower) -> None:
    """Add the phantom's admission_forward_ct, last_decode_forward_ct and late_forwards to its record. Fails if it
    was retracted, ran off the active replica, missed its mock prefix, or did not decode its L tokens."""
    chunks = follower.chunks[record["rid"]]
    assert record["meta_info"]["num_retractions"] == 0, record
    assert [(chunk["rank"], chunk["prefix_tokens"], chunk["chunk_tokens"]) for chunk in chunks] == [
        (active, run.cached_tokens - 1, 1)], (record["rid"], "not one 1-token chunk after its mock prefix", chunks)
    assert record["meta_info"]["completion_tokens"] == run.phantom_max_new_tokens, record
    record["admission_forward_ct"] = chunks[0]["forward_ct"]
    record["last_decode_forward_ct"] = chunks[0]["forward_ct"] + run.phantom_max_new_tokens - 1
    record["late_forwards"] = chunks[0]["forward_ct"] - record["target_forward_ct"]
    assert record["late_forwards"] >= 0, (record["rid"], "ran before its forward gate opened", record)


async def run_one(state: EngineRunState, run: e1_plan.RunSpec, records_path: Path) -> dict:
    """One run (module docstring). Appends its records to records_path once its checks pass; returns its run
    record. Fails if the population does not decode whole until its abort, if a request was retracted, on a check
    of check_injection or check_phantom, or if two events overlapped (a late one ran into the next)."""
    config, follower, session, spec = state.config, state.follower, state.session, state.spec
    pacing, active = config["pacing"], config["active_rank"]
    server_url = state.handle.server_url
    started_ns = time.monotonic_ns()
    population = [(run.decodes, run.decode_context_tokens) if rank == active else (0, 0)
                  for rank in range(spec.attn_dp_size)]
    expected_decodes = [decodes for decodes, _ in population]

    follower.read_new_rows()
    first_forward_ct = follower.latest_forward_ct() + 1
    follower.population = inject.start_population(
        session, run.name, population, state.request_indices, run.population_max_new_tokens,
        tuple(state.engine_config["random_token_id_range"]), TOKEN_ID_SEED)
    await follower.wait_until(lambda: all(rid in follower.chunks for rid in follower.population)
                              and follower.decodes_per_rank() == expected_decodes, f"running population of {run.name}")
    await follower.wait_for_iterations(run.settle_iterations)
    settled_forward_ct = follower.latest_forward_ct()
    step_ms = follower.median_step_ms(min(16, run.settle_iterations - 1))
    lead = max(pacing["min_send_lead_iterations"], math.ceil(pacing["send_lead_s"] * 1000 / step_ms))
    base = follower.latest_forward_ct() + max(lead + 2, run.baseline_iterations + 1)
    phantom = run.kind == "phantom"

    events = []
    for index in range(run.events):
        target = base + index * run.period
        await follower.wait_until(lambda: follower.latest_forward_ct() >= target - lead, f"send of forward {target}")
        e2_run.prune_injection_tasks(follower)
        request_index = next(state.request_indices)
        rid = client_requests.request_id(run.name, request_index)
        record = {"record": "phantom" if phantom else "injection", "run": run.name, "index": index, "rank": active,
                  "rid": rid, "cached_tokens": run.cached_tokens,
                  **({"max_new_tokens": run.phantom_max_new_tokens} if phantom else {"new_tokens": run.new_tokens}),
                  "target_forward_ct": target, "send_forward_ct": follower.latest_forward_ct()}
        body = (phantom_body if phantom else injection_body)(state, rid, request_index, run, target)
        follower.injection_tasks.append(asyncio.create_task(inject.post_timed(session, body, record)))
        events.append(record)
    if not phantom:
        context_and_new = run.cached_tokens + run.new_tokens
        await follower.wait_until(lambda: all(follower.prefilled_tokens(record["rid"]) == context_and_new
                                              for record in events), f"last injection's chunks of {run.name}")
    # A phantom's response comes once it has decoded its L tokens.
    await asyncio.wait_for(asyncio.gather(*follower.injection_tasks), pacing["engine_wait_timeout_s"])
    follower.injection_tasks = []
    follower.read_new_rows()
    end_forward_ct = follower.latest_forward_ct() + run.tail_iterations
    await follower.wait_until(lambda: follower.latest_forward_ct() >= end_forward_ct, f"end of {run.name}")
    last_forward_ct = follower.latest_forward_ct()
    follower.check_requests()
    assert follower.decodes_per_rank() == expected_decodes, (run.name, follower.decodes_per_rank())
    population_tasks, follower.population = list(follower.population.values()), {}
    engine.abort_all_requests(server_url)
    responses = await asyncio.wait_for(asyncio.gather(*population_tasks), pacing["engine_wait_timeout_s"])
    assert all(response["meta_info"]["num_retractions"] == 0 for response in responses), (run.name, "retraction")

    for record in events:
        if phantom:
            check_phantom(record, run, active, follower)
        else:
            check_injection(record, run, spec, active, follower)
    spans = sorted((record["admission_forward_ct"], record["last_decode_forward_ct"]) if phantom
                   else (record["chunks"][0][0], record["chunks"][-1][0]) for record in events)
    assert all(earlier[1] < later[0] for earlier, later in zip(spans, spans[1:])), (run.name, "events overlapped",
                                                                                    spans)
    assert spans[-1][1] <= last_forward_ct, (run.name, "the last event ended after the abort")
    run_record = {"record": "run", **asdict(run), "chunk_tokens": spec.chunk_tokens, "batching": spec.batching,
                  "active_rank": active, "population": [run.decodes, run.decode_context_tokens],
                  "base_forward_ct": base, "first_forward_ct": first_forward_ct,
                  "settled_forward_ct": settled_forward_ct, "last_forward_ct": last_forward_ct,
                  "step_ms_estimate": step_ms, "send_lead_iterations": lead,
                  "late_events": sum(record["late_forwards"] > 0 for record in events),
                  "start_ns": started_ns, "end_ns": time.monotonic_ns()}
    inject.append_records(records_path, [*events, run_record])
    return run_record


# ----------------------------------------------------------------------------------------------- the campaign


def engine_dirs(campaign_dir: Path, name: str) -> list[Path]:
    """The engine's starts, <name>-<attempt>, in attempt order (no other engine's name is <name>-<digits>)."""
    starts = [path for path in campaign_dir.glob(f"{name}-*") if path.name[len(name) + 1:].isdigit()]
    return sorted(starts, key=lambda path: int(path.name[len(name) + 1:]))


async def run_engine_runs(state: EngineRunState, runs: list[e1_plan.RunSpec], campaign_dir: Path,
                          failed_attempts: dict[str, int]) -> dict | None:
    """The engine's runs in order, warm-up first, until one fails. Returns None, or the failure: {status: failed,
    run, traceback}, its attempt counted in failed_attempts (a warm-up's against every measured run, which could not
    run); the engine is then to be restarted for the runs left."""
    records_path = state.handle.run_dir / RECORDS_FILE
    async with client_session(state.handle.server_url) as session:
        state.session = session
        try:
            for run in runs:
                e2_run.log(f"  {state.spec.name} {run.name}")
                try:
                    run_record = await run_one(state, run, records_path)
                except Exception:   # noqa: BLE001: recorded, then the engine is restarted
                    for name in [other.name for other in runs if not other.warmup] if run.warmup else [run.name]:
                        failed_attempts[name] = failed_attempts.get(name, 0) + 1
                    if not run.warmup:
                        e2_run.append_line(campaign_dir / "steps.jsonl", {
                            "engine": state.spec.name, "run": run.name, "status": "failed",
                            "engine_dir": str(state.handle.run_dir), "time": time.time()})
                    return {"status": "failed", "run": run.name, "traceback": traceback.format_exc()}
                if not run.warmup:
                    e2_run.append_line(campaign_dir / "steps.jsonl", {
                        "engine": state.spec.name, "run": run.name, "status": "finished",
                        "engine_dir": str(state.handle.run_dir), "time": time.time()})
                e2_run.log(f"    {run_record['events']} {run.kind if run.kind != 'warmup' else 'injection'}s, "
                           f"{run_record['late_events']} late, step ~{run_record['step_ms_estimate']:.1f} ms, lead "
                           f"{run_record['send_lead_iterations']} forwards")
        finally:
            pending = [*state.follower.population.values(), *state.follower.injection_tasks]
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
    return None


def run_campaign(campaign: str, config_path: Path, results_dir: Path, launcher: e2_run.Launcher = SGLANG,
                 node: dict | None = None) -> dict:
    """Every engine of the campaign with runs left (module docstring): an engine is started again after a failed
    run, for the runs left, while a run has attempts left (pacing.run_attempts); an engine that fails to start or to
    read back is skipped. Returns {finished, total, not_finished}: the campaign's measured runs."""
    from agentic_prefill.zgrid.run import server_error_lines
    campaign_plan = e1_plan.plan(e1_plan.read_config(config_path), campaign)
    resolved = campaign_plan.config
    node = node or yaml.safe_load(e2_run.NODE_CONFIG.read_text())
    campaign_dir = results_dir / campaign
    campaign_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, campaign_dir / "e1.yaml")
    shutil.copyfile(e2_run.REPOSITORY / "configs" / "engine.yaml", campaign_dir / "engine.yaml")
    (campaign_dir / "checkout.txt").write_text(e2_run.checkout_commit() + "\n")
    (campaign_dir / "plan.json").write_text(json.dumps(
        {"engines": [asdict(spec) for spec in campaign_plan.engines],
         "runs": {name: [asdict(run) for run in runs] for name, runs in campaign_plan.runs.items()}}, indent=1))
    print(e1_plan.describe(campaign_plan), flush=True)
    measured = [(name, run.name) for name, runs in campaign_plan.runs.items() for run in runs if not run.warmup]
    if any(key not in e2_run.finished_runs(campaign_dir) for key in measured):
        launcher.check_model(resolved["model_path"])
    max_attempts = resolved["pacing"]["run_attempts"]
    for spec in campaign_plan.engines:
        runs = campaign_plan.runs[spec.name]
        failed_attempts: dict[str, int] = {}
        while True:
            finished = e2_run.finished_runs(campaign_dir)
            pending = [run for run in runs if not run.warmup and (spec.name, run.name) not in finished
                       and failed_attempts.get(run.name, 0) < max_attempts]
            if not pending:
                break
            attempt = len(engine_dirs(campaign_dir, spec.name)) + 1
            run_dir = campaign_dir / f"{spec.name}-{attempt}"
            (run_dir / engine.PLUGIN_LOGS_SUBDIR).mkdir(parents=True)
            engine_config, platform_config = e2_run.engine_configs(resolved, spec, node)
            e2_run.log(f"engine {spec.name} (attempt {attempt}): {len(pending)} runs left")
            failure = None
            try:
                handle = launcher.start(engine_config, platform_config, spec.name, run_dir)
            except Exception:   # noqa: BLE001: an engine that does not start skips its runs
                failure = {"status": "start_failed", "run": None, "traceback": traceback.format_exc()}
            else:
                try:
                    try:
                        launcher.readback(handle, engine_config, platform_config, resolved, spec, runs)
                    except Exception:   # noqa: BLE001: a readback failure would recur: the engine is skipped
                        failure = {"status": "readback_failed", "run": None, "traceback": traceback.format_exc()}
                    else:
                        inject.append_records(run_dir / RECORDS_FILE, [{
                            "record": "engine", **asdict(spec), "load_flags": spec.load_flags(),
                            "active_rank": resolved["active_rank"], "kv_need_tokens": e1_plan.capacity_tokens(runs)}])
                        follower = inject.StepLogFollower(run_dir / engine.PLUGIN_LOGS_SUBDIR / "steplog",
                                                          spec.attn_dp_size, resolved["pacing"]["step_log_poll_s"],
                                                          resolved["pacing"]["engine_wait_timeout_s"])
                        state = EngineRunState(handle, spec, resolved, engine_config, None, follower)
                        failure = asyncio.run(run_engine_runs(state, [run for run in runs if run.warmup] + pending,
                                                              campaign_dir, failed_attempts))
                finally:
                    handle.stop()
            if failure:   # once the server has stopped, its log complete
                server_log = server_error_lines(run_dir / "server.log")
                e2_run.append_line(campaign_dir / "failures.jsonl", {
                    "engine": spec.name, "attempt": attempt, "engine_dir": str(run_dir), **failure,
                    "server_log": server_log, "time": time.time()})
                e2_run.log(f"FAILED {spec.name} ({failure['status']})"
                           + (f" at {failure['run']}" if failure["run"] else "")
                           + f": {failure['traceback'].strip().splitlines()[-1]}")
                for line in server_log:
                    e2_run.log(f"  server.log: {line}")
                if failure["status"] != "failed":
                    e2_run.log(f"  {spec.name}: its runs skipped")
                    break
    finished = e2_run.finished_runs(campaign_dir)
    summary = {"finished": sum(1 for key in measured if key in finished), "total": len(measured),
               "not_finished": [f"{name} {run}" for name, run in measured if (name, run) not in finished]}
    e2_run.log(f"campaign {campaign}: {summary['finished']} of {summary['total']} runs finished"
               + (f"; not finished: {summary['not_finished']} (rerun the campaign to retry them)"
                  if summary["not_finished"] else ""))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("campaign")
    parser.add_argument("--plan", action="store_true", help="print the plan and exit (CPU only)")
    parser.add_argument("--config", type=Path, default=e1_plan.DEFAULT_CONFIG)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--moe-config-dir", help="the tuned fused-MoE configs' directory (SGLANG_MOE_CONFIG_DIR), "
                                                 "in place of node.yaml's container path")
    parser.add_argument("--sglang-version", help="the SGLang version the readback requires, in place of "
                                                 "configs/engine.yaml's (the image's)")
    arguments = parser.parse_args()
    if arguments.plan:
        print(e1_plan.describe(e1_plan.plan(e1_plan.read_config(arguments.config), arguments.campaign)))
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, e2_run.raise_on_sigterm)
    node_config = yaml.safe_load(e2_run.NODE_CONFIG.read_text())
    node_config["moe_config_dir"] = arguments.moe_config_dir or node_config["moe_config_dir"]
    node_config["sglang_version"] = arguments.sglang_version
    outcome = run_campaign(arguments.campaign, arguments.config.resolve(), arguments.results_dir, node=node_config)
    raise SystemExit(0 if not outcome["not_finished"] else 1)
