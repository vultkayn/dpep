"""E1b's driver (e1b.yaml, plan.py): a campaign's engines in order, each started, read back, warmed up, its runs run,
then stopped, and its trace windows reduced. In SGLang's Python, from the checkout (native/e1b_run.sh passes the last
two options):
    python -m agentic_prefill.e1b.run <campaign> [--plan] [--config agentic_prefill/e1b/e1b.yaml]
        [--results-dir /workspace/results/e1b] [--moe-config-dir <dir>] [--sglang-version <version>]

A run is E1's (e1/run.py) with the population on every replica: B_r decodes at K_d per replica (mock prefixes,
ivsg.mock_prefix), settled; then its injections, each pinned to the active replica and held by ivsg.forward_gate until
its forward base + k period, sent send_lead_s ahead (at least min_send_lead_iterations forwards). A traced run
(plan.py traced) asks every rank, before its first injection, for a kernel trace of its last injection's window
(plan.py trace_window): decode-only forwards before its target, its chunks, a few after. After the last injection, the
trace's write and tail_iterations, the population is aborted and the run's records are checked and written; an
injection that reached its forward late is recorded, not failed. A run of m aligned prefills (plan.py
aligned_prefills) sends each injection to m replicas (plan.py active_ranks), all held until the same forward: one
injection record per replica, with the same index. Once the engine has stopped, every window of its
start is reduced (windows.py reduce_windows), its traces deleted unless keep_traces.

Under <results_dir>/<campaign>/: as E1's (plan.json, e1b.yaml, engine.yaml, checkout.txt, steps.jsonl,
failures.jsonl), and per engine start <engine>-<attempt>/ (client/engine.py's layout: server_command.json,
server.log, readback.json, plugin_logs/, traces/<profile_id>/) with:
- records.jsonl, appended per run once its checks pass:
  - engine: the engine's spec, launch flags, the active rank, and the KV need of the active replica and of the others;
  - injection: E1's fields (run, index, rank, rid, new_tokens, cached_tokens, target_forward_ct, send_forward_ct,
    send_ns, response_ns, meta_info, chunks, expected_chunks, late_forwards), traced, and for the traced one
    chunks_traced (its chunk forwards inside the window);
  - profile_window: run, injection (its index), rid (the active replica's), profile_id, trace_dir, ranks, first_forward_ct,
    last_forward_ct, trace_files (written once the window ended);
  - run: E1's fields (the RunSpec's, chunk_tokens, batching, active_rank, population [B_r, K_d], base_forward_ct,
    first_forward_ct, settled_forward_ct, last_forward_ct, step_ms_estimate, send_lead_iterations, late_events,
    start_ns, end_ns), active_ranks, ranks, and the window's trace_first_forward_ct and trace_last_forward_ct (None untraced);
- trace_costs.jsonl: the windows' costs per traced forward (windows.py).
"""
import argparse
import asyncio
import json
import math
import shutil
import signal
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import yaml

from agentic_prefill.e1 import run as e1_run
from agentic_prefill.e1b import plan as e1b_plan
from agentic_prefill.e1b.windows import TRACE_COSTS_FILE, reduce_windows
from agentic_prefill.e2 import plan as e2_plan
from agentic_prefill.e2 import run as e2_run
from client import engine, inject
from client import requests as client_requests
from client.replay import client_session

DEFAULT_RESULTS_DIR = Path("/workspace/results/e1b")
RECORDS_FILE = e1_run.RECORDS_FILE
EngineRunState = e1_run.EngineRunState


# ----------------------------------------------------------------------------------------------- the engine


def readback_sglang(handle: e2_run.EngineHandle, engine_config: dict, platform_config: dict, config: dict,
                    spec: e2_plan.EngineSpec, runs: list) -> dict:
    """e2/run.py readback_sglang's checks (client/preflight.py check_readback), and every replica's KV pool against
    its need: a replica that receives prefills its population and one injection (plan.py capacity_tokens), the others
    their population. Writes readback.json; fails on a failure."""
    from client import preflight
    server_info = engine.read_server_info(handle.server_url)
    command = json.loads((handle.run_dir / "server_command.json").read_text())
    server_log = (handle.run_dir / "server.log").read_text(errors="replace")
    failures = preflight.check_readback(server_info, command, server_log, engine_config, platform_config, False)
    moe = [failure for failure in failures if "tuned config" in failure]
    warnings = [] if config["engine"]["require_tuned_moe"] else moe
    failures = [failure for failure in failures if failure not in warnings]
    active = e1b_plan.active_ranks(config, spec.attn_dp_size, max(run.aligned_prefills for run in runs))
    needs = {"active": e1b_plan.capacity_tokens(runs),
             "other": max(e1b_plan.population_capacity_tokens(run) for run in runs)}
    capacities = [state["memory_usage"]["token_capacity"] for state in server_info["internal_states"]]
    for rank, capacity in enumerate(capacities):
        need = needs["active" if rank in active else "other"]
        if capacity < need:
            failures.append(f"rank {rank}: KV pool {capacity:,} tokens < {need:,} needed at mem_fraction_static "
                            f"{server_info.get('mem_fraction_static')}: raise e1b.yaml "
                            f"engine.mem_fraction_static_by_engine {spec.name}")
    report = {"failures": failures, "warnings": warnings, "kv_need_tokens": needs, "kv_capacity_tokens": capacities,
              "server_info": server_info}
    (handle.run_dir / "readback.json").write_text(json.dumps(report, indent=1, default=str))
    for warning in warnings:
        print(f"    warning: {warning}", flush=True)
    assert not failures, failures
    return report


SGLANG = e2_run.Launcher(e2_run.start_sglang, readback_sglang, e2_run.check_full_attention_model)


# ----------------------------------------------------------------------------------------------- one run


async def request_trace(state: EngineRunState, run: e1b_plan.RunSpec, base: int) -> dict:
    """Ask every rank for the trace of the run's window (plan.py trace_window); returns its profile_window record so
    far. Fails if a rank may start it late: one already at its first forward would start at its next instead
    (client/engine.py start_profile)."""
    spec, follower = state.spec, state.follower
    index, first, last = e1b_plan.trace_window(state.config, run, base)
    profile_id = f"{spec.name}-{run.name}"
    trace_dir = state.handle.run_dir / engine.TRACES_SUBDIR / profile_id
    await asyncio.to_thread(engine.start_profile, state.handle.server_url, trace_dir, first, last - first + 1,
                            state.engine_config["profile_activities"], profile_id)
    follower.read_new_rows()
    # Every rank had accepted the request, then launched at most one forward past its latest logged one (the
    # overlap scheduler).
    assert max(follower.logged_forward_cts()) + 1 < first, (profile_id, "the window would start late: raise "
                                                            "baseline_iterations", first, follower.logged_forward_cts())
    return {"record": "profile_window", "run": run.name, "injection": index, "profile_id": profile_id,
            "trace_dir": str(trace_dir), "ranks": spec.attn_dp_size, "first_forward_ct": first,
            "last_forward_ct": last}


async def run_one(state: EngineRunState, run: e1b_plan.RunSpec, records_path: Path) -> dict:
    """One run (module docstring). Appends its records to records_path once its checks pass; returns its run
    record. Fails if the population does not decode whole on every replica until its abort, if a request was
    retracted, on a check of e1/run.py check_injection, if two injections overlapped (a late one ran into the next)
    or if a trace window would start late."""
    config, follower, session, spec = state.config, state.follower, state.session, state.spec
    pacing, active, ranks = config["pacing"], config["active_rank"], spec.attn_dp_size
    active_ranks = e1b_plan.active_ranks(config, ranks, run.aligned_prefills)
    server_url = state.handle.server_url
    started_ns = time.monotonic_ns()
    expected_decodes = [run.decodes] * ranks

    follower.read_new_rows()
    first_forward_ct = follower.latest_forward_ct() + 1
    follower.population = inject.start_population(
        session, run.name, [(run.decodes, run.decode_context_tokens)] * ranks, state.request_indices,
        run.population_max_new_tokens, tuple(state.engine_config["random_token_id_range"]), e1_run.TOKEN_ID_SEED)
    await follower.wait_until(lambda: all(rid in follower.chunks for rid in follower.population)
                              and follower.decodes_per_rank() == expected_decodes, f"running population of {run.name}")
    await follower.wait_for_iterations(run.settle_iterations)
    settled_forward_ct = follower.latest_forward_ct()
    step_ms = follower.median_step_ms(min(16, run.settle_iterations - 1))
    lead = max(pacing["min_send_lead_iterations"], math.ceil(pacing["send_lead_s"] * 1000 / step_ms))
    base = follower.latest_forward_ct() + max(lead + 2, run.baseline_iterations + 1)
    window = await request_trace(state, run, base) if e1b_plan.traced(config, run) else None

    events = []
    for index in range(run.events):
        target = base + index * run.period
        await follower.wait_until(lambda: follower.latest_forward_ct() >= target - lead, f"send of forward {target}")
        e2_run.prune_injection_tasks(follower)
        for rank in active_ranks:   # held by the forward gate until the same forward
            request_index = next(state.request_indices)
            rid = client_requests.request_id(run.name, request_index)
            record = {"record": "injection", "run": run.name, "index": index, "rank": rank, "rid": rid,
                      "cached_tokens": run.cached_tokens, "new_tokens": run.new_tokens, "target_forward_ct": target,
                      "send_forward_ct": follower.latest_forward_ct(),
                      "traced": window is not None and index == window["injection"]}
            body = e1_run.injection_body(state, rid, request_index, run, target, rank)
            follower.injection_tasks.append(asyncio.create_task(inject.post_timed(session, body, record)))
            events.append(record)
    context_and_new = run.cached_tokens + run.new_tokens
    await follower.wait_until(lambda: all(follower.prefilled_tokens(record["rid"]) == context_and_new
                                          for record in events), f"last injection's chunks of {run.name}")
    await asyncio.wait_for(asyncio.gather(*follower.injection_tasks), pacing["engine_wait_timeout_s"])
    follower.injection_tasks = []
    follower.read_new_rows()
    # The trace is written in the forward after its window, before it runs (client/engine.py start_profile).
    end_forward_ct = max(follower.latest_forward_ct(), window["last_forward_ct"] + 1 if window else 0) \
        + run.tail_iterations
    await follower.wait_until(lambda: follower.latest_forward_ct() >= end_forward_ct, f"end of {run.name}")
    last_forward_ct = follower.latest_forward_ct()
    follower.check_requests()
    assert follower.decodes_per_rank() == expected_decodes, (run.name, follower.decodes_per_rank())
    population_tasks, follower.population = list(follower.population.values()), {}
    engine.abort_all_requests(server_url)
    responses = await asyncio.wait_for(asyncio.gather(*population_tasks), pacing["engine_wait_timeout_s"])
    assert all(response["meta_info"]["num_retractions"] == 0 for response in responses), (run.name, "retraction")

    for record in events:
        e1_run.check_injection(record, run, spec, record["rank"], follower)
    by_index = [[record for record in events if record["index"] == index] for index in range(run.events)]
    spans = sorted((min(record["chunks"][0][0] for record in members),
                    max(record["chunks"][-1][0] for record in members)) for members in by_index)
    assert all(earlier[1] < later[0] for earlier, later in zip(spans, spans[1:])), (run.name, "events overlapped",
                                                                                    spans)
    assert spans[-1][1] <= last_forward_ct, (run.name, "the last event ended after the abort")
    if window:
        for record in by_index[window["injection"]]:
            record["chunks_traced"] = sum(window["first_forward_ct"] <= chunk[0] <= window["last_forward_ct"]
                                          for chunk in record["chunks"])
        window["rid"] = next(record["rid"] for record in by_index[window["injection"]] if record["rank"] == active)
        window["trace_files"] = len(list(Path(window["trace_dir"]).glob("*.trace.json.gz")))
    run_record = {"record": "run", **asdict(run), "chunk_tokens": spec.chunk_tokens, "batching": spec.batching,
                  "active_rank": active, "active_ranks": active_ranks, "ranks": ranks,
                  "population": [run.decodes, run.decode_context_tokens],
                  "base_forward_ct": base, "first_forward_ct": first_forward_ct,
                  "settled_forward_ct": settled_forward_ct, "last_forward_ct": last_forward_ct,
                  "trace_first_forward_ct": window["first_forward_ct"] if window else None,
                  "trace_last_forward_ct": window["last_forward_ct"] if window else None,
                  "step_ms_estimate": step_ms, "send_lead_iterations": lead,
                  "late_events": sum(record["late_forwards"] > 0 for record in events),
                  "start_ns": started_ns, "end_ns": time.monotonic_ns()}
    inject.append_records(records_path, [*events, *([window] if window else []), run_record])
    return run_record


# ----------------------------------------------------------------------------------------------- the campaign


async def run_engine_runs(state: EngineRunState, runs: list[e1b_plan.RunSpec], campaign_dir: Path,
                          failed_attempts: dict[str, int]) -> dict | None:
    """The engine's runs in order, warm-up first, until one fails (e1/run.py run_engine_runs, with this run_one).
    Returns None, or the failure: {status: failed, run, traceback}, its attempt counted in failed_attempts (a
    warm-up's against every measured run, which could not run); the engine is then to be restarted for the runs
    left."""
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
                traced = run_record["trace_first_forward_ct"] is not None
                aligned = f" on {run.aligned_prefills} replicas at once" if run.aligned_prefills > 1 else ""
                e2_run.log(f"    {run_record['events']} injections{aligned}, {run_record['late_events']} late, step "
                           f"~{run_record['step_ms_estimate']:.1f} ms, lead {run_record['send_lead_iterations']} "
                           "forwards" + (f", traced forwards {run_record['trace_first_forward_ct']}-"
                                         f"{run_record['trace_last_forward_ct']}" if traced else ""))
        finally:
            pending = [*state.follower.population.values(), *state.follower.injection_tasks]
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
    return None


def run_campaign(campaign: str, config_path: Path, results_dir: Path, launcher: e2_run.Launcher = SGLANG,
                 node: dict | None = None) -> dict:
    """Every engine of the campaign with runs left (e1/run.py run_campaign's loop): an engine is started again after
    a failed run, for the runs left, while a run has attempts left (pacing.run_attempts); an engine that fails to
    start or to read back is skipped. Once an engine has stopped, its windows are reduced. Returns {finished, total,
    not_finished}: the campaign's measured runs."""
    from agentic_prefill.zgrid.run import server_error_lines
    campaign_plan = e1b_plan.plan(e1b_plan.read_config(config_path), campaign)
    resolved = campaign_plan.config
    node = node or yaml.safe_load(e2_run.NODE_CONFIG.read_text())
    campaign_dir = results_dir / campaign
    campaign_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, campaign_dir / "e1b.yaml")
    shutil.copyfile(e2_run.REPOSITORY / "configs" / "engine.yaml", campaign_dir / "engine.yaml")
    (campaign_dir / "checkout.txt").write_text(e2_run.checkout_commit() + "\n")
    (campaign_dir / "plan.json").write_text(json.dumps(
        {"engines": [asdict(spec) for spec in campaign_plan.engines],
         "runs": {name: [asdict(run) for run in runs] for name, runs in campaign_plan.runs.items()}}, indent=1))
    print(e1b_plan.describe(campaign_plan), flush=True)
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
            attempt = len(e1_run.engine_dirs(campaign_dir, spec.name)) + 1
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
                            "active_rank": resolved["active_rank"], "kv_need_tokens": e1b_plan.capacity_tokens(runs),
                            "kv_need_other_tokens": max(e1b_plan.population_capacity_tokens(run) for run in runs)}])
                        follower = inject.StepLogFollower(run_dir / engine.PLUGIN_LOGS_SUBDIR / "steplog",
                                                          spec.attn_dp_size, resolved["pacing"]["step_log_poll_s"],
                                                          resolved["pacing"]["engine_wait_timeout_s"])
                        state = EngineRunState(handle, spec, resolved, engine_config, None, follower)
                        failure = asyncio.run(run_engine_runs(state, [run for run in runs if run.warmup] + pending,
                                                              campaign_dir, failed_attempts))
                finally:
                    handle.stop()
                try:   # a window's failure is its row; this catches the rest, so that no run is lost
                    counts = reduce_windows(run_dir, engine_config["moe_layers"], resolved["keep_traces"])
                except Exception:   # noqa: BLE001: summarize.py reduces the windows left
                    e2_run.log(f"  {spec.name}: trace reduction failed, left to summarize.py: "
                               f"{traceback.format_exc().strip().splitlines()[-1]}")
                    counts = {"reduced": 0, "failed": 0}
                if counts["reduced"] or counts["failed"]:
                    e2_run.log(f"  {spec.name}: trace windows reduced {counts['reduced']}, failed {counts['failed']}"
                               + (f" (errors in {run_dir.name}/{TRACE_COSTS_FILE}, traces kept)"
                                  if counts["failed"] else ""))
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
    parser.add_argument("--config", type=Path, default=e1b_plan.DEFAULT_CONFIG)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--moe-config-dir", help="the tuned fused-MoE configs' directory (SGLANG_MOE_CONFIG_DIR), "
                                                 "in place of node.yaml's container path")
    parser.add_argument("--sglang-version", help="the SGLang version the readback requires, in place of "
                                                 "configs/engine.yaml's (the image's)")
    arguments = parser.parse_args()
    if arguments.plan:
        print(e1b_plan.describe(e1b_plan.plan(e1b_plan.read_config(arguments.config), arguments.campaign)))
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, e2_run.raise_on_sigterm)
    node_config = yaml.safe_load(e2_run.NODE_CONFIG.read_text())
    node_config["moe_config_dir"] = arguments.moe_config_dir or node_config["moe_config_dir"]
    node_config["sglang_version"] = arguments.sglang_version
    outcome = run_campaign(arguments.campaign, arguments.config.resolve(), arguments.results_dir, node=node_config)
    raise SystemExit(0 if not outcome["not_finished"] else 1)
