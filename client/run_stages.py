"""The stages of one platform (PLAN §6.1, §6.4): the stages file's engine loads in order, each started in
a run directory of its own, its steps run, then stopped. The only command the pod runs (pod/stages.sh):
    python -m client.run_stages <configs_dir> <platform_name> <results_dir>

Under <results_dir>/<platform_name>/:
- steps.jsonl: one line per finished step (stage index, load, step, run_dir). A rerun after a failure
  skips them, and starts each stage with steps left in a new run directory: a run directory holds one
  engine start, whose step log restarts at forward 1. Each replay is a step of its own
  (replays:<policy>-<rate>), so that a failure costs one replay;
- <stage index>-<load or no_engine>-<attempt>/: a stage's run directory (client/engine.py's subdirectories), with
  configs/ (the configs as run), server.log, server_command.json, and each step's records and report
  (<step>.json: its failures and what it measured; readback.json holds /server_info);
- fit/: the cost file and its report, the simulated ceilings, the measured ceilings and the rates.

Every module gets engine.yaml with the platform's server_flags merged in, so that the bring-up's single
rank reaches them all. A step that sends requests flushes the radix cache first: every step draws its
token ids from request index 0 (D10).
"""
import argparse
import asyncio
import itertools
import json
import math
import multiprocessing
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from analysis import ceiling, compare, fit, traces
from client import engine, inject, preflight, replay
from client import requests as client_requests

REPOSITORY = Path(__file__).resolve().parent.parent


@dataclass
class PlatformRun:
    """What the steps share: the configs (engine's server_flags merged with the platform's), where they
    and the results are, the steps finished so far (by (stage index, step): their run directory), and
    fit's background process. A class because the steps of every stage read and extend it."""
    configs: dict
    configs_dir: Path
    platform_name: str
    platform_dir: Path
    finished_steps: dict[tuple[int, str], Path]
    fit_process: multiprocessing.Process | None = field(default=None)


def read_configs(configs_dir: Path, platform_name: str) -> dict:
    """Every config file by name (engine, platform, cells, preflight, replay, stages), engine's
    server_flags merged with the platform's, which win; the cells and stages files the platform names."""
    read = lambda name: yaml.safe_load((configs_dir / f"{name}.yaml").read_text())
    platform_config = read(f"platform_{platform_name}")
    engine_config = read("engine")
    engine_config["server_flags"] = {**engine_config["server_flags"], **platform_config["server_flags"]}
    return {"engine": engine_config, "platform": platform_config,
            "cells": read(platform_config["cells_file"].removesuffix(".yaml")),
            "preflight": read("preflight"), "replay": read("replay"),
            "stages": read(platform_config["stages_file"].removesuffix(".yaml"))}


def finish_step(run: PlatformRun, stage_index: int, load_name: str | None, step: str, run_dir: Path) -> None:
    """Record a finished step in steps.jsonl and in run.finished_steps."""
    record = {"stage": stage_index, "load": load_name, "step": step, "run_dir": str(run_dir), "finished_at": time.time()}
    with (run.platform_dir / "steps.jsonl").open("a") as steps_file:
        steps_file.write(json.dumps(record) + "\n")
    run.finished_steps[(stage_index, step)] = run_dir


def write_report(run_dir: Path, step: str, failures: list[str], measured: dict) -> None:
    """<run_dir>/<step>.json: the step's failures and what it measured; fails if there is a failure."""
    (run_dir / f"{step}.json").write_text(json.dumps({"failures": failures, **measured}, indent=1, default=str))
    assert not failures, (step, failures)


def runs_of(run: PlatformRun, step: str) -> list[Path]:
    """The run directories of every finished step named step, in stage order."""
    return [run_dir for (_, name), run_dir in sorted(run.finished_steps.items()) if name == step]


def hardware_checks(run: PlatformRun, stage_index: int, stage: dict, run_dir: Path) -> None:
    """PF1-PF3 and the MoE scan (pod/hardware_checks.sh), then PF1's checks and PF2's link laws."""
    subprocess.run(["bash", str(REPOSITORY / "pod" / "hardware_checks.sh"), str(run.configs_dir), run.platform_name,
                    str(run_dir)], check=True)
    gpu_names = (run_dir / "pf1_gpu_names.txt").read_text().splitlines()
    failures = preflight.check_topology(gpu_names, (run_dir / "pf1_topology.txt").read_text(), run.configs["platform"])
    link_laws = {path.stem: preflight.fit_link_law(path) for path in sorted((run_dir / "pf2_nccl_tests").glob("*.txt"))}
    write_report(run_dir, "hardware_checks", failures, {"gpu_names": gpu_names, "link_laws": link_laws})


def readback(run: PlatformRun, stage_index: int, stage: dict, run_dir: Path) -> None:
    """PF3 and PF4's readback of the running engine."""
    engine_config = run.configs["engine"]
    server_info = engine.read_server_info(engine_config["server_url"])
    command = json.loads((run_dir / "server_command.json").read_text())
    failures = preflight.check_readback(server_info, command, (run_dir / "server.log").read_text(), engine_config,
                                        run.configs["platform"], engine.pins_kv_pool(engine_config, stage["load"]))
    write_report(run_dir, "readback", failures, {"server_info": server_info})


def routing_check(run: PlatformRun, stage_index: int, stage: dict, run_dir: Path) -> None:
    """PF5."""
    failures = asyncio.run(preflight.check_routing_and_plugins(run.configs["engine"], run.configs["cells"],
                                                               run.configs["preflight"], run_dir))
    write_report(run_dir, "routing_check", failures, {})


def census(run: PlatformRun, stage_index: int, stage: dict, run_dir: Path) -> None:
    """PF6 and PF8 on one profile window."""
    configs = run.configs
    window = asyncio.run(preflight.run_census_window(configs["engine"], configs["cells"], configs["preflight"], run_dir))
    kernel_classes_path = run.configs_dir / "kernel_classes.yaml"
    failures = preflight.check_kernel_census(window, kernel_classes_path, configs["preflight"], run_dir / "kernel_census.csv")
    failures += preflight.check_clock_alignment(window, kernel_classes_path, configs["engine"]["moe_layers"],
                                                configs["preflight"]["clock_skew_tolerance_us"])
    write_report(run_dir, "census", failures, {"window": window})


def cells(run: PlatformRun, stage_index: int, stage: dict, run_dir: Path) -> None:
    """The load's cells of the platform's cells file, then their profile windows reduced to
    <run_dir>/trace_costs.jsonl, which fit.py reads."""
    configs = run.configs
    load_cells = [cell for cell in configs["cells"]["cells"] if cell["load"] == stage["load"]]
    asyncio.run(inject.run_cells(configs["engine"], configs["cells"], load_cells, run_dir, run_dir / "cells.jsonl"))
    windows = [record for record in map(json.loads, (run_dir / "cells.jsonl").read_text().splitlines())
               if record["record"] == "profile_window"]
    traces.reduce_traces(windows, run.configs_dir / "kernel_classes.yaml", configs["engine"]["moe_layers"],
                         run_dir / traces.TRACE_COSTS_FILE, delete_traces=False)


def overhead_check(run: PlatformRun, stage_index: int, stage: dict, run_dir: Path) -> None:
    """PF7 on the D cell of this stage's cells step (an earlier run directory after a rerun)."""
    iterations = fit.cell_iterations(run.finished_steps[(stage_index, "cells")])
    failures = preflight.check_tracing_overhead(iterations, run.configs["preflight"]["traced_vs_plain_tolerance"])
    write_report(run_dir, "overhead_check", failures, {})


def peak_memory(run: PlatformRun, stage_index: int, stage: dict, run_dir: Path) -> None:
    """PF4's peak memory, after the load's worst iterations (preflight.peak_memory_cell)."""
    configs = run.configs
    peak_cell = preflight.peak_memory_cell(stage["load"], configs["preflight"],
                                           configs["engine"]["server_flags"]["attn_dp_size"])
    asyncio.run(inject.run_cells(configs["engine"], configs["cells"], [peak_cell], run_dir, run_dir / "peak_memory.jsonl"))
    gpu_memory_mib = preflight.read_gpu_memory_mib()
    write_report(run_dir, "peak_memory", preflight.check_peak_memory(gpu_memory_mib, configs["preflight"], configs["platform"]),
                 {"gpu_memory_mib": gpu_memory_mib})


def fit_and_simulate(configs: dict, cell_run_dirs: list[Path], moe_scan_path: Path, fit_dir: Path) -> None:
    """The cost fit (analysis/fit.py), then each policy's simulated ceiling with its constants
    (analysis/compare.py). Writes fit_dir/costs.yaml, its report and simulated_ceilings.json
    (completions per ms, per policy)."""
    preflight_config, platform_config, replay_config = configs["preflight"], configs["platform"], configs["replay"]
    cost_file = fit_dir / "costs.yaml"
    fit.fit_platform(cell_run_dirs, moe_scan_path, range(*preflight_config["moe_scan"]["staircase_width_candidates"]),
                     preflight_config["attention_waves"], platform_config["kv_pool_tokens"], cost_file)
    workload_args = client_requests.simulator_workload_args(
        replay_config["workload"], replay_config["simulated_ceiling_requests"],
        replay_config["simulated_ceiling_rate_per_ms"], replay_config["seed"])
    system_args = compare.simulator_system_args(configs["engine"], platform_config, replay_config,
                                                replay_config["simulator_load_balancer"])
    ceilings = {policy: compare.simulated_ceiling([*settings["simulator_args"], *workload_args, *system_args], cost_file)
                for policy, settings in replay_config["policies"].items()}
    (fit_dir / "simulated_ceilings.json").write_text(json.dumps(ceilings, indent=1))


def fit_inputs(run: PlatformRun) -> tuple:
    """fit_and_simulate's arguments: the configs, the cells' run directories, the MoE scan, fit/."""
    return (run.configs, runs_of(run, "cells"), runs_of(run, "hardware_checks")[0] / "moe_scan.csv",
            run.platform_dir / "fit")


def fit_step(run: PlatformRun, stage_index: int, stage: dict, run_dir: Path) -> None:
    """Start fit_and_simulate in a background process, on the CPU while the GPUs run the ceiling probes;
    choose_rates waits for it. Daemonic: it dies with this process, and a rerun fits again."""
    (run.platform_dir / "fit").mkdir(exist_ok=True)
    run.fit_process = multiprocessing.get_context("spawn").Process(target=fit_and_simulate, args=fit_inputs(run),
                                                                   daemon=True)
    run.fit_process.start()


def ceiling_probe(run: PlatformRun, stage_index: int, stage: dict, run_dir: Path) -> None:
    """The closed-loop probe of the load's policy (replay.py probe_ceiling), its records in
    <run_dir>/replays/probe-<policy>.jsonl. Its request list has replay.yaml ceiling_probe's own seed,
    its arrival times unused."""
    configs = run.configs
    engine_config, replay_config = configs["engine"], configs["replay"]
    probe = replay_config["ceiling_probe"]
    [policy] = [name for name, settings in replay_config["policies"].items() if settings["load"] == stage["load"]]
    request_list = client_requests.generate_request_list(replay_config["workload"], probe["requests"],
                                                         replay_config["simulated_ceiling_rate_per_ms"], probe["seed"])
    engine.flush_cache(engine_config["server_url"], engine_config["flush_timeout_s"])
    asyncio.run(replay.probe_ceiling(engine_config["server_url"], request_list, configs["platform"]["probe_requests_in_system"],
                                     probe["warmup_s"] + probe["window_s"], f"probe-{policy}",
                                     tuple(engine_config["random_token_id_range"]), probe["seed"],
                                     run_dir / "replays" / f"probe-{policy}.jsonl"))


def choose_rates(run: PlatformRun, stage_index: int, stage: dict, run_dir: Path) -> None:
    """Wait for fit's process (or fit here, in a rerun that lost it); measure each probe's ceiling
    (analysis/ceiling.py); choose the replay rates from the lowest lower bound. Writes fit/rates.json:
    rates_per_ms by rate name, and per policy the measured ceiling, its lower bound and the simulated
    one, in completions per ms."""
    fit_dir = run.platform_dir / "fit"
    if run.fit_process is not None:
        run.fit_process.join()
        assert run.fit_process.exitcode == 0, ("fit failed", run.fit_process.exitcode)
    if not (fit_dir / "simulated_ceilings.json").exists():
        fit_and_simulate(*fit_inputs(run))
    probe, replay_config = run.configs["replay"]["ceiling_probe"], run.configs["replay"]
    simulated = json.loads((fit_dir / "simulated_ceilings.json").read_text())
    ceilings, lower_ceilings_per_s = {}, {}
    for probe_dir in runs_of(run, "ceiling_probe"):
        for records_path in (probe_dir / "replays").glob("probe-*.jsonl"):
            policy = records_path.stem.removeprefix("probe-")
            measured_per_s, lower_ceilings_per_s[policy] = ceiling.measured_ceiling(
                ceiling.probe_completion_times_s(records_path), probe["warmup_s"], probe["window_s"],
                probe["batch_count"], probe["confidence"])
            ceilings[policy] = {"measured_per_ms": measured_per_s / ceiling.MS_PER_S,
                                "lower_per_ms": lower_ceilings_per_s[policy] / ceiling.MS_PER_S,
                                "simulated_per_ms": simulated[policy]}
    rates = ceiling.replay_rates(lower_ceilings_per_s, replay_config["rate_fractions"])
    (fit_dir / "rates.json").write_text(json.dumps({"rates_per_ms": rates, "ceilings": ceilings}, indent=1, default=float))


async def read_step_log_until(follower: inject.StepLogFollower, until_ns: int, read_s: float) -> None:
    """Sleep until the host monotonic clock reaches until_ns, reading the step log every read_s seconds
    meanwhile, and once more at the end: a backlog of minutes took ~180 ms to parse on the A100 bring-up,
    a stall of the loop that times the requests, and a window counted from a stale forward starts late."""
    while (remaining_s := (until_ns - time.monotonic_ns()) / replay.NS_PER_S) > 0:
        await asyncio.sleep(min(read_s, remaining_s))
        follower.read_new_rows()
    follower.read_new_rows()


def requests_in_flight(records: list[dict], due_ns: list[int], now_ns: int) -> int:
    """The replay's requests due by now_ns that have not completed: sent, or about to be."""
    return sum(1 for record, request_due_ns in zip(records, due_ns) if request_due_ns <= now_ns and record["end_ns"] is None)


def window_lead_iterations(step_ms: float, sampling: dict) -> int:
    """The forwards from the step log's latest to a window's first on a busy engine, so that every rank
    accepts the start before launching that forward: as many as start_profile's delivery
    (sampling['start_delivery_s']) lasts at step_ms per forward, plus sampling['lead_margin_iterations']
    (the overlap scheduler launches forwards before their rows are logged)."""
    return math.ceil(sampling["start_delivery_s"] * 1000 / step_ms) + sampling["lead_margin_iterations"]


def record_chunk_coverage(follower: inject.StepLogFollower, window: dict) -> None:
    """Fill an ended window's record from the step log: sampled_first_chunk_forward_ct (None if not
    logged yet), caught_sampled_chunk (whether the window traced it) and chunk_forwards (its forwards in
    which a rank ran a chunk)."""
    first, last = window["first_forward_ct"], window["last_forward_ct"]
    sampled_first = min((chunk["forward_ct"] for chunk in follower.chunks.get(window["sampled_rid"], ())), default=None)
    window["sampled_first_chunk_forward_ct"] = sampled_first
    window["caught_sampled_chunk"] = sampled_first is not None and first <= sampled_first <= last
    window["chunk_forwards"] = len({chunk["forward_ct"] for chunks in follower.chunks.values() for chunk in chunks
                                    if first <= chunk["forward_ct"] <= last})


async def sample_profile_windows(follower: inject.StepLogFollower, engine_config: dict, sampling: dict,
                                 load_name: str, replay_started: asyncio.Future, traces_dir: Path, run_name: str,
                                 windows: list[dict]) -> None:
    """Profile windows of sampling['iterations'] forwards that catch a request's first chunk (D17, revised
    2026-10-21): SGLang writes a window's trace synchronously in the scheduler (profiler_manager.py:330-342),
    so a few short windows keep the replay's timing whole, and chunk iterations, ~0.3 % of a replay's
    forwards, would escape windows placed by the clock alone. sampling['interval_s'] seconds after a window,
    the next request to arrive is sampled; its arrival time comes from the replay (replay_started: its
    start_ns and request records), whose sends the sampling does not touch.

    On a busy engine (requests in flight), the start is requested (window_lead_iterations +
    sampling['pre_arrival_iterations']) median steps (the follower's, over sampling['step_estimate_iterations'])
    before the arrival, for window_lead_iterations past the step log's latest forward, plus the load's
    sampling['chunk_delay_iterations'] (PrefillDelayer holds a lone rank's prefill for its delay passes): the
    window opens ~pre_arrival_iterations forwards before the request. An idle engine runs no forward until
    the request comes: the start is requested sampling['idle_request_lead_s'] before it, for the next forward.

    Each window's profile_window record is appended to windows when it is requested, with sampled_rid,
    engine_idle and requested_ns, its last_forward_ct None until it has ended, then record_chunk_coverage's
    fields. The start is requested in a thread, since requests are being timed meanwhile. Fails if a start
    reached the engine late. Runs until cancelled."""
    start_ns, records = await replay_started
    due_ns = [start_ns + round(record["arrival_time"] * replay.NS_PER_MS) for record in records]
    read_s = sampling["step_log_read_s"]
    for window_index in itertools.count():
        await read_step_log_until(follower, time.monotonic_ns() + round(sampling["interval_s"] * replay.NS_PER_S), read_s)
        decided_ns = time.monotonic_ns()
        step_ms = (follower.median_step_ms(sampling["step_estimate_iterations"])
                   if requests_in_flight(records, due_ns, decided_ns) else None)
        request_lead_ns = round(sampling["idle_request_lead_s"] * replay.NS_PER_S if step_ms is None else
                                (window_lead_iterations(step_ms, sampling) + sampling["pre_arrival_iterations"])
                                * step_ms * replay.NS_PER_MS)
        sampled_index = next((index for index, request_due_ns in enumerate(due_ns)
                              if request_due_ns - request_lead_ns > decided_ns), None)
        if sampled_index is None:   # every request has arrived: the replay ends with those in flight
            await asyncio.Future()
        await read_step_log_until(follower, due_ns[sampled_index] - request_lead_ns, read_s)
        requested_ns = time.monotonic_ns()
        engine_idle = requests_in_flight(records, due_ns, requested_ns) == 0
        if engine_idle:
            lead_iterations = 1
        else:
            step_ms = step_ms or follower.median_step_ms(sampling["step_estimate_iterations"])
            lead_iterations = window_lead_iterations(step_ms, sampling) + sampling["chunk_delay_iterations"][load_name]
        profile_id = f"{run_name}-w{window_index}"
        window = {"record": "profile_window", "profile_id": profile_id, "trace_dir": str(traces_dir / profile_id),
                  "num_steps": sampling["iterations"],
                  "first_forward_ct": max(follower.logged_forward_cts()) + lead_iterations, "last_forward_ct": None,
                  "sampled_rid": records[sampled_index]["rid"], "engine_idle": engine_idle, "requested_ns": requested_ns}
        windows.append(window)
        await asyncio.to_thread(engine.start_profile, engine_config["server_url"], Path(window["trace_dir"]),
                                window["first_forward_ct"], window["num_steps"], engine_config["profile_activities"],
                                profile_id)
        follower.read_new_rows()
        # No rank launched the first forward before accepting the start: an idle engine has logged no forward
        # since, a busy one is at least two short of it (it launches one ahead of its log).
        assert max(follower.logged_forward_cts()) < window["first_forward_ct"] - (0 if engine_idle else 1), \
            (profile_id, "late start")
        last_forward_ct = window["first_forward_ct"] + window["num_steps"] - 1
        await follower.wait_until(lambda: follower.latest_forward_ct() > last_forward_ct, f"end of {profile_id}")
        window["last_forward_ct"] = last_forward_ct
        record_chunk_coverage(follower, window)


def end_profile_windows(follower: inject.StepLogFollower, engine_config: dict, windows: list[dict]) -> None:
    """Once the replay has stopped and the engine is idle: end the last window if it has not, with a
    stop if it started (its last forward the latest logged), and record its chunk coverage; or drop it if
    it never started, clearing SGLang's pending start with an empty window (a start at once, then a stop,
    which resets it: profiler_manager.py:395-397, 476-489); the next replay's forwards would otherwise open
    it."""
    follower.read_new_rows()
    if not windows or windows[-1]["last_forward_ct"] is not None:
        return
    window, latest_forward_ct = windows[-1], follower.latest_forward_ct()
    server_url, activities = engine_config["server_url"], engine_config["profile_activities"]
    if latest_forward_ct >= window["first_forward_ct"] + window["num_steps"]:   # it ended by itself
        window["last_forward_ct"] = window["first_forward_ct"] + window["num_steps"] - 1
        record_chunk_coverage(follower, window)
    elif latest_forward_ct >= window["first_forward_ct"]:
        engine.stop_profile(server_url)
        window["last_forward_ct"] = latest_forward_ct
        record_chunk_coverage(follower, window)
    else:
        engine.start_profile(server_url, Path(window["trace_dir"]), None, None, activities, window["profile_id"])
        engine.stop_profile(server_url)
        shutil.rmtree(window["trace_dir"])
        windows.pop()


async def replay_with_sampled_windows(run: PlatformRun, run_dir: Path, request_list: list[dict], run_name: str,
                                      records_path: Path, load_name: str) -> list[dict]:
    """replay.replay_open_loop on the engine load load_name with sample_profile_windows alongside; then,
    the cache flushed (which waits for the engine to go idle), end_profile_windows. Returns the windows;
    fails, once the replay is over, if the sampling failed."""
    configs = run.configs
    engine_config, replay_config, cells_config = configs["engine"], configs["replay"], configs["cells"]
    follower = inject.StepLogFollower(run_dir / engine.PLUGIN_LOGS_SUBDIR / "steplog",
                                      engine_config["server_flags"]["attn_dp_size"], cells_config["step_log_poll_s"],
                                      cells_config["engine_wait_timeout_s"])
    windows = []
    replay_started = asyncio.get_running_loop().create_future()
    sampler = asyncio.create_task(sample_profile_windows(
        follower, engine_config, replay_config["sampled_windows"], load_name, replay_started,
        run_dir / engine.TRACES_SUBDIR, run_name, windows))
    measured = client_requests.measured_request_indices(len(request_list), replay_config["warmup_fraction"],
                                                        replay_config["cooldown_fraction"])
    try:
        await replay.replay_open_loop(engine_config["server_url"], request_list, measured, run_name,
                                      tuple(engine_config["random_token_id_range"]), replay_config["seed"], records_path,
                                      replay_started)
    finally:
        sampler.cancel()
        sampling_failure = (await asyncio.gather(sampler, return_exceptions=True))[0]
    engine.flush_cache(engine_config["server_url"], engine_config["flush_timeout_s"])
    end_profile_windows(follower, engine_config, windows)
    if not isinstance(sampling_failure, asyncio.CancelledError):
        raise sampling_failure
    return windows


def replays(run: PlatformRun, stage_index: int, stage: dict, run_dir: Path) -> None:
    """Every policy of the load at each of the platform's replay rates (fit/rates.json), each a step of
    its own: its request list, written with the simulator arguments that regenerate it, the cache
    flushed, the replay with sampled windows, the windows' records and their reduced trace costs. Files:
    <run_dir>/replays/<policy>-<rate>.{requests,windows}.jsonl and .jsonl (replay.py's records)."""
    configs = run.configs
    engine_config, replay_config = configs["engine"], configs["replay"]
    rates = json.loads((run.platform_dir / "fit" / "rates.json").read_text())["rates_per_ms"]
    for policy, settings in replay_config["policies"].items():
        for rate_name in configs["platform"]["replay_rates"]:
            run_name = f"{policy}-{rate_name}"
            if settings["load"] != stage["load"] or (stage_index, f"replays:{run_name}") in run.finished_steps:
                continue
            arguments = (replay_config["workload"], configs["platform"]["requests_per_run"], rates[rate_name],
                         replay_config["seed"])
            request_list = client_requests.generate_request_list(*arguments)
            replays_dir = run_dir / "replays"
            client_requests.write_request_list(replays_dir / f"{run_name}.requests.jsonl", request_list,
                                               client_requests.simulator_workload_args(*arguments),
                                               client_requests.simulator_checkout_commit())
            engine.flush_cache(engine_config["server_url"], engine_config["flush_timeout_s"])
            windows = asyncio.run(replay_with_sampled_windows(run, run_dir, request_list, run_name,
                                                              replays_dir / f"{run_name}.jsonl", settings["load"]))
            inject.append_records(replays_dir / f"{run_name}.windows.jsonl", windows)
            traces.reduce_traces(windows, run.configs_dir / "kernel_classes.yaml", engine_config["moe_layers"],
                                 run_dir / traces.TRACE_COSTS_FILE, delete_traces=False)
            finish_step(run, stage_index, stage["load"], f"replays:{run_name}", run_dir)


# The steps a stages file names (OUTLINE.md, configs/ stages.yaml).
STEPS = {"hardware_checks": hardware_checks, "readback": readback, "routing_check": routing_check, "census": census,
         "cells": cells, "overhead_check": overhead_check, "peak_memory": peak_memory, "fit": fit_step,
         "ceiling_probe": ceiling_probe, "choose_rates": choose_rates, "replays": replays}


def run_step(run: PlatformRun, stage_index: int, stage: dict, step: str, run_dir: Path) -> None:
    """Run one step of a stage and record it as finished."""
    print(f"{time.strftime('%H:%M:%S')} stage {stage_index} ({stage['load']}): {step}", flush=True)
    STEPS[step](run, stage_index, stage, run_dir)
    finish_step(run, stage_index, stage["load"], step, run_dir)


def run_platform(configs_dir: Path, platform_name: str, results_dir: Path) -> None:
    """Run the platform's stages file in order (module docstring), skipping the steps steps.jsonl records
    as finished. Fails on the first failing step, after stopping its stage's engine."""
    configs = read_configs(configs_dir, platform_name)
    engine_config = configs["engine"]
    platform_dir = results_dir / platform_name
    platform_dir.mkdir(parents=True, exist_ok=True)
    steps_path = platform_dir / "steps.jsonl"
    records = [json.loads(line) for line in steps_path.read_text().splitlines()] if steps_path.exists() else []
    stages = configs["stages"]
    assert all(stages[record["stage"]]["load"] == record["load"] for record in records), "the stages file changed"
    run = PlatformRun(configs, configs_dir, platform_name, platform_dir,
                      {(record["stage"], record["step"]): Path(record["run_dir"]) for record in records})
    for stage_index, stage in enumerate(stages):
        pending = [step for step in stage["steps"] if (stage_index, step) not in run.finished_steps]
        if not pending:
            continue
        stage_name = f"{stage_index}-{stage['load'] or 'no_engine'}"
        run_dir = platform_dir / f"{stage_name}-{len(list(platform_dir.glob(f'{stage_name}-*'))) + 1}"
        (run_dir / "configs").mkdir(parents=True)
        for config_path in configs_dir.glob("*.yaml"):   # contents only: the network volume refuses chmod (copytree)
            shutil.copyfile(config_path, run_dir / "configs" / config_path.name)
        if stage["load"] is None:
            for step in pending:
                run_step(run, stage_index, stage, step, run_dir)
            continue
        command, environment = engine.build_server_command(engine_config, configs["platform"], stage["load"], run_dir)
        (run_dir / "server_command.json").write_text(json.dumps(command))
        process = engine.start_server(command, environment, run_dir / "server.log")
        try:
            engine.wait_until_ready(engine_config["server_url"], process, engine_config["ready_timeout_s"],
                                    engine_config["server_poll_s"], run_dir / "server.log",
                                    engine_config["ready_idle_timeout_s"])
            for step in pending:
                run_step(run, stage_index, stage, step, run_dir)
        finally:
            engine.stop_server(process, engine_config["stop_timeout_s"], engine_config["server_poll_s"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("configs_dir", type=Path)
    parser.add_argument("platform_name")
    parser.add_argument("results_dir", type=Path)
    arguments = parser.parse_args()
    run_platform(arguments.configs_dir.resolve(), arguments.platform_name, arguments.results_dir)
