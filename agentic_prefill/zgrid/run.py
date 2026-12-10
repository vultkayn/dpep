"""The z-grid's driver on the node (zgrid.yaml, README "Z-grid"): per layout, one SGLang engine, every (π, c) of the
campaign's grid measured as a traced chunk alone in its rank's batch, its pre-barrier latency z read from the trace.
In SGLang's Python, from the checkout (native/zgrid_run.sh passes the last two options):
    python -m agentic_prefill.zgrid.run <campaign> [--layouts S-D8 ...] [--plan] [--config agentic_prefill/zgrid/zgrid.yaml]
        [--results-dir /workspace/results/zgrid] [--moe-config-dir <dir>] [--sglang-version <version>]

A layout's engine: E2's (e2/run.py engine_configs: configs/engine.yaml, the model, the layout's flags) with separate
batching (SGLang's default) and a per-replica chunk budget of the grid's largest c, so every injection runs as one
chunk; SGLang captures prefill CUDA graphs up to that budget, and every c of the grid is a capture size. On it,
client/inject.py run_cells (P2's controlled cells) runs one cell per (π, c): E2's decode population on every replica
but injection_rank (8 per GPU at 16K), settled, then `repeats` profiled injections [injection_rank, π, c] (a mock prefix
of π tokens, c new ones, max_new_tokens 1), each in a profile window. The chunk's replica runs nothing else, so the
chunk's forward holds it alone (P2's cell I-split); the other replicas' decodes keep the forwards running.

Once the engine has stopped, reduce_chunk_windows reads each window's trace of the chunk's replica (its first GPU's)
and writes the chunk forward's costs (analysis/traces.py): worker_cost_ms, A_w, is z. A rerun of the campaign
measures the cells not yet measured. A failed run restarts its layout's engine for the cells left, up to RUN_ATTEMPTS
failed runs per layout. The cell in progress at a failure runs last in the next run; after CELL_ATTEMPTS failed runs
it is left (a rerun of the campaign tries it again), so that a cell that crashes the server costs no other cell.

Under <results_dir>/<campaign>/:
- zgrid.yaml, engine.yaml, checkout.txt, plan.json: the configs and the plan as run;
- steps.jsonl: one line per engine start: layout, attempt, status (finished, failed, start_failed,
  readback_failed), engine_dir, cells_measured, windows_reduced, windows_failed, time;
- failures.jsonl: each failure: layout, attempt, engine_dir, status, cell (the cell in progress, if a run failed),
  traceback (the driver's), server_log (server_error_lines: server.log's lines on the failure), time;
- <layout>-<attempt>/: client/engine.py's layout (server_command.json, server.log, readback.json, plugin_logs/,
  traces/), cells.jsonl (run_cells' records: injection, profile_window, config), chunk_costs.jsonl (one row per
  profiled injection: profile_id, rid, rank, pi, c, repeat, forward_ct, worker_cost_ms, moe_ms, layers,
  kernel_group_ms, prefill_attention; or error, its traces then kept). A window's traces are deleted once reduced,
  unless keep_traces.
"""
import argparse
import asyncio
import copy
import json
import re
import shutil
import signal
import time
import traceback
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import yaml

from agentic_prefill.e2 import plan as e2_plan
from agentic_prefill.e2 import run as e2_run
from analysis import traces
from client import engine, inject

ZGRID_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = ZGRID_DIR / "zgrid.yaml"
DEFAULT_RESULTS_DIR = Path("/workspace/results/zgrid")
KERNEL_CLASSES_PATH = e2_run.REPOSITORY / "configs" / "kernel_classes.yaml"
CELLS_FILE, CHUNK_COSTS_FILE = "cells.jsonl", "chunk_costs.jsonl"
GRID_KEYS = ("context_tokens", "chunk_tokens")
RUN_ATTEMPTS = 3   # failed runs per layout and invocation, each followed by an engine start while cells are left
CELL_ATTEMPTS = 2  # failed runs a cell may be in progress in (per invocation) before it is left
SERVER_READY_LINE = "The server is fired up and ready to roll"   # SGLang's, once it serves
SERVER_ERROR_PATTERN = re.compile(r"out of memory|CUDA error|illegal memory access|NCCL (WARN|ERROR)|watchdog|sigquit|"
                                  r"Segmentation fault|Fatal Python error|core dumped|^Killed", re.IGNORECASE)
SERVER_LOG_LINES, SERVER_LOG_WIDTH = 10, 300   # server_error_lines' excerpt: at most this many lines, of this width


def read_config(path: Path = DEFAULT_CONFIG) -> dict:
    return yaml.safe_load(path.read_text())


def campaign_config(config: dict, campaign: str, layouts: list[str] | None = None) -> dict:
    """zgrid.yaml with the campaign resolved: campaign, layouts (narrowed to `layouts` if given), repeats, and the
    grid's context_tokens and chunk_tokens (the campaign's subset, if it names one)."""
    assert campaign in config["campaigns"], (campaign, "not in", list(config["campaigns"]))
    resolved = copy.deepcopy(config)
    overrides = config["campaigns"][campaign]
    resolved["campaign"] = campaign
    resolved["layouts_run"] = [layout for layout in overrides["layouts"] if not layouts or layout in layouts]
    assert not layouts or set(layouts) <= set(overrides["layouts"]), (layouts, "not all in", overrides["layouts"])
    resolved["repeats"] = overrides["repeats"]
    for key in GRID_KEYS:
        values = overrides.get(key, config["grid"][key])
        assert set(values) <= set(config["grid"][key]), (campaign, key, values, "outside the grid")
        resolved["grid"][key] = sorted(values)
    return resolved


def engine_spec(config: dict, layout: str) -> e2_plan.EngineSpec:
    """The layout's engine: separate batching, a chunk budget of the grid's largest c per replica, B_r decodes per
    replica (decodes_per_gpu x t)."""
    flags = config["layouts"][layout]
    attn_tp = flags["tp_size"] // flags["attn_dp_size"]
    return e2_plan.EngineSpec(name=layout, layout=layout, attn_dp_size=flags["attn_dp_size"], tp_size=flags["tp_size"],
                              ep_size=flags["ep_size"], batching="separate",
                              chunk_tokens=max(config["grid"]["chunk_tokens"]),
                              decodes_per_replica=config["population"]["decodes_per_gpu"] * attn_tp)


def cell_name(pi: int, c: int) -> str:
    return f"Z-pi{pi}-c{c}"


def grid_cells(config: dict, spec: e2_plan.EngineSpec) -> list[dict]:
    """run_cells' cells, one per (π, c) of the campaign's grid, π then c ascending: one configuration, the population
    on every replica but injection_rank and one injection [injection_rank, π, c], `repeats` profiled repeats."""
    rank = config["injection_rank"]
    assert 0 <= rank < spec.attn_dp_size, (rank, spec)
    population = {other: [spec.decodes_per_replica, config["population"]["context_tokens"]]
                  for other in range(spec.attn_dp_size) if other != rank}
    return [{"name": cell_name(pi, c), "load": spec.name, "plain_repeats": 0, "profiled_repeats": config["repeats"],
             "configs": [{"population": population, "injections": [[rank, pi, c]]}]}
            for pi in config["grid"]["context_tokens"] for c in config["grid"]["chunk_tokens"]]


def capacity_tokens(config: dict, spec: e2_plan.EngineSpec) -> int:
    """The KV tokens a replica's pool must hold, as SGLang's admission counts them (e2/plan.py capacity_tokens): the
    chunk's replica its longest injection, the others their decodes' contexts and reserved outputs."""
    injection = max(config["grid"]["context_tokens"]) + max(config["grid"]["chunk_tokens"]) + 1 + 1
    decodes = spec.decodes_per_replica * (config["population"]["context_tokens"]
                                          + config["cells"]["population_max_new_tokens"] + 1)
    return max(injection, decodes)


def readback_sglang(handle: e2_run.EngineHandle, engine_config: dict, platform_config: dict, config: dict,
                    spec: e2_plan.EngineSpec, cells: list) -> dict:
    """e2/run.py readback_sglang's checks, against this engine's KV need (capacity_tokens). Writes readback.json;
    fails on a failure."""
    from client import preflight
    server_info = engine.read_server_info(handle.server_url)
    command = json.loads((handle.run_dir / "server_command.json").read_text())
    server_log = (handle.run_dir / "server.log").read_text(errors="replace")
    failures = preflight.check_readback(server_info, command, server_log, engine_config, platform_config, False)
    moe = [failure for failure in failures if "tuned config" in failure]
    warnings = [] if config["engine"]["require_tuned_moe"] else moe
    failures = [failure for failure in failures if failure not in warnings]
    need = capacity_tokens(config, spec)
    capacities = [state["memory_usage"]["token_capacity"] for state in server_info["internal_states"]]
    failures += [f"rank {rank}: KV pool {capacity:,} tokens < {need:,} needed at mem_fraction_static "
                 f"{server_info.get('mem_fraction_static')}: raise zgrid.yaml engine.mem_fraction_static_by_engine "
                 f"{spec.name}" for rank, capacity in enumerate(capacities) if capacity < need]
    report = {"failures": failures, "warnings": warnings, "kv_need_tokens": need, "kv_capacity_tokens": capacities,
              "server_info": server_info}
    (handle.run_dir / "readback.json").write_text(json.dumps(report, indent=1, default=str))
    for warning in warnings:
        print(f"    warning: {warning}", flush=True)
    assert not failures, failures
    return report


SGLANG = e2_run.Launcher(e2_run.start_sglang, readback_sglang, e2_run.check_full_attention_model)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def engine_dirs(campaign_dir: Path, layout: str) -> list[Path]:
    """The layout's engine starts, in attempt order."""
    return sorted(campaign_dir.glob(f"{layout}-[0-9]*"), key=lambda path: int(path.name.rsplit("-", 1)[1]))


def cell_key(cell: dict) -> tuple[int, int]:
    """(π, c) of a grid_cells cell."""
    return tuple(cell["configs"][0]["injections"][0][1:])


def run_measured(run_dir: Path) -> set[tuple[int, int]]:
    """(π, c) of the cells whose configuration passed run_cells' checks in one engine start."""
    return {(record["injections"][0][1], record["injections"][0][2])
            for record in read_jsonl(run_dir / CELLS_FILE) if record["record"] == "config"}


def measured_cells(campaign_dir: Path, layout: str) -> set[tuple[int, int]]:
    """(π, c) of the layout's cells whose configuration passed run_cells' checks, in any engine start."""
    return set().union(*map(run_measured, engine_dirs(campaign_dir, layout)))


def server_error_lines(log_path: Path) -> list[str]:
    """What server.log says of a failure, a few lines short enough to type back: the first traceback after the
    server became ready (in the whole log if it never did), as its first line, its last two frames and its
    exception; the first further lines naming an out-of-memory, a CUDA or NCCL error, the watchdog, a SIGQUIT or a
    crash; how many tracebacks the log holds (one per failing rank, typically). Without any: the log's last lines.
    [] without a log."""
    if not log_path.exists():
        return []
    lines = log_path.read_text(errors="replace").splitlines()
    ready = max((index for index, line in enumerate(lines) if SERVER_READY_LINE in line), default=-1)
    lines = lines[ready + 1:]
    starts = [index for index, line in enumerate(lines) if "Traceback (most recent call last)" in line]
    excerpt = []
    if starts:
        first = starts[0]
        end = next((index for index in range(first + 1, len(lines)) if lines[index] and not lines[index][0].isspace()),
                   len(lines) - 1)
        frames = [line for line in lines[first + 1:end] if line.lstrip().startswith("File ")]
        excerpt += [lines[first], *frames[-2:], lines[end]]

    def bare(line: str) -> str:   # without SGLang's "[time DP0 TP0 EP0] " prefix
        return re.sub(r"^\[[^\]]*\]\s*", "", line)

    seen = {bare(line) for line in excerpt}
    for line in lines:
        if SERVER_ERROR_PATTERN.search(bare(line)) and bare(line) not in seen and len(excerpt) < SERVER_LOG_LINES - 1:
            excerpt.append(line)
            seen.add(bare(line))
    if len(starts) > 1:
        excerpt.append(f"({len(starts)} tracebacks in server.log)")
    if not excerpt:
        excerpt = ["(no traceback or error line after the server became ready; its last lines:)", *lines[-3:]]
    return [line if len(line) <= SERVER_LOG_WIDTH else line[:SERVER_LOG_WIDTH] + " ..."
            for line in excerpt[:SERVER_LOG_LINES]]


def reduce_chunk_windows(run_dir: Path, moe_layers: int, keep_traces: bool) -> dict:
    """Append to run_dir/chunk_costs.jsonl one row per profiled injection of run_dir/cells.jsonl not reduced yet:
    the chunk forward's costs on the injection's rank, from its window's trace of that rank (its first GPU's:
    analysis/traces.py split_iterations, rank_layers, prefill_attention). A window that does not split gets a row
    with its error and keeps its traces (native/trace_census.sh reads them); the others' traces are deleted unless
    keep_traces. Returns {reduced, failed}: this call's rows."""
    records = read_jsonl(run_dir / CELLS_FILE)
    windows = {record["profile_id"]: record for record in records if record["record"] == "profile_window"}
    done = {row["profile_id"] for row in read_jsonl(run_dir / CHUNK_COSTS_FILE)}
    kernel_classes = traces.load_kernel_classes(KERNEL_CLASSES_PATH)
    counts = {"reduced": 0, "failed": 0}
    for injection in records:
        if injection["record"] != "injection" or injection["profile_id"] is None or injection["profile_id"] in done:
            continue
        window = windows[injection["profile_id"]]
        trace_dir = run_dir / engine.TRACES_SUBDIR / window["profile_id"]
        row = {"profile_id": window["profile_id"], "rid": injection["rid"], "rank": injection["rank"],
               "pi": injection["history_tokens"], "c": injection["chunk_tokens"], "repeat": injection["repeat"],
               "forward_ct": injection["forward_ct"]}
        try:
            path = traces.window_trace_paths(trace_dir)[injection["rank"]]
            forward_cts = list(range(window["first_forward_ct"], window["last_forward_ct"] + 1))
            kernels = traces.split_iterations(traces.read_gpu_kernels(path), forward_cts, kernel_classes,
                                              moe_layers)[injection["forward_ct"]]
            layers, group_ms = traces.rank_layers(kernels)
            row |= {"worker_cost_ms": sum(layer["own_us"] for layer in layers) / traces.US_PER_MS,
                    "moe_ms": sum(layer[traces.COMBINE][0] - layer[traces.GATHER][1]
                                  for layer in layers) / traces.US_PER_MS,
                    "layers": len(layers), "kernel_group_ms": group_ms,
                    "prefill_attention": traces.prefill_attention(kernels)}
        except Exception as error:   # noqa: BLE001: recorded, the traces kept for the census
            row["error"] = f"{type(error).__name__}: {error}"
        inject.append_records(run_dir / CHUNK_COSTS_FILE, [row])
        counts["failed" if "error" in row else "reduced"] += 1
        if "error" not in row and not keep_traces:
            shutil.rmtree(trace_dir, ignore_errors=True)
    return counts


def estimate_s(config: dict, n_cells: int, engines: int) -> float:
    estimates = config["estimates"]
    return engines * estimates["engine_start_s"] + n_cells * (
        estimates["config_s"] + config["repeats"] * (estimates["injection_s"] + estimates["reduce_window_s"]))


def describe(config: dict, pending: dict[str, list[dict]]) -> str:
    """The plan: per layout its engine and the cells left, and the time estimate."""
    grid = config["grid"]
    lines = [f"z-grid campaign '{config['campaign']}': π ∈ {grid['context_tokens']}, c ∈ {grid['chunk_tokens']}, "
             f"{config['repeats']} profiled repeats per cell; the chunk on replica {config['injection_rank']}, "
             f"{config['population']['decodes_per_gpu']} decodes per GPU at {config['population']['context_tokens']} "
             "on the others"]
    for layout in config["layouts_run"]:
        spec = engine_spec(config, layout)
        cells = pending[layout]
        lines.append(f"{layout}: (d, t, e) = ({spec.attn_dp_size}, {spec.attn_tp_size}, {spec.ep_size}), "
                     f"B_r = {spec.decodes_per_replica}, --chunked-prefill-size "
                     f"{spec.load_flags()['chunked_prefill_size']} (separate batching)"
                     + (f", --mem-fraction-static {fraction}" if (fraction := e2_plan.mem_fraction_static(config, spec))
                        is not None else "") + ", KV need "
                     f"{capacity_tokens(config, spec):,} tokens/replica; {len(cells)} of "
                     f"{len(grid['context_tokens']) * len(grid['chunk_tokens'])} cells left"
                     + (f", ~{estimate_s(config, len(cells), 1) / 60:.0f} min" if cells else ""))
    total = estimate_s(config, sum(map(len, pending.values())), sum(1 for cells in pending.values() if cells))
    lines.append(f"estimate: {total / 60:.0f} min (zgrid.yaml estimates; the first engine start adds JIT compiles)")
    return "\n".join(lines)


def pending_cells(config: dict, campaign_dir: Path) -> dict[str, list[dict]]:
    pending = {}
    for layout in config["layouts_run"]:
        done = measured_cells(campaign_dir, layout)
        pending[layout] = [cell for cell in grid_cells(config, engine_spec(config, layout)) if cell_key(cell) not in done]
    return pending


def run_campaign(campaign: str, config_path: Path, results_dir: Path, launcher: e2_run.Launcher = SGLANG,
                 node: dict | None = None, layouts: list[str] | None = None,
                 reduce=reduce_chunk_windows) -> dict:
    """Every layout of the campaign with cells left (module docstring). An engine that fails to start or to read back
    skips its layout; a failed run restarts the engine for the cells left, up to RUN_ATTEMPTS failed starts.
    node: node.yaml's keys (e2/run.py engine_configs), and optionally admission_gate_dir, the admission gates'
    directory in place of engine.yaml's. Returns {measured, total, left}: cells over the campaign's layouts."""
    config = campaign_config(read_config(config_path), campaign, layouts)
    node = node or yaml.safe_load(e2_run.NODE_CONFIG.read_text())
    campaign_dir = results_dir / campaign
    campaign_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, campaign_dir / "zgrid.yaml")
    shutil.copyfile(e2_run.REPOSITORY / "configs" / "engine.yaml", campaign_dir / "engine.yaml")
    (campaign_dir / "checkout.txt").write_text(e2_run.checkout_commit() + "\n")
    pending = pending_cells(config, campaign_dir)
    (campaign_dir / "plan.json").write_text(json.dumps(
        {"config": config, "engines": [asdict(engine_spec(config, layout)) for layout in config["layouts_run"]]},
        indent=1))
    print(describe(config, pending), flush=True)
    if any(pending.values()):
        launcher.check_model(config["model_path"])
    for layout in config["layouts_run"]:
        spec = engine_spec(config, layout)
        failed_runs, cell_failures = 0, Counter()   # this invocation's, the latter by the cell in progress
        while failed_runs < RUN_ATTEMPTS:
            left = pending_cells(config, campaign_dir)[layout]
            cells = ([cell for cell in left if not cell_failures[cell["name"]]]
                     + [cell for cell in left if 0 < cell_failures[cell["name"]] < CELL_ATTEMPTS])
            if not cells:
                break
            attempt = len(engine_dirs(campaign_dir, layout)) + 1
            run_dir = campaign_dir / f"{layout}-{attempt}"
            (run_dir / engine.PLUGIN_LOGS_SUBDIR).mkdir(parents=True)
            engine_config, platform_config = e2_run.engine_configs(config, spec, node)
            if node.get("admission_gate_dir"):
                engine_config["admission_gate_dir"] = node["admission_gate_dir"]
            e2_run.log(f"engine {layout} (attempt {attempt}): {len(cells)} cells left"
                       + (f", {cells[-1]['name']} last (it failed before)" if cell_failures[cells[-1]["name"]] else ""))
            step = {"layout": layout, "attempt": attempt, "engine_dir": str(run_dir)}
            failure = None   # {status, cell, traceback}
            try:
                handle = launcher.start(engine_config, platform_config, spec.name, run_dir)
            except Exception:   # noqa: BLE001: an engine that does not start skips its layout
                failure = {"status": "start_failed", "cell": None, "traceback": traceback.format_exc()}
            else:
                engine_config["server_url"] = handle.server_url
                try:
                    try:
                        launcher.readback(handle, engine_config, platform_config, config, spec, cells)
                    except Exception:   # noqa: BLE001: a readback failure would recur: the layout is skipped
                        failure = {"status": "readback_failed", "cell": None, "traceback": traceback.format_exc()}
                    else:
                        try:
                            asyncio.run(inject.run_cells(engine_config, config["cells"], cells, run_dir,
                                                         run_dir / CELLS_FILE))
                        except Exception:   # noqa: BLE001: recorded, then the engine is restarted for the cells left
                            done = run_measured(run_dir)
                            in_progress = next((cell["name"] for cell in cells if cell_key(cell) not in done), None)
                            failure = {"status": "failed", "cell": in_progress, "traceback": traceback.format_exc()}
                finally:
                    handle.stop()
            step["status"] = failure["status"] if failure else "finished"
            if failure:   # once the server has stopped, its log complete
                server_log = server_error_lines(run_dir / "server.log")
                e2_run.append_line(campaign_dir / "failures.jsonl", {**step, **failure, "server_log": server_log,
                                                                     "time": time.time()})
                e2_run.log(f"FAILED {layout} ({failure['status']})"
                           + (f" at {failure['cell']}" if failure["cell"] else "")
                           + f": {failure['traceback'].strip().splitlines()[-1]}")
                for line in server_log:
                    e2_run.log(f"  server.log: {line}")
            if step["status"] == "start_failed":
                e2_run.append_line(campaign_dir / "steps.jsonl", {**step, "time": time.time()})
                break
            counts = reduce(run_dir, engine_config["moe_layers"], config["keep_traces"])
            measured = len(run_measured(run_dir))
            e2_run.append_line(campaign_dir / "steps.jsonl", {**step, "cells_measured": measured,
                                                              "windows_reduced": counts["reduced"],
                                                              "windows_failed": counts["failed"], "time": time.time()})
            e2_run.log(f"  {layout}: {measured} cells measured, {counts['reduced']} windows reduced"
                       + (f", {counts['failed']} windows did not split (traces kept: native/trace_census.sh)"
                          if counts["failed"] else ""))
            if step["status"] == "readback_failed":
                break
            if step["status"] == "failed":
                failed_runs += 1
                if failure["cell"]:
                    cell_failures[failure["cell"]] += 1
        given_up = sorted(name for name, n in cell_failures.items() if n >= CELL_ATTEMPTS
                          and name in {cell["name"] for cell in pending_cells(config, campaign_dir)[layout]})
        for name in given_up:
            e2_run.log(f"  {layout}: {name} was in progress in {cell_failures[name]} failed runs: left (a rerun of "
                       f"the campaign tries it again)")
    left = pending_cells(config, campaign_dir)
    total = len(config["layouts_run"]) * len(config["grid"]["context_tokens"]) * len(config["grid"]["chunk_tokens"])
    summary = {"measured": total - sum(map(len, left.values())), "total": total,
               "left": {layout: len(cells) for layout, cells in left.items() if cells}}
    e2_run.log(f"campaign {campaign}: {summary['measured']} of {summary['total']} cells measured"
               + (f"; left: {summary['left']} (rerun the campaign to measure them)" if summary["left"] else ""))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("campaign")
    parser.add_argument("--layouts", nargs="+", help="only these of the campaign's layouts")
    parser.add_argument("--plan", action="store_true", help="print the plan and exit (CPU only)")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--moe-config-dir", help="the tuned fused-MoE configs' directory (SGLANG_MOE_CONFIG_DIR), "
                                                 "in place of node.yaml's container path")
    parser.add_argument("--sglang-version", help="the SGLang version the readback requires, in place of "
                                                 "configs/engine.yaml's (the image's)")
    arguments = parser.parse_args()
    if arguments.plan:
        resolved = campaign_config(read_config(arguments.config), arguments.campaign, arguments.layouts)
        print(describe(resolved, pending_cells(resolved, arguments.results_dir / arguments.campaign)))
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, e2_run.raise_on_sigterm)
    node_config = yaml.safe_load(e2_run.NODE_CONFIG.read_text())
    node_config["moe_config_dir"] = arguments.moe_config_dir or node_config["moe_config_dir"]
    node_config["sglang_version"] = arguments.sglang_version
    outcome = run_campaign(arguments.campaign, arguments.config.resolve(), arguments.results_dir, node=node_config,
                           layouts=arguments.layouts)
    raise SystemExit(0 if not outcome["left"] else 1)
