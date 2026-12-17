"""E1b's trace windows (run.py's profile_window records) reduced to per-forward costs: run.py calls reduce_windows
once an engine has stopped, summarize.py for a window left (a stopped driver). Standard library, yaml and
analysis/traces.py only.

trace_costs.jsonl, beside records.jsonl in an engine start's directory: one row per traced forward, profile_id,
forward_ct and analysis/traces.py iteration_costs' (per rank, in rank order: worker_cost_ms, moe_ms, router_ms,
experts_ms, simulated_routing_ms, pre_barrier_router_ms, transfer_ms, gather_wait_ms, combine_wait_ms,
kernel_group_ms, prefill_attention; transfer_ms, moe_ms, layer_barrier_ms); or one row per window that did not reduce: profile_id, error, its traces then
kept (python -m analysis.kernel_census <the window's trace directory> lists their kernels).
"""
import json
import shutil
from pathlib import Path

from analysis import traces
from client import engine

RECORDS_FILE = "records.jsonl"        # run.py's
TRACE_COSTS_FILE = "trace_costs.jsonl"
KERNEL_CLASSES_PATH = Path(__file__).resolve().parents[2] / "configs" / "kernel_classes.yaml"


def read_jsonl(path: Path) -> list[dict]:
    """The records of a JSONL file; none if it does not exist."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def append_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as output:
        output.write("".join(json.dumps(record) + "\n" for record in records))


def reduce_window(run_dir: Path, window: dict, kernel_classes: list, moe_layers: int) -> list[dict]:
    """trace_costs.jsonl's rows of one window: per forward, analysis/traces.py iteration_costs over every replica's
    trace (its first GPU's). Fails if a replica's trace is missing or a trace does not split."""
    trace_dir = run_dir / engine.TRACES_SUBDIR / window["profile_id"]
    paths = traces.window_trace_paths(trace_dir)
    assert sorted(paths) == list(range(window["ranks"])), (f"traces of replicas {sorted(paths)} in {trace_dir}, "
                                                           f"{window['ranks']} expected")
    forward_cts = list(range(window["first_forward_ct"], window["last_forward_ct"] + 1))
    split = {rank: traces.split_iterations(traces.read_gpu_kernels(path), forward_cts, kernel_classes, moe_layers)
             for rank, path in paths.items()}
    return [{"profile_id": window["profile_id"], "forward_ct": forward_ct,
             **traces.iteration_costs({rank: split[rank][forward_ct] for rank in split})} for forward_ct in forward_cts]


def has_traces(run_dir: Path, window: dict) -> bool:
    return any((run_dir / engine.TRACES_SUBDIR / window["profile_id"]).glob("*.trace.json.gz"))


def reduce_windows(run_dir: Path, moe_layers: int, keep_traces: bool, only_with_traces: bool = False) -> dict:
    """Append to run_dir/trace_costs.jsonl the rows of every window of run_dir/records.jsonl not reduced yet
    (reduce_window), or one error row for a window that does not reduce, whose traces are then kept; the others'
    traces are deleted unless keep_traces. only_with_traces: leave a window without trace files as it is (a running
    driver's, or a copy of the results without traces). Returns {reduced, failed}: this call's windows."""
    windows = [record for record in read_jsonl(run_dir / RECORDS_FILE) if record["record"] == "profile_window"]
    done = {row["profile_id"] for row in read_jsonl(run_dir / TRACE_COSTS_FILE)}
    kernel_classes = traces.load_kernel_classes(KERNEL_CLASSES_PATH)
    counts = {"reduced": 0, "failed": 0}
    for window in windows:
        if window["profile_id"] in done or (only_with_traces and not has_traces(run_dir, window)):
            continue
        try:
            rows = reduce_window(run_dir, window, kernel_classes, moe_layers)
        except Exception as error:   # noqa: BLE001: recorded, the traces kept for analysis/kernel_census.py
            rows = [{"profile_id": window["profile_id"], "error": f"{type(error).__name__}: {error}"}]
        append_jsonl(run_dir / TRACE_COSTS_FILE, rows)
        failed = "error" in rows[0]
        counts["failed" if failed else "reduced"] += 1
        if not failed and not keep_traces:
            shutil.rmtree(run_dir / engine.TRACES_SUBDIR / window["profile_id"], ignore_errors=True)
    return counts
