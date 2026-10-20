"""The step log joined across ranks (PLAN §7.1): one row per forward_ct, the cluster's iteration, with
each rank's step row. Line numbers are SGLang v0.5.22's.

The iteration's time is result to result, not launch to launch. The overlap scheduler launches forward
k, then processes the result of k - 1, which waits for its GPU work (scheduler.py:2021-2034): the
period after launch k is set by forward k - 1. Forward k's GPU work runs from the end of k - 1's, which
its result marks, or from its own launch if the engine was idle; it ends at its result. Each is taken
on the last rank, the ranks' forwards being synchronised by their collectives.
"""
import bisect
import json
from pathlib import Path

from client import engine

NS_PER_MS = 1_000_000


def read_plugin_log(run_dir: Path, log_name: str) -> list[dict]:
    """Every record of one ivsg log of an engine load, <run_dir>/plugin_logs/<log_name>/rank*.jsonl
    (ivsg.rank_log), each with the rank of its file, from the file's first record (hooks), which is
    left out."""
    records = []
    for log_path in sorted((run_dir / engine.PLUGIN_LOGS_SUBDIR / log_name).glob("rank*.jsonl")):
        hooks, *rank_records = map(json.loads, log_path.read_text().splitlines())
        records += [{**record, "rank": hooks["rank"]} for record in rank_records]
    return records


def iteration_table(step_log_records: list[dict], mock_prefix_records: list[dict],
                    profile_windows: list[tuple[int, int]]) -> list[dict]:
    """One row per forward_ct that every rank logged, in order: forward_ct; start_ns and result_ns
    (host monotonic clock), the cluster's forward from max(its launch, the previous forward's result)
    to its result, both the last rank's; step_ms, their difference; profiled, whether a profile window
    traced it; profiler_overhead, whether it is the forward just before or just after a window, whose
    step_ms can hold the profiler's start or its stop, trace export and barrier: SGLang runs them in
    run_batch of the window's first forward and of the one after its last (scheduler.py:4515,
    scheduler_components/profiler_manager.py:448-457), which delays the previous forward's result
    under the overlap loop and the forward's own start without it (scheduler.py:2008-2034); ranks, in
    rank order, each rank's step row (ivsg.steplog) with gpu_ms (its device time, None if not
    logged), mock_prefix_ms (the mock-prefix instantiations it waited for) and delayer_decision (the
    last one before its launch, None if none).

    step_log_records, mock_prefix_records: read_plugin_log's of the steplog and mock_prefix logs.
    profile_windows: the traced forward_cts, (first, last) included, of each window.
    A forward missing on some rank (the log stopped mid-way) is left out, and the next one then starts
    at its own launch.
    """
    steps = [record for record in step_log_records if record["record"] == "step"]
    ranks = sorted({step["rank"] for step in steps})
    gpu_ms = {(record["rank"], record["forward_ct"]): record["gpu_ms"]
              for record in step_log_records if record["record"] == "device_time"}
    steps_by_forward_ct: dict[int, dict[int, dict]] = {}
    for step in steps:
        steps_by_forward_ct.setdefault(step["forward_ct"], {})[step["rank"]] = {
            **step, "gpu_ms": gpu_ms.get((step["rank"], step["forward_ct"])), "mock_prefix_ms": 0.0,
            "delayer_decision": None}

    # Mock-prefix and delayer records go to the rank's next launch, in time order, so that a later
    # decision replaces an earlier one.
    rank_steps = {rank: sorted((rows[rank] for rows in steps_by_forward_ct.values() if rank in rows),
                               key=lambda step: step["launch_ns"]) for rank in ranks}
    rank_launches_ns = {rank: [step["launch_ns"] for step in rank_steps[rank]] for rank in ranks}
    host_records = [record for record in mock_prefix_records + step_log_records
                    if record["record"] in ("mock_prefix", "delayer_decision")]
    host_time_ns = lambda record: record["end_ns"] if record["record"] == "mock_prefix" else record["time_ns"]
    for record in sorted(host_records, key=host_time_ns):
        next_index = bisect.bisect_left(rank_launches_ns[record["rank"]], host_time_ns(record))
        if next_index == len(rank_steps[record["rank"]]):
            continue  # after the rank's last logged launch
        next_step = rank_steps[record["rank"]][next_index]
        if record["record"] == "mock_prefix":
            next_step["mock_prefix_ms"] += (record["end_ns"] - record["start_ns"]) / NS_PER_MS
        else:
            next_step["delayer_decision"] = {key: record[key] for key in ("allow", "reason", "prefillable")}

    iterations, previous = [], None
    for forward_ct in sorted(steps_by_forward_ct):
        rows = steps_by_forward_ct[forward_ct]
        if set(rows) != set(ranks):
            continue
        launch_ns = max(row["launch_ns"] for row in rows.values())
        result_ns = max(row["result_ns"] for row in rows.values())
        follows_previous = previous is not None and previous["forward_ct"] == forward_ct - 1
        start_ns = max(launch_ns, previous["result_ns"]) if follows_previous else launch_ns
        previous = {"forward_ct": forward_ct, "start_ns": start_ns, "result_ns": result_ns,
                    "step_ms": (result_ns - start_ns) / NS_PER_MS,
                    "profiled": any(first <= forward_ct <= last for first, last in profile_windows),
                    "profiler_overhead": any(forward_ct in (first - 1, last + 1) for first, last in profile_windows),
                    "ranks": [rows[rank] for rank in ranks]}
        iterations.append(previous)
    return iterations
