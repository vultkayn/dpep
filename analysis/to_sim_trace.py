"""Real replays in the simulator's trace schema (PLAN §7.4), so that thunderagent-replay's visualize.py
draws them with its own code, next to the simulated run of the same request list.

Two fields are modelled with the fitted constants, the rest is measured. steps.latency is the fitted
fixed cost of the iteration, taken out of every rank's worker cost A_w (traces.py), so that attn_max
and workers.cost are the simulator's per-worker cost; a rank below it, an idle one, is charged 0, as
the simulator's empty worker. workers.prefill_share applies the constants to the logged batch: a mixed
batch's attention is one kernel. steps.host is what the step time (join.py) leaves after latency,
attn_max, ep_transfer and moe. Times are in ms from the replay's start, the origin of its arrival times.

Only the iterations of the replay's sampled profile windows have trace costs (D17: SGLang writes a
window's trace synchronously in the scheduler). The others have steps.attn_max, attn_mean, ep_transfer,
moe and workers.cost null, and steps.host the whole step past latency; steps.traced tells them apart.

workers.kv, waiting and usage are those of the simulator's Trace.iteration, after the iteration's
admissions and the previous one's frees: the close of the rank's previous forward's step row. The
overlap loop schedules and launches forward k before it processes k - 1's result (scheduler.py:1992-2034),
so row k - 1 closes after k's admission, and row k's own close describes k + 1's start. After an idle
scheduler (the replay's first forward), row k - 1 closed before k's arrivals: that forward shows the
queue and KV before them.

thunderagent-replay's checkout must be on PYTHONPATH: this module imports its `simulator`.
"""
import copy
import gzip
import json
from pathlib import Path

import simulator

from analysis import fit, join, traces
from client import engine
from client import requests as client_requests

NS_PER_MS = 1_000_000
DISPATCH_LOG = "dispatch.jsonl"   # ivsg.dispatch_log's, in the plugin logs
REQUEST_FIELDS = ("arrival_time", "prefix", "n_prefill", "n_decode")   # client/requests.py's
# SGLang's PrefillDelayer reasons for an allowed pass (prefill_delayer.py:233-350) as the simulator's
# decision codes (thunderagent-replay PREFILL_DELAYER_DECISIONS.md). SGLang names neither the bypass of
# its first trigger (code 4) nor the queue trigger's timeout (3, the trigger being off here): both are
# a wait_success or no_wait, code 1.
DELAYER_REASON_CODES = {"token_watermark": 0, "no_wait": 1, "wait_success": 1, "wait_timeout": 2, "": 7}
PREFILL_IN_PROGRESS_CODE = 6   # a chunk that admits no request runs whatever the decision


def delayer_decision_code(decision: dict | None, admits_request: bool) -> int:
    """The simulator's decision code of a rank's prefill chunk: the pass's (join.py's delayer_decision of
    the rank's step) if the chunk admits a request, else PREFILL_IN_PROGRESS_CODE. Fails if a chunk
    admits a request without an allowing decision."""
    if not admits_request:
        return PREFILL_IN_PROGRESS_CODE
    assert decision is not None and decision["allow"], decision
    return DELAYER_REASON_CODES[decision["reason"]]


def build_trace(run_dir: Path, replay_records_path: Path, profile_windows_path: Path, simulator_args: list[str],
                cost_file: Path) -> dict:
    """The trace of one real replay, as simulator.Trace.write lays it out.

    run_dir: the engine load's run directory, with its step log, its trace costs
        (traces.TRACE_COSTS_FILE) and its dispatch log; the replay's iterations are those that start
        between its start and its last token.
    replay_records_path: the replay's records (client/replay.py).
    profile_windows_path: its sampled windows' profile_window records (client/run_stages.py), which flag
        the traced iterations and those next to a window (join.py).
    simulator_args: the simulated twin's arguments (policy, workload, system; no --config), whose
        options, decision codes and load-balancing method the trace takes.
    cost_file: the fitted constants (fit.py).
    Fails if the twin's request list is not the replay's, or if a rank did not log the forward before an
    iteration (the server's warm-up forward precedes any replay).
    """
    system, _, provenance = simulator.setup([*simulator_args, "--config", str(cost_file), "--shy"])
    costs = system.cost
    header, *records = map(json.loads, replay_records_path.read_text().splitlines())
    assert [{field: record[field] for field in REQUEST_FIELDS} for record in records] == \
        client_requests.draw_request_list(copy.deepcopy(system.source)), "the twin's request list is not the replay's"
    ms = lambda time_ns: round((time_ns - header["start_ns"]) / NS_PER_MS, 3)
    last_token_ns = max(t for record in records for t in record["token_ns"])
    step_log_records = join.read_plugin_log(run_dir, "steplog")
    windows = [(window["first_forward_ct"], window["last_forward_ct"])
               for window in map(json.loads, profile_windows_path.read_text().splitlines())]
    iterations = [iteration for iteration in join.iteration_table(step_log_records, [], windows)
                  if header["start_ns"] <= iteration["start_ns"] <= last_token_ns]
    step_rows = {(record["rank"], record["forward_ct"]): record for record in step_log_records
                 if record["record"] == "step"}
    trace_costs = traces.read_trace_costs(run_dir / traces.TRACE_COSTS_FILE)
    decision_codes = getattr(system.policy, "DECISIONS", {})
    prompt_tokens = {record["rid"]: record["prefix"] + record["n_prefill"] for record in records}

    steps = {name: [] for name in (*simulator.StepLog._fields, "host", "traced")}
    workers = {name: [] for name in simulator.Trace.WORKER}
    first_chunks: dict[str, tuple[int, float]] = {}   # rid → (rank, start) of its first chunk
    for iteration in iterations:
        ranks, measured = iteration["ranks"], trace_costs.get(iteration["forward_ct"])
        latency_ms = fit.iteration_latency_ms(iteration, costs)
        prefill_tokens = [sum(chunk["chunk_tokens"] for chunk in rank["chunks"]) for rank in ranks]
        start = ms(iteration["start_ns"])
        step_parts = {"start": start, "latency": latency_ms, "prefill_tokens": sum(prefill_tokens),
                      "decode_tokens": sum(rank["decodes"] for rank in ranks)}
        if measured is None:
            worker_costs = [None] * len(ranks)
            step_parts.update(attn_max=None, attn_mean=None, moe=None, ep_transfer=None,
                              host=iteration["step_ms"] - latency_ms)
        else:
            worker_costs = [max(0.0, rank["worker_cost_ms"] - latency_ms) for rank in measured["ranks"]]
            step_parts.update(attn_max=max(worker_costs), attn_mean=sum(worker_costs) / len(ranks),
                              moe=measured["moe_ms"], ep_transfer=measured["transfer_ms"])
            step_parts["host"] = iteration["step_ms"] - sum(step_parts[part]
                                                            for part in ("latency", "attn_max", "ep_transfer", "moe"))
        for name, value in step_parts.items():
            steps[name].append(None if value is None else round(value, 3))
        steps["traced"].append(measured is not None)

        admits_request = []
        for rank_index, rank in enumerate(ranks):
            new_rids = [chunk["rid"] for chunk in rank["chunks"] if chunk["rid"] not in first_chunks]
            first_chunks.update((rid, (rank_index, start)) for rid in new_rids)
            admits_request.append(bool(new_rids))
        modelled_ms = [fit.worker_cost_ms(rank, costs) for rank in ranks]
        previous_key = lambda rank: (rank["rank"], iteration["forward_ct"] - 1)
        assert all(previous_key(rank) in step_rows for rank in ranks), \
            f"forward {iteration['forward_ct'] - 1} missing from the step log of a rank"
        at_start = [step_rows[previous_key(rank)] for rank in ranks]   # the queue and KV at the iteration's start
        # The chunks alone as a batch, as simulator.Trace.iteration's prefill_share (the wave model's too).
        prefill_ms = [fit.worker_cost_ms({**rank, "decodes": 0, "decode_kv_tokens": 0}, costs) if rank["chunks"] else 0.0
                      for rank in ranks]
        worker_rows = {
            "cost": [None if cost is None else round(cost, 3) for cost in worker_costs], "prefill_tokens": prefill_tokens,
            "decode_tokens": [rank["decodes"] for rank in ranks],
            "prefill_reqs": [len(rank["chunks"]) for rank in ranks],
            "kv": [row["kv_tokens_in_use"] for row in at_start], "waiting": [row["waiting_requests"] for row in at_start],
            "usage": [row["kv_tokens_in_use"] + row["waiting_tokens"] for row in at_start],
            "prefill_share": [round(prefill / total, 4) if total else 0
                              for prefill, total in zip(prefill_ms, modelled_ms)],
            "decision": [delayer_decision_code(rank["delayer_decision"], admits) if decision_codes and rank["chunks"]
                         else None for rank, admits in zip(ranks, admits_request)],
            # A chunk's history: SGLang's prefix_lens, the request's cached prefix and earlier chunks (steplog.py).
            "chunks": [[[chunk["chunk_tokens"], chunk["prefix_tokens"], prompt_tokens[chunk["rid"]]]
                        for chunk in rank["chunks"]] for rank in ranks]}
        for name, row in worker_rows.items():
            workers[name].append(row)

    dispatch_records = map(json.loads, (run_dir / engine.PLUGIN_LOGS_SUBDIR / DISPATCH_LOG).read_text().splitlines())
    picks = {record["rid"]: record for record in dispatch_records if record["record"] == "pick"}
    # A request the controller never dispatched (cancelled once the measured ones completed) has no pick:
    # None, as Trace.write for a request never assigned.
    record_picks = [picks.get(record["rid"]) for record in records]
    from_pick = lambda read_pick: [None if pick is None else read_pick(pick) for pick in record_picks]
    completed = [record["end_ns"] is not None for record in records]
    first_chunk = [first_chunks.get(record["rid"], (None, None)) for record in records]
    retractions = [0] * len(system.workers)   # SGLang's, per request in its meta_info (tokenizer_manager.py:2505-2511)
    for record, (rank, _) in zip(records, first_chunk):
        if rank is not None and record["meta_info"] is not None:
            retractions[rank] += record["meta_info"]["num_retractions"]
    request_columns = {
        "arrival": [round(record["arrival_time"], 3) for record in records],
        "admit": [start for _, start in first_chunk],
        "first_token": [ms(record["token_ns"][0]) if record["token_ns"] else None for record in records],
        "completion": [ms(record["token_ns"][-1]) if done else None for record, done in zip(records, completed)],
        "prefill": [record["n_prefill"] for record in records], "decode": [record["n_decode"] for record in records],
        "prefix": [record["prefix"] for record in records], "worker": [rank for rank, _ in first_chunk],
        "lb_time": from_pick(lambda pick: ms(pick["time_ns"])),
        "lb_candidates": from_pick(lambda pick: list(range(len(pick["tokens_per_rank"])))),
        "lb_usage": from_pick(lambda pick: pick["tokens_per_rank"]),
        "lb_winner": from_pick(lambda pick: pick["winner"])}
    return {**provenance, "real_run": {"run_dir": str(run_dir), "replay_records": str(replay_records_path),
                                       "profile_windows": str(profile_windows_path)},
            "n_workers": len(system.workers), "capacity": system.capacity, "lb_method": system.lb.method,
            "decisions": decision_codes, "preemptions": retractions,
            "steps": steps, "workers": workers, "requests": request_columns}


def write_trace(trace: dict, path: Path) -> None:
    """Write a trace as simulator.Trace.write does: compact JSON, gzipped if path ends in .gz. Creates the
    parent directory."""
    encoded = json.dumps(trace, separators=(",", ":")).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(encoded, 6) if path.name.endswith(".gz") else encoded)
