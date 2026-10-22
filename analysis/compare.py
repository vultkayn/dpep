"""Simulator runs next to the real runs of the same request list (PLAN §6.3, C3): the simulator's
command per platform and policy, its runs, its ceiling, the real run's metrics by the simulator's
rules, and the two side by side.

thunderagent-replay's checkout must be on PYTHONPATH: this module imports its `simulator`.
"""
import copy
import datetime
from pathlib import Path

import numpy
import simulator

from client import requests as client_requests

NS_PER_MS = 1_000_000
PERCENTILES = (50, 90, 99)  # System.metrics'


def simulator_system_args(engine_config: dict, platform_config: dict, replay_config: dict,
                          load_balancer: str) -> list[str]:
    """The simulator arguments that describe the deployment, common to every policy on a platform.

    engine_config, platform_config, replay_config: engine.yaml, platform_<name>.yaml, replay.yaml.
    load_balancer: a simulator --lb method (replay.yaml's simulator_load_balancer or
        simulator_reference_load_balancer).
    Returns --workers (the DP attention ranks), --memory-capacity (the platform's KV pool per rank, in
    tokens), --warmup and --cooldown (the unmeasured fractions of arrivals) and --lb.
    """
    return ["--workers", str(engine_config["server_flags"]["attn_dp_size"]),
            "--memory-capacity", str(platform_config["kv_pool_tokens"]),
            "--warmup", str(replay_config["warmup_fraction"]),
            "--cooldown", str(replay_config["cooldown_fraction"]),
            "--lb", load_balancer]


def simulate(simulator_args: list[str], cost_file: Path, trace_path: Path | None,
             requests: list[dict] | None) -> dict:
    """Run thunderagent-replay through simulator.setup and System.run.

    simulator_args: the policy, workload and system arguments (no --config, no --trace).
    cost_file: the cost constants, a YAML file of CostModel keys (fit.py's output).
    trace_path: where to write the run's trace for visualize.py (Trace.write; .gz compresses), or
        None for no trace.
    requests: the request list these arguments must regenerate, as client/requests.py wrote it for
        the real run; None for a run with no real counterpart (a simulated ceiling). A mismatch
        raises AssertionError: the comparison would not be of the same requests.
    Returns System.metrics with the run's warmup and cooldown (times in ms, throughputs per ms).
    """
    argv = [*simulator_args, "--config", str(cost_file), "--shy"]
    if trace_path is not None:
        argv += ["--trace", str(trace_path)]
    system, options, provenance = simulator.setup(argv)
    if requests is not None:
        # A copy of the source draws the run's arrivals without consuming them; the run then
        # advances its Request objects in place.
        regenerated = client_requests.draw_request_list(copy.deepcopy(system.source))
        assert regenerated == requests, "the simulator arguments do not regenerate the request list"
    system.run()
    if trace_path is not None:
        created = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
        system.trace.write(str(trace_path), system, {"command": argv, "created": created, **provenance})
    return system.metrics(options.warmup, options.cooldown)


def simulated_ceiling(simulator_args: list[str], cost_file: Path) -> float:
    """A policy's simulated ceiling, in completions per ms: the requests an over-saturated run
    completes between its first and last measured arrival, over that time.

    simulator_args: the policy's, the workload's at replay.yaml's simulated_ceiling_rate_per_ms and
        simulated_ceiling_requests, and the system's (no --config).
    cost_file: as simulate's.
    Fails if no request was waiting at the last arrival: the rate did not saturate the system.
    """
    system, options, _ = simulator.setup([*simulator_args, "--config", str(cost_file), "--shy"])
    system.run()
    assert system.backlog, "not saturated: raise replay.yaml's simulated_ceiling_rate_per_ms"
    n_requests = len(system.arrivals)
    first = int(options.warmup * n_requests)
    measured = system.arrivals[first:max(first + 1, n_requests - int(options.cooldown * n_requests))]
    window_start, window_end = measured[0].arrival_time, measured[-1].arrival_time
    completions = sum(request.completion_time is not None and window_start <= request.completion_time < window_end
                      for request in system.arrivals)
    return completions / (window_end - window_start)


def percentiles(name: str, values: list[float]) -> dict:
    """{name_p50, name_p90, name_p99} by System.metrics' rule: the value at index int(q / 100 * n) of
    the sorted values; NaN without values."""
    values = sorted(values)
    return {f"{name}_p{q}": values[min(len(values) - 1, int(q / 100 * len(values)))] if values else float("nan")
            for q in PERCENTILES}


def real_metrics(client_records: list[dict], start_ns: int, trace: dict, warmup: float, cooldown: float) -> dict:
    """The keys of System.metrics for a real replay, by its rules: the requests between the first
    warmup and the last cooldown fractions of arrivals, the iterations between their first and last
    arrival.

    client_records: the replay's request records (client/replay.py), in list order; start_ns, its
        header's. Latencies run from the planned arrival (arrival_time after start_ns, as the
        simulator's); a request's TBT are the gaps between its tokens' arrivals at the client.
    trace: the run in the simulator's trace schema (to_sim_trace.build_trace): the iterations, the
        retractions as preemptions, and the backlog (the requests waiting in the first iteration
        that starts after the last arrival). Under sampled windows (steps.traced, D17) an untraced
        iteration's time is its latency and host, as visualize.py reads it; dp_util and the MoE and
        transfer totals and shares cover the window's traced iterations only, which the windows place
        around requests' first chunks.
    Returns the metrics in ms and tokens per ms.
    """
    n_requests = len(client_records)
    first = int(warmup * n_requests)
    measured = client_records[first:max(first + 1, n_requests - int(cooldown * n_requests))]
    completed = [(record["arrival_time"], [(t - start_ns) / NS_PER_MS for t in record["token_ns"]])
                 for record in measured if record["end_ns"] is not None]
    steps = {name: numpy.array(values, float) for name, values in trace["steps"].items()}   # None: NaN
    traced = steps.get("traced", numpy.ones_like(steps["start"])).astype(bool)
    cost = {part: numpy.nan_to_num(steps[part]) for part in ("attn_max", "attn_mean", "ep_transfer", "moe")}
    step_ms = steps["latency"] + cost["attn_max"] + cost["ep_transfer"] + cost["moe"] + steps["host"]
    window_start, window_end = measured[0]["arrival_time"], measured[-1]["arrival_time"]
    in_window = (steps["start"] >= window_start) & (steps["start"] < window_end)
    if not in_window.any():
        in_window[:] = True
    span_ms = step_ms[in_window].sum()
    costed = in_window & traced
    costed_ms = step_ms[costed].sum()
    last_arrival = client_records[-1]["arrival_time"]
    after_last_arrival = numpy.flatnonzero(steps["start"] >= last_arrival)
    backlog = sum(trace["workers"]["waiting"][after_last_arrival[0]]) if len(after_last_arrival) else 0
    return {"requests": n_requests, "measured": len(measured), "rejected": len(measured) - len(completed),
            "preemptions": sum(trace["preemptions"]), "backlog": backlog, "last_arrival": last_arrival,
            "prefill_tput": steps["prefill_tokens"][in_window].sum() / span_ms,
            "decode_tput": steps["decode_tokens"][in_window].sum() / span_ms,
            **percentiles("ttft", [tokens[0] - arrival for arrival, tokens in completed]),
            **percentiles("tbt", [gap for _, tokens in completed for gap in numpy.diff(tokens)]),
            **percentiles("tpot", [(tokens[-1] - tokens[0]) / (len(tokens) - 1) for _, tokens in completed
                                   if len(tokens) > 1]),
            **percentiles("e2e", [tokens[-1] - arrival for arrival, tokens in completed]),
            "iteration_mean": span_ms / in_window.sum(),
            "prefill_only_share": step_ms[in_window & (steps["decode_tokens"] == 0)].sum() / span_ms,
            "decode_only_share": step_ms[in_window & (steps["prefill_tokens"] == 0)].sum() / span_ms,
            "dp_util": cost["attn_mean"][costed].sum() / cost["attn_max"][costed].sum(),
            "moe_total": cost["moe"][costed].sum(), "moe_share": cost["moe"][costed].sum() / costed_ms,
            "ep_transfer_total": cost["ep_transfer"][costed].sum(),
            "ep_transfer_share": cost["ep_transfer"][costed].sum() / costed_ms}


def comparison_table(real: dict, simulated: dict) -> list[dict]:
    """One row per metric both have: metric, real, simulated, and relative_difference (real / simulated
    - 1; None unless both are numbers and simulated is not 0)."""
    return [{"metric": metric, "real": real[metric], "simulated": simulated[metric],
             "relative_difference": real[metric] / simulated[metric] - 1
             if isinstance(real[metric], (int, float)) and isinstance(simulated[metric], (int, float))
             and simulated[metric] else None}
            for metric in real if metric in simulated]
