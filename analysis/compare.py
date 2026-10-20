"""Simulator runs next to the real runs of the same request list (PLAN §6.3, C3).

B1 skeleton: the simulator command of one platform and its run on a request list. The simulated
ceiling, the real metrics and the comparison table come with the rest of analysis/ (B5).

thunderagent-replay's checkout must be on PYTHONPATH: this module imports its `simulator`.
"""
import copy
import datetime
from pathlib import Path

import simulator

from client import requests as client_requests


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
