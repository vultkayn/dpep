"""P2's replays next to their simulated twins (PLAN §6.3, C3): each policy's real replay in the simulator's trace
schema (each sampled window's last forward untraced: its step holds the window's trace export), and the simulator
on the same request list with P2's wave-law costs, the pod's pairs-law costs, and the wave-law costs under the
simulator's own total_tokens load balancing (the reference of PLAN §6.3); each policy's ceiling, measured and
simulated; the laws against the replay's traced forwards; the sampled windows' trace exports, which stall the real
replays.

Run after reduce_windows.py (the replays' reduced copies) and ../p2_calibration/refit.py (the wave-law cost file),
from the repository root, with numpy and scipy, thunderagent-replay's checkout (p2-analysis: the logt family and
the wave model) on PYTHONPATH:
  PYTHONPATH=<thunderagent-replay>:. python analysis/p2_replay/twins.py <results>/a100 <work dir>
Writes twins.json next to this file (metrics, ceilings, the laws on the traced forwards); the traces
(<work dir>/traces/<policy>_<label>.json.gz, visualize.py's naming) and the latency and step-time
distributions (<work dir>/distributions/<policy>.npz) to the work dir. The configs are those the pod ran
(each run directory's configs/).
"""
import argparse
import copy
import datetime
import json
from pathlib import Path

import numpy
import simulator
import yaml

from analysis import ceiling, compare, fit, join, to_sim_trace, traces
from client import requests as client_requests

OUT = Path(__file__).resolve().parent
COST_FILES = {"wave": OUT.parent / "p2_calibration" / "qwen3_30b_a100_4w.yaml", "pairs": Path("fit/costs.yaml")}
POLICIES = {"baseline": ("7-baseline-1", "baseline-high"), "prefill_delayer": ("6-prefill_delayer-1", "prefill_delayer-high"),
            "sarathi": ("8-sarathi-2", "sarathi-high")}
PROBES = {"baseline": "5-baseline-1", "prefill_delayer": "6-prefill_delayer-1", "sarathi": "4-sarathi-5"}
GROUPS = {"baseline": "baseline", "prefill_delayer": "prefilldelayer", "sarathi": "sarathi"}   # visualize.py: no "_"
# The simulated twins: label → (cost file, load-balancing method key in replay.yaml).
TWINS = {"wave": ("wave", "simulator_load_balancer"), "pairs": ("pairs", "simulator_load_balancer"),
         "wave-total-tokens": ("wave", "simulator_reference_load_balancer")}
NS_PER_MS = 1_000_000


def measured_slice(items: list, warmup: float, cooldown: float) -> list:
    """The measured requests, System.metrics' rule: between the first warmup and the last cooldown fractions."""
    first = int(warmup * len(items))
    return items[first:max(first + 1, len(items) - int(cooldown * len(items)))]


def real_distributions(records: list[dict], start_ns: int, trace: dict, warmup: float, cooldown: float) -> dict:
    """TTFT, TBT gaps and TPOT of the measured requests (compare.real_metrics' rules) and the step times of the
    iterations between their first and last arrival, in ms."""
    measured = measured_slice(records, warmup, cooldown)
    tokens = [(record["arrival_time"], numpy.array([(t - start_ns) / NS_PER_MS for t in record["token_ns"]]))
              for record in measured if record["end_ns"] is not None]
    steps = trace["steps"]
    step_ms = [sum(steps[part][i] or 0.0 for part in ("latency", "attn_max", "ep_transfer", "moe", "host"))
               for i in range(len(steps["start"])) if measured[0]["arrival_time"] <= steps["start"][i] < measured[-1]["arrival_time"]]
    return {"ttft": [t[0] - arrival for arrival, t in tokens], "tbt": numpy.concatenate([numpy.diff(t) for _, t in tokens]),
            "tpot": [(t[-1] - t[0]) / (len(t) - 1) for _, t in tokens if len(t) > 1], "step": step_ms}


def run_twin(simulator_args: list[str], cost_file: Path, trace_path: Path, requests: list[dict]) -> tuple[dict, dict]:
    """compare.simulate's run, its trace written, keeping its distributions: (System.metrics, TTFT, TBT gaps, TPOT and
    step times as real_distributions')."""
    argv = [*simulator_args, "--config", str(cost_file), "--shy", "--trace", str(trace_path)]
    system, options, provenance = simulator.setup(argv)
    assert client_requests.draw_request_list(copy.deepcopy(system.source)) == requests, "not the replay's request list"
    system.run()
    created = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    system.trace.write(str(trace_path), system, {"command": argv, "created": created, **provenance})
    measured = measured_slice(system.arrivals, options.warmup, options.cooldown)
    done = [r for r in measured if r.completion_time is not None]
    window = (measured[0].arrival_time, measured[-1].arrival_time)
    return system.metrics(options.warmup, options.cooldown), {
        "ttft": [r.first_token_time - r.arrival_time for r in done], "tbt": [gap for r in done for gap in r.gaps],
        "tpot": [(r.completion_time - r.first_token_time) / (r.out_len - 1) for r in done if r.out_len > 1],
        "step": [s.dt for s in system.log if window[0] <= s.start < window[1]]}


def replay_iterations(copy_dir: Path, windows_path: Path) -> tuple[list[dict], list[tuple[int, int]]]:
    """The engine load's iteration table (join.py), its profile windows flagged, and the windows."""
    windows = [(w["first_forward_ct"], w["last_forward_ct"]) for w in map(json.loads, windows_path.read_text().splitlines())]
    return join.iteration_table(join.read_plugin_log(copy_dir, "steplog"), [], windows), windows


def export_stalls_ms(iterations: list[dict], windows: list[tuple[int, int]]) -> list[float]:
    """Per sampled window, its last forward's step time beyond its GPU time: SGLang stops the profiler and writes the
    window's trace in run_batch of the next forward, which under the overlap loop delays the last one's result
    (join.py). Every request in flight then waits; the simulated twins have no such stall."""
    by_forward = {iteration["forward_ct"]: iteration for iteration in iterations}
    return [by_forward[last]["step_ms"] - fit.iteration_gpu_ms(by_forward[last]) for _, last in windows]


def without_export_costs(trace: dict, iterations: list[dict], windows: list[tuple[int, int]], start_ns: int) -> int:
    """Each sampled window's last forward made untraced in the real trace, in place: its step holds the window's
    trace export (export_stalls_ms), which its host would otherwise carry into the views of worker cost and
    real_metrics' cost shares. Its time stays, as latency and host, as an untraced step's (to_sim_trace). Returns the
    steps changed. Steps are matched by their start, to_sim_trace's rounding."""
    last_forwards = {last for _, last in windows}
    export_starts = {round((iteration["start_ns"] - start_ns) / NS_PER_MS, 3) for iteration in iterations
                     if iteration["forward_ct"] in last_forwards}
    steps, changed = trace["steps"], 0
    for index, start in enumerate(steps["start"]):
        if start in export_starts and steps["traced"][index]:
            steps["host"][index] = round(steps["host"][index] + sum(steps[part][index] for part in
                                                                    ("attn_max", "ep_transfer", "moe")), 3)
            for part in ("attn_max", "attn_mean", "ep_transfer", "moe"):
                steps[part][index] = None
            steps["traced"][index] = False
            trace["workers"]["cost"][index] = [None] * len(trace["workers"]["cost"][index])
            changed += 1
    return changed


def traced_forwards(iterations: list[dict], copy_dir: Path, cost_models: dict) -> list[dict]:
    """The replay's traced forwards: measured GPU time (fit.iteration_gpu_ms), step time, and each law's predicted
    step (fit.predicted_step_ms), with whether a rank ran a chunk and the tokens Σ and gathered rows G."""
    costs = traces.read_trace_costs(copy_dir / traces.TRACE_COSTS_FILE)
    return [{"forward_ct": it["forward_ct"], "gpu_ms": fit.iteration_gpu_ms(it), "step_ms": it["step_ms"],
             "chunk": any(rank["chunks"] for rank in it["ranks"]), "tokens": fit.iteration_tokens(it),
             "gathered": fit.gathered_tokens(it), "measured_moe_ms": costs[it["forward_ct"]]["moe_ms"],
             "measured_transfer_ms": costs[it["forward_ct"]]["transfer_ms"],
             "measured_max_worker_ms": max(rank["worker_cost_ms"] for rank in costs[it["forward_ct"]]["ranks"]),
             **{f"predicted_{name}_ms": fit.predicted_step_ms(it, model) for name, model in cost_models.items()}}
            for it in iterations if it["forward_ct"] in costs]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", type=Path, help="P2's results, e.g. results/a100")
    parser.add_argument("work_dir", type=Path, help="reduce_windows.py's copies; the traces and distributions go here")
    arguments = parser.parse_args()
    results_dir, work_dir = arguments.results_dir.resolve(), arguments.work_dir.resolve()
    cost_files = {name: path if path.is_absolute() else results_dir / path for name, path in COST_FILES.items()}
    cost_models = {name: simulator.setup(["--config", str(path), "--shy", "--requests", "1"])[0].cost
                   for name, path in cost_files.items()}
    rates = json.loads((results_dir / "fit" / "rates.json").read_text())
    pod_ceilings = json.loads((results_dir / "fit" / "simulated_ceilings.json").read_text())
    summary = {"cost_files": {name: str(path) for name, path in cost_files.items()},
               "simulator_commit": client_requests.simulator_checkout_commit(), "rates_per_ms": rates["rates_per_ms"],
               "policies": {}}
    for policy, (run_name, replay_name) in POLICIES.items():
        run_dir, copy_dir = results_dir / run_name, work_dir / run_name
        configs = {name: yaml.safe_load((run_dir / "configs" / f"{name}.yaml").read_text())
                   for name in ("engine", "replay", "platform_a100")}
        replay_config = configs["replay"]
        requests, request_header = client_requests.read_request_list(run_dir / "replays" / f"{replay_name}.requests.jsonl")
        policy_args = replay_config["policies"][policy]["simulator_args"]
        twin_args = lambda balancer_key: [*policy_args, *request_header["simulator_args"],
                                          *compare.simulator_system_args(configs["engine"], configs["platform_a100"],
                                                                         replay_config, replay_config[balancer_key])]
        records_path = run_dir / "replays" / f"{replay_name}.jsonl"
        windows_path = run_dir / "replays" / f"{replay_name}.windows.jsonl"
        trace = to_sim_trace.build_trace(copy_dir, records_path, windows_path, twin_args("simulator_load_balancer"),
                                         cost_files["wave"])
        replay_header, *records = map(json.loads, records_path.read_text().splitlines())
        iterations, windows = replay_iterations(copy_dir, windows_path)
        export_forwards = without_export_costs(trace, iterations, windows, replay_header["start_ns"])
        to_sim_trace.write_trace(trace, work_dir / "traces" / f"{GROUPS[policy]}_real.json.gz")
        warmup, cooldown = replay_config["warmup_fraction"], replay_config["cooldown_fraction"]
        metrics = {"real": compare.real_metrics(records, replay_header["start_ns"], trace, warmup, cooldown)}
        distributions = {"real": real_distributions(records, replay_header["start_ns"], trace, warmup, cooldown)}
        for label, (cost_name, balancer_key) in TWINS.items():
            metrics[label], distributions[label] = run_twin(
                twin_args(balancer_key), cost_files[cost_name], work_dir / "traces" / f"{GROUPS[policy]}_{label}.json.gz",
                requests)
        (work_dir / "distributions").mkdir(exist_ok=True)
        numpy.savez_compressed(work_dir / "distributions" / f"{policy}.npz",
                               **{f"{label}.{name}": numpy.asarray(values, float)
                                  for label, by_name in distributions.items() for name, values in by_name.items()})
        probe = replay_config["ceiling_probe"]
        mean_per_s, lower_per_s = ceiling.measured_ceiling(
            ceiling.probe_completion_times_s(results_dir / PROBES[policy] / "replays" / f"probe-{policy}.jsonl"),
            probe["warmup_s"], probe["window_s"], probe["batch_count"], probe["confidence"])
        ceiling_args = [*policy_args, *client_requests.simulator_workload_args(
            replay_config["workload"], replay_config["simulated_ceiling_requests"],
            replay_config["simulated_ceiling_rate_per_ms"], replay_config["seed"]),
            *compare.simulator_system_args(configs["engine"], configs["platform_a100"], replay_config,
                                           replay_config["simulator_load_balancer"])]
        summary["policies"][policy] = {
            "replay": replay_name, "metrics": metrics,
            "ceiling_per_ms": {"measured": mean_per_s / 1000, "lower": lower_per_s / 1000,
                               "upper": (2 * mean_per_s - lower_per_s) / 1000,
                               "simulated_pairs_pod": pod_ceilings[policy],
                               "simulated_wave": compare.simulated_ceiling(ceiling_args, cost_files["wave"])},
            "export_stalls_ms": export_stalls_ms(iterations, windows), "export_forwards_untraced": export_forwards,
            "traced_forwards": traced_forwards(iterations, copy_dir, cost_models)}
        print(policy, {label: {key: round(m[key], 1) for key in ("ttft_p50", "ttft_p99", "tbt_p50", "tbt_p99", "tpot_p50")}
                       for label, m in metrics.items()})
    (OUT / "twins.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
