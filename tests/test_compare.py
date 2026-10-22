"""analysis/compare.py (PLAN §6.3, C3): the simulator's runs on the request list, its ceiling, and the real
metrics, equal to System.metrics on a simulated run converted to client records. CPU only; from the
repository root:
    PYTHONPATH=~/thunderagent-replay python3 -m unittest discover -s tests
"""
import gzip
import itertools
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy
import simulator
import yaml

from analysis import compare
from client import requests

CONFIGS = Path(__file__).resolve().parent.parent / "configs"
ENGINE, PLATFORM, REPLAY = (yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())
                            for name in ("engine", "platform_rtx6000", "replay"))


class SimulateTest(unittest.TestCase):
    def setUp(self):
        n_requests, rate_per_ms, seed = 30, 3e-4, REPLAY["seed"]
        self.request_list = requests.generate_request_list(REPLAY["workload"], n_requests, rate_per_ms, seed)
        # The reference method: sglang_total_tokens is not on thunderagent-replay's main yet.
        self.simulator_args = (REPLAY["policies"]["baseline"]["simulator_args"]
                               + requests.simulator_workload_args(REPLAY["workload"], n_requests, rate_per_ms, seed)
                               + compare.simulator_system_args(ENGINE, PLATFORM, REPLAY,
                                                               REPLAY["simulator_reference_load_balancer"]))
        self.directory = tempfile.TemporaryDirectory()
        self.cost_file = Path(self.directory.name) / "costs.yaml"
        self.cost_file.write_text("{}\n")  # the simulator's built-in costs

    def tearDown(self):
        self.directory.cleanup()

    def test_runs_the_request_list_and_writes_its_trace(self):
        trace_path = Path(self.directory.name) / "sim" / "nominal_baseline.json.gz"
        metrics = compare.simulate(self.simulator_args, self.cost_file, trace_path, self.request_list)
        self.assertEqual((metrics["requests"], metrics["rejected"]), (30, 0))
        trace = json.loads(gzip.decompress(trace_path.read_bytes()))
        self.assertEqual(trace["n_workers"], ENGINE["server_flags"]["attn_dp_size"])
        self.assertEqual(trace["capacity"], PLATFORM["kv_pool_tokens"])
        self.assertEqual(trace["requests"]["arrival"], [round(r["arrival_time"], 3) for r in self.request_list])

    def test_refuses_another_request_list(self):
        other_list = [dict(self.request_list[0], n_decode=self.request_list[0]["n_decode"] + 1),
                      *self.request_list[1:]]
        with self.assertRaises(AssertionError):
            compare.simulate(self.simulator_args, self.cost_file, None, other_list)


    def test_ceiling_of_a_saturated_run(self):
        n_requests, rate_per_ms = 200, REPLAY["simulated_ceiling_rate_per_ms"]
        args = (REPLAY["policies"]["sarathi"]["simulator_args"]
                + requests.simulator_workload_args(REPLAY["workload"], n_requests, rate_per_ms, REPLAY["seed"])
                + compare.simulator_system_args(ENGINE, PLATFORM, REPLAY, REPLAY["simulator_load_balancer"]))
        ceiling_per_ms = compare.simulated_ceiling(args, self.cost_file)
        self.assertGreater(ceiling_per_ms, 0)
        self.assertLess(ceiling_per_ms, rate_per_ms)


def simulated_run_as_real() -> tuple:
    """A simulated run written as the client records it (token arrivals from its TBT gaps) and as its trace,
    every step traced, no host time: (records, trace, system, options)."""
    args = (REPLAY["policies"]["prefill_delayer"]["simulator_args"]
            + requests.simulator_workload_args(REPLAY["workload"], 60, 5e-4, REPLAY["seed"])
            + compare.simulator_system_args(ENGINE, PLATFORM, REPLAY, REPLAY["simulator_load_balancer"]))
    with tempfile.TemporaryDirectory() as directory:
        trace_path = Path(directory) / "run.json"
        system, options, provenance = simulator.setup([*args, "--config", "--shy", "--trace", str(trace_path)])
        system.run()
        system.trace.write(str(trace_path), system, provenance)
        trace = json.loads(trace_path.read_text())
    trace["steps"]["host"] = [0.0] * len(trace["steps"]["start"])
    records = [{"arrival_time": r.arrival_time, "end_ns": None if r.completion_time is None else 0,
                "token_ns": [] if r.first_token_time is None else
                [round(t * 1e6) for t in itertools.accumulate(r.gaps, initial=r.first_token_time)]}
               for r in system.arrivals]
    return records, trace, system, options


class RealMetricsTest(unittest.TestCase):
    def test_equals_system_metrics_on_a_simulated_run(self):
        """real_metrics of a simulated run as the client and the trace record it must give System.metrics, up to
        the trace's rounding."""
        records, trace, system, options = simulated_run_as_real()
        real = compare.real_metrics(records, 0, trace, options.warmup, options.cooldown)
        # The SLO failure counts are None without objectives, which the replay has none of.
        simulated = {metric: value for metric, value in system.metrics(options.warmup, options.cooldown).items()
                     if "_slo_" not in metric}
        self.assertEqual(real.keys(), simulated.keys())
        for metric, value in simulated.items():
            if isinstance(value, float) and not math.isnan(value):
                self.assertAlmostEqual(real[metric], value, delta=1e-3 * abs(value) + 1e-9, msg=metric)
            else:
                self.assertEqual(real[metric], value, msg=metric)
        rows = compare.comparison_table(real, simulated)
        self.assertEqual(len(rows), len(simulated))

    def test_untraced_iterations_of_sampled_windows(self):
        """Every other iteration untraced (D17): null costs, host holding the step past latency. The step metrics
        are unchanged; dp_util and the MoE and transfer shares are those of the traced iterations."""
        records, trace, _, options = simulated_run_as_real()
        whole = compare.real_metrics(records, 0, trace, options.warmup, options.cooldown)
        steps = trace["steps"]
        steps["traced"] = [index % 2 == 0 for index in range(len(steps["start"]))]
        for index, traced in enumerate(steps["traced"]):
            if not traced:
                steps["host"][index] = sum(steps[part][index] for part in ("attn_max", "ep_transfer", "moe"))
                for part in ("attn_max", "attn_mean", "ep_transfer", "moe"):
                    steps[part][index] = None
        sampled = compare.real_metrics(records, 0, trace, options.warmup, options.cooldown)
        for metric in ("iteration_mean", "prefill_tput", "decode_tput", "decode_only_share", "ttft_p99", "tbt_p50"):
            self.assertAlmostEqual(sampled[metric], whole[metric], places=9, msg=metric)
        start = numpy.array(steps["start"])
        costed = (numpy.array(steps["traced"]) & (start >= records[int(options.warmup * len(records))]["arrival_time"])
                  & (start < records[len(records) - int(options.cooldown * len(records)) - 1]["arrival_time"]))
        parts = {part: numpy.array([value or 0.0 for value in steps[part]])[costed]
                 for part in ("attn_max", "attn_mean", "moe", "ep_transfer", "latency")}
        self.assertAlmostEqual(sampled["dp_util"], parts["attn_mean"].sum() / parts["attn_max"].sum(), places=9)
        self.assertAlmostEqual(sampled["moe_share"], parts["moe"].sum() / sum(parts[part].sum() for part in
                                                                            ("attn_max", "moe", "ep_transfer", "latency")),
                               places=9)


if __name__ == "__main__":
    unittest.main()
