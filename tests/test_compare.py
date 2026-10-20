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


class RealMetricsTest(unittest.TestCase):
    def test_equals_system_metrics_on_a_simulated_run(self):
        """A simulated run written as the client records it (token arrivals from its TBT gaps) and as its
        trace: real_metrics must give System.metrics, up to the trace's rounding."""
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


if __name__ == "__main__":
    unittest.main()
