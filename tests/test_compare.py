"""analysis/compare.py, B1 skeleton (PLAN §6.3). CPU only; from the repository root:
    PYTHONPATH=~/thunderagent-replay python3 -m unittest discover -s tests
"""
import gzip
import json
import tempfile
import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
