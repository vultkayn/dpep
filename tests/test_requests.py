"""client/requests.py (PLAN §6.3, D10). CPU only; from the repository root:
    PYTHONPATH=~/thunderagent-replay python3 -m unittest discover -s tests
"""
import tempfile
import unittest
from pathlib import Path

import numpy
import simulator
import yaml

from client import requests

CONFIGS = Path(__file__).resolve().parent.parent / "configs"
REPLAY = yaml.safe_load((CONFIGS / "replay.yaml").read_text())
TOKEN_ID_RANGE = tuple(yaml.safe_load((CONFIGS / "engine.yaml").read_text())["random_token_id_range"])


class RequestListTest(unittest.TestCase):
    def test_equals_the_simulators_own_draw(self):
        workload, n_requests, rate_per_ms, seed = REPLAY["workload"], 200, 5e-4, REPLAY["seed"]
        request_list = requests.generate_request_list(workload, n_requests, rate_per_ms, seed)
        argv = requests.simulator_workload_args(workload, n_requests, rate_per_ms, seed) + ["--config", "--shy"]
        system, _, _ = simulator.setup(argv)
        self.assertEqual(request_list, requests.draw_request_list(system.source))
        self.assertLessEqual(max(r["prefix"] for r in request_list), 200000)  # the D4 caps reach the simulator
        self.assertLessEqual(max(r["n_decode"] for r in request_list), 8192)

    def test_numpy_rate_reaches_the_simulator(self):
        # analysis/ceiling.py's rates are numpy floats (scipy's t quantile).
        workload, rate_per_ms, seed = REPLAY["workload"], numpy.float64(5e-4) * 3, REPLAY["seed"]
        argv = requests.simulator_workload_args(workload, 20, rate_per_ms, seed) + ["--config", "--shy"]
        system, _, _ = simulator.setup(argv)
        self.assertEqual(requests.generate_request_list(workload, 20, rate_per_ms, seed),
                         requests.draw_request_list(system.source))

    def test_measured_indices_are_the_simulators(self):
        for n_requests in (1, 9, 50):
            argv = requests.simulator_workload_args(REPLAY["workload"], n_requests, 5e-4, 1) + [
                "--warmup", str(REPLAY["warmup_fraction"]), "--cooldown", str(REPLAY["cooldown_fraction"]),
                "--config", "--shy"]
            system, options, _ = simulator.setup(argv)
            system.run()
            measured = requests.measured_request_indices(n_requests, options.warmup, options.cooldown)
            self.assertEqual(len(measured), system.metrics(options.warmup, options.cooldown)["measured"])
            self.assertEqual(measured.start, int(options.warmup * n_requests))

    def test_file_round_trip(self):
        request_list = requests.generate_request_list(REPLAY["workload"], 20, 5e-4, 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run" / "requests.jsonl"
            requests.write_request_list(path, request_list, ["--seed", "1"], "abc-dirty")
            self.assertEqual(requests.read_request_list(path),
                             (request_list, {"simulator_args": ["--seed", "1"], "simulator_commit": "abc-dirty"}))


class TokenIdsTest(unittest.TestCase):
    def test_deterministic_in_range_and_prefix_free(self):
        low, high = TOKEN_ID_RANGE
        ids = requests.random_token_ids(7, 1000, TOKEN_ID_RANGE, seed=42)
        self.assertEqual(ids, requests.random_token_ids(7, 1000, TOKEN_ID_RANGE, seed=42))
        self.assertNotEqual(ids[2:], requests.random_token_ids(7, 1000, TOKEN_ID_RANGE, seed=43)[2:])
        self.assertTrue(all(low <= i < high for i in ids))
        # Distinct first ids: no two requests share even one radix-tree token.
        first_ids = [requests.random_token_ids(i, 2, TOKEN_ID_RANGE, seed=42)[0] for i in range(500)]
        self.assertEqual(len(set(first_ids)), 500)
        # Past the range size, the second id keeps the pair distinct.
        span = high - low
        self.assertNotEqual(requests.random_token_ids(3, 2, TOKEN_ID_RANGE, 42),
                            requests.random_token_ids(span + 3, 2, TOKEN_ID_RANGE, 42))


class RequestIdTest(unittest.TestCase):
    def test_no_id_prefixes_another(self):
        ids = [requests.request_id("cell-I", i) for i in (0, 1, 10, 12, 123456)]
        self.assertFalse(any(a != b and b.startswith(a) for a in ids for b in ids))


if __name__ == "__main__":
    unittest.main()
