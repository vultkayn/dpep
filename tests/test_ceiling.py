"""analysis/ceiling.py (PLAN §6.3, D5) on synthetic completion streams. CPU only; needs scipy (in the SGLang
image), skipped without it; from the repository root:
    PYTHONPATH=~/thunderagent-replay python3 -m unittest discover -s tests
"""
import importlib.util
import json
import random
import tempfile
import unittest
from pathlib import Path

import yaml

CONFIGS = Path(__file__).resolve().parent.parent / "configs"
PROBE = yaml.safe_load((CONFIGS / "replay.yaml").read_text())["ceiling_probe"]


@unittest.skipUnless(importlib.util.find_spec("scipy"), "needs scipy")
class MeasuredCeilingTest(unittest.TestCase):
    def setUp(self):
        from analysis import ceiling
        self.ceiling = ceiling

    def ceiling_of(self, completion_times_s: list[float]) -> tuple[float, float]:
        return self.ceiling.measured_ceiling(completion_times_s, PROBE["warmup_s"], PROBE["window_s"],
                                             PROBE["batch_count"], PROBE["confidence"])

    def test_steady_stream(self):
        # One completion every 2 s, and a burst during the warm-up that must not count.
        times_s = [0.5 * i for i in range(100)] + [2.0 * i + 1 for i in range(400)]
        self.assertEqual(self.ceiling_of(times_s), (0.5, 0.5))

    def test_poisson_stream_interval(self):
        rng, rate_per_s, covered = random.Random(1), 0.5, 0
        for _ in range(200):
            times_s, t = [], 0.0
            while t < PROBE["warmup_s"] + PROBE["window_s"]:
                t += rng.expovariate(rate_per_s)
                times_s.append(t)
            mean_per_s, lower_per_s = self.ceiling_of(times_s)
            self.assertLess(lower_per_s, mean_per_s)
            covered += lower_per_s <= rate_per_s
        # The lower end of a two-sided 90 % interval stays below the true rate ~95 % of the time.
        self.assertGreater(covered / 200, 0.9)

    def test_probe_records_and_rates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "probe.jsonl"
            records = [{"record": "ceiling_probe", "start_ns": 10**9},
                       {"record": "request", "end_ns": 3 * 10**9}, {"record": "request", "end_ns": None}]
            path.write_text("".join(json.dumps(record) + "\n" for record in records))
            self.assertEqual(self.ceiling.probe_completion_times_s(path), [2.0])
        rates = self.ceiling.replay_rates({"baseline": 0.6, "sarathi": 0.5}, {"nominal": 0.6, "high": 0.85})
        self.assertAlmostEqual(rates["nominal"], 3e-4)
        self.assertAlmostEqual(rates["high"], 4.25e-4)


if __name__ == "__main__":
    unittest.main()
