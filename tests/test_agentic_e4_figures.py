"""agentic_prefill/e4/figures.py: every figure of a fake campaign of the three replay modes written, or skipped with its
reason (a pilot's, a campaign without its control, a figure that fails); a part_of campaign read from its whole's
directory; and the quantities the module computes itself, on requests worked by hand. CPU only; needs matplotlib, aiohttp,
numpy and yaml; from the repository root:
    python3 -m unittest tests.test_agentic_e4_figures
"""
import contextlib
import io
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_agentic_e4 import NS, CONFIG, FakeLauncher, prefill_request  # noqa: E402

import yaml  # noqa: E402

from agentic_prefill.e4 import figures, metrics  # noqa: E402
from agentic_prefill.e4 import run as e4_run  # noqa: E402

NAMES = ["queue_over_time", "cv_vs_load", "steady_state", "queue_autocorrelation", "arrival_dispersion", "split_misfit",
         "round_trip", "first_token"]


def run_fake(root: Path, campaign: str) -> Path:
    """The fake cluster's campaign (test_agentic_e4's), its results directory."""
    config_path = root / "e4.yaml"
    config_path.write_text(yaml.safe_dump(CONFIG))
    (root / "gates").mkdir(exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        outcome = e4_run.run_campaign(campaign, config_path, root / "results", FakeLauncher(root / "gates").launcher(),
                                      {"name": "test-node", "moe_config_dir": "/nonexistent/moe_configs"})
    assert outcome["not_finished"] == [], outcome
    return root / "results" / campaign


def draw(*campaign_dirs: Path, out: Path) -> tuple[set[str], str, str]:
    """figures.main: the PNGs written, figures.md and what it printed."""
    with contextlib.redirect_stdout(io.StringIO()) as printed, contextlib.redirect_stderr(io.StringIO()):
        figures.main([*map(str, campaign_dirs), "--out", str(out)])
    return {path.stem for path in out.glob("*.png")}, (out / "figures.md").read_text(), printed.getvalue()


def not_drawn(index: str) -> dict[str, str]:
    lines = index.split("## Not drawn", 1)[1].strip().splitlines() if "## Not drawn" in index else []
    return dict(line[2:].split(": ", 1) for line in lines)


class FiguresOfACampaignTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.directory.name)
        cls.campaign = run_fake(cls.root, "test")

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_every_figure_is_drawn(self):
        drawn, index, printed = draw(self.campaign, out=self.root / "all")
        self.assertEqual(drawn, set(NAMES), printed)
        self.assertNotIn("## Not drawn", index)
        for name in NAMES:
            self.assertIn(f"## {name}.png", index)
        self.assertIn("# E4 test: 3 runs", index)
        for field in ("- Answers:", "- x:", "- y:", "- Reading:", "- Sample:"):
            self.assertEqual(index.count(field), len(NAMES), field)

    def test_a_ratio_past_capacity_is_crossed_out(self):
        for load, crossed in ((1.2, True), (0.7, False)):
            with mock.patch.object(metrics, "offered_load", return_value=load), \
                    mock.patch.object(figures.Figures, "save", autospec=True) as save:
                draw(self.campaign, out=self.root / f"load{load}")
            handles = next(call.kwargs["handles"] for call in save.call_args_list if call.args[2] == "cv_vs_load")
            self.assertEqual(any("past capacity" in handle.get_label() for handle in handles), crossed, load)

    def test_without_the_control_its_test_is_skipped(self):
        copy = self.root / "copy" / "test"
        shutil.copytree(self.campaign, copy)
        steps = (copy / "steps.jsonl").read_text().splitlines()
        (copy / "steps.jsonl").write_text("\n".join(line for line in steps if "poisson" not in line) + "\n")
        drawn, index, _ = draw(copy, out=self.root / "partial")
        self.assertEqual(drawn, set(NAMES) - {"cv_vs_load"})
        self.assertIn("closed loop and the Poisson control", not_drawn(index)["cv_vs_load"])

    def test_a_figure_that_fails_is_skipped_with_its_error(self):
        broken = figures.Figures.round_trip
        figures.Figures.round_trip = lambda self: 1 / 0
        self.addCleanup(setattr, figures.Figures, "round_trip", broken)
        drawn, index, _ = draw(self.campaign, out=self.root / "broken")
        self.assertEqual(drawn, set(NAMES) - {"round_trip"})
        self.assertEqual(not_drawn(index)["round_trip"], "failed: ZeroDivisionError: division by zero")

    def test_campaigns_read_as_one(self):
        _, index, _ = draw(self.campaign, self.campaign, out=self.root / "twice")
        self.assertIn("# E4 test + test: 6 runs", index)


class FiguresOfAPilotTest(unittest.TestCase):
    def test_a_pilot_gets_three(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            drawn, index, printed = draw(run_fake(root, "pilot"), out=root / "figures")
        self.assertEqual(drawn, {"queue_over_time", "steady_state", "first_token"}, printed)
        skipped = not_drawn(index)
        self.assertEqual(set(skipped), set(NAMES) - drawn)
        self.assertTrue(all(why.startswith("a pilot") for why in skipped.values()))


class QuantitiesTest(unittest.TestCase):
    def run_of(self, requests: list, window_s: tuple[float, float], sample_s: float = 0.5) -> figures.Run:
        window = round(window_s[0] * NS), round(window_s[1] * NS)
        queue, _ = metrics.queue_series(requests, *window, sample_s)
        return figures.Run(0, "c", "closed", 1.0, None, 0, window_s[0], window_s[1] - window_s[0],
                           {"requests": requests, "window": window}, queue, queue)

    def test_bursts_and_trends(self):
        ramp = numpy.arange(10.0)
        self.assertTrue(numpy.allclose(figures.detrended(ramp), ramp.mean()))
        lags_s = [1.0, 2.0, 4.0]
        self.assertAlmostEqual(figures.burst_s(lags_s, [0.9, 1 / math.e, 0.1]), 2.0)
        between = figures.burst_s(lags_s, [0.9, 0.5, 0.2])   # 1/e is 0.44 of the way from 0.5 to 0.2, in log(lag)
        self.assertAlmostEqual(math.log(between), math.log(2) + (0.5 - 1 / math.e) / 0.3 * math.log(2))
        self.assertIsNone(figures.burst_s(lags_s, [None, 0.9, 0.8]))
        self.assertEqual(figures.burst_s(lags_s, [0.2, None, None]), 1.0)

    def test_the_dispersion_around_its_trend(self):
        rng = numpy.random.default_rng(2)
        # Poisson arrivals of independent sizes at a rate rising linearly from 0 to 45 per second over 400 s.
        times = numpy.sort(rng.uniform(0, 1, 9000) ** 0.5 * 400)
        sizes = rng.integers(100, 2000, len(times))
        requests = [prefill_request(at, [(at + 0.5, int(size))]) for at, size in zip(times, sizes)]
        run = self.run_of(requests, (0.0, 400.0))
        raw = metrics.dispersion(requests, 0, 400 * NS, [1.0, 20.0])
        around = figures.dispersion_detrended(run, [1.0, 20.0])
        for width in ("1", "20"):   # the ramp, and around it a Poisson stream again
            self.assertGreater(raw[width]["D_rel"], 3.0)
            self.assertAlmostEqual(around[width], 1.0, delta=0.3)
        self.assertEqual(figures.dispersion_detrended(self.run_of([], (0.0, 10.0)), [1.0]), {"1": None})

    def test_the_controls_band(self):
        rng = numpy.random.default_rng(3)
        times = numpy.sort(rng.uniform(0, 300, 2000))
        requests = [prefill_request(at, [(at + 0.5, int(size))]) for at, size in zip(times, rng.integers(10, 900, 2000))]
        band = figures.control_band([self.run_of(requests, (0.0, 300.0))], [1.0, 10.0], 30)
        for low, high in band.values():
            self.assertLess(low, 1.0)
            self.assertLess(0.8, high)
        # In their order: sizes that grow over the window cluster the tokens even at independent times.
        growing = [prefill_request(at, [(at + 0.5, 10 + int(at) * 20)]) for at in times]
        low, _ = figures.control_band([self.run_of(growing, (0.0, 300.0))], [10.0], 30)["10"]
        self.assertGreater(low, 1.5)

    def test_the_chance_of_a_mean(self):
        self.assertAlmostEqual(figures.chance_range([0.1]), 0.1)
        self.assertAlmostEqual(figures.chance_range([0.1, 0.1, None]), 0.1 / math.sqrt(2))
        self.assertIsNone(figures.chance_range([None]))

    def test_the_first_tokens_parts(self):
        done = {"status": "sent", "bootstrap_entry_ns": 1 * NS, "wait_entry_ns": 3 * NS, "forward_entry_ns": 4 * NS}
        turn = {"phase": "measured", "status": "completed", "token_us": [5_500_000, 6_000_000]}
        first = prefill_request(0, [(5, 10)], turn=turn, done=done)
        second = prefill_request(0, [(5, 10)], turn={**turn, "token_us": [3_500_000]},
                                 done={**done, "wait_entry_ns": 1 * NS})
        left_out = [prefill_request(0, [(5, 10)], turn={**turn, "phase": "warmup"}, done=done),
                    prefill_request(0, [(5, 10)], turn={**turn, "status": "aborted"}, done=done),
                    prefill_request(0, [(5, 10)], turn=turn, done={**done, "bootstrap_entry_ns": None}),
                    prefill_request(0, [(5, 10)], turn=turn, done=None)]
        parts = figures.first_token_parts([first, second, *left_out])
        self.assertEqual(parts, {"kv": 1.0, "waiting": 2.0, "rest": 1.5})   # (2, 1, 2.5) and (0, 3, 0.5)
        self.assertEqual(figures.first_token_parts(left_out), {})

    def test_a_part_is_read_from_its_whole(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(figures.campaign_directory(root / "first"), root / "small")
            self.assertEqual(figures.campaign_directory(root / "elsewhere"), root / "elsewhere")


if __name__ == "__main__":
    unittest.main()
