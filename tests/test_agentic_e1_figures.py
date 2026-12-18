"""agentic_prefill/e1/figures.py on test_agentic_e1.py's synthetic campaigns (known cost model, a late injection, a
failed run, a restarted engine; step rows without graph or forward modes): every figure is written or skipped with its
reason, on the full grid, a smoke-sized one, one without GPU times and one of separate batching alone; and the numbers
that figures.py computes itself. CPU only; needs matplotlib and yaml; from the repository root:
    python3 -m pytest -q tests/test_agentic_e1_figures.py
"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_agentic_e1 as e1_test  # noqa: E402
from test_agentic_e1 import (AFTER_EVENT_MS, GPU_SHARE, SYNTH_CAMPAIGN, T_DEC, TRUE, true_delta,  # noqa: E402
                             true_ttft_and_deltas, write_synthetic_campaign)

from agentic_prefill.e1 import plan as e1_plan  # noqa: E402
from agentic_prefill.e1 import summarize  # noqa: E402

try:
    import matplotlib  # noqa: F401
    from agentic_prefill.e1 import figures
except ModuleNotFoundError:
    figures = None

NAMES = ("chunk_cost", "cost_model", "work_per_prefill", "feasibility", "least_ttft", "chunk_budget",
         "averaged_slowdown", "cached_read")
SMOKE = {**SYNTH_CAMPAIGN, "batching": ["mixed"], "chunk_tokens": [512], "new_tokens": [2000],
         "cached_tokens": [0, 65536], "phantom_cached_tokens": [65536]}


def draw(campaign_dir: Path) -> tuple[set[str], str]:
    """figures.main on a campaign: the PNGs written and figures.md."""
    out = campaign_dir / "figures"
    with contextlib.redirect_stdout(io.StringIO()):
        figures.main([str(campaign_dir), "--out", str(out)])
    return {path.stem for path in out.glob("*.png")}, (out / "figures.md").read_text()


@unittest.skipIf(figures is None, "matplotlib is not installed")
class E1FiguresTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.results = Path(directory.name)

    def campaign(self, grid: dict | None = None) -> Path:
        with mock.patch.object(e1_test, "SYNTH_CAMPAIGN", grid or SYNTH_CAMPAIGN):
            campaign_dir, _ = write_synthetic_campaign(self.results)
        return campaign_dir

    def assertDrawn(self, drawn: set[str], index: str, skipped: dict[str, str]) -> None:
        self.assertEqual(drawn, set(NAMES) - set(skipped))
        for name in drawn:
            self.assertIn(f"## {name}.png", index)
        for name, why in skipped.items():
            self.assertIn(f"- {name}: {why}", index)
        self.assertEqual("## Not drawn" in index, bool(skipped))

    def test_the_full_grid(self):
        drawn, index = draw(self.campaign())
        self.assertDrawn(drawn, index, {})
        self.assertIn("# E1 synth: model, T-D2, B = 8 at 16K, 37/38 runs", index)
        for field in ("Answers", "x", "y", "Reading", "Sample"):
            self.assertEqual(index.count(f"- {field}: "), len(NAMES), field)

    def test_a_smoke_sized_campaign(self):
        # One batching, c, P: no W fit (2 cells), the chunk fit predicts; one phantom K, so no phantom fit.
        drawn, index = draw(self.campaign(SMOKE))
        self.assertDrawn(drawn, index, {})
        self.assertIn("whole: one K measured, no fit (1 K measured, 2 needed)", index)

    def test_a_step_log_without_gpu_times(self):
        campaign_dir = self.campaign()
        for path in campaign_dir.glob("*/plugin_logs/steplog/rank0.jsonl"):
            lines = [line for line in path.read_text().splitlines() if json.loads(line)["record"] != "device_time"]
            path.write_text("\n".join(lines) + "\n")
        drawn, index = draw(campaign_dir)
        self.assertDrawn(drawn, index, {})
        self.assertIn("The step log has no GPU times", index)
        self.assertIn("S_gap = 5 T_dec, both in wall time", index)

    def test_separate_batching_alone(self):
        drawn, index = draw(self.campaign({**SYNTH_CAMPAIGN, "batching": ["separate"]}))
        self.assertDrawn(drawn, index, {
            "least_ttft": "no mixed batching: with separate batching every chunk stops the decodes",
            "chunk_budget": "no mixed batching"})


@unittest.skipIf(figures is None, "matplotlib is not installed")
class E1FigureNumbersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        campaign_dir, _ = write_synthetic_campaign(Path(cls.directory.name))
        cls.summary = summarize.summarize_campaign(campaign_dir)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def assertClose(self, actual: float, expected: float, rel: float = 1e-4):
        self.assertLessEqual(abs(actual - expected), rel * abs(expected) + 1e-9, (actual, expected))

    def cells(self, **values) -> list[summarize.Cell]:
        return [cell for cell in self.summary.cells if all(cell.row[key] == value for key, value in values.items())]

    def test_chunk_medians_and_the_largest_gap(self):
        for batching in ("mixed", "separate"):
            cell = self.cells(batching=batching, c=512, P=2000, K=65536)[0]
            medians = figures.chunk_medians(cell)
            self.assertEqual([(chunk["j"], chunk["c_j"]) for chunk in medians], list(enumerate([512, 512, 512, 464])))
            self.assertEqual([figures.near_full(chunk) for chunk in medians], [True] * 4)   # 464 >= 0.75 x 512
            _, deltas = true_ttft_and_deltas(TRUE if batching == "mixed" else e1_test.SEPARATE, 2000, 65536, 512)
            for chunk, delta in zip(medians, deltas):
                self.assertIsNone(chunk["graph"])   # the synthetic step rows have no graph_mode
                self.assertClose(chunk["delta_ms"], delta)
                self.assertClose(chunk["delta_gpu_ms"], GPU_SHARE * delta)
            # Mixed: the slowest iteration; separate: one gap over every chunk, then the next forward's.
            largest = (T_DEC + max(*deltas, AFTER_EVENT_MS) if batching == "mixed"
                       else sum(deltas) + T_DEC + AFTER_EVENT_MS)
            self.assertClose(figures.largest_gap(cell), largest / T_DEC - 1)
        rest =figures.chunk_medians(self.cells(batching="mixed", c=2048, P=1000, K=0)[0])   # one chunk of 1000
        self.assertEqual([figures.near_full(chunk) for chunk in rest], [False])

    def test_the_measured_bound(self):
        for new_tokens in (1000, 2000):
            for cached in (0, 32768, 65536):
                least = min(sum(true_ttft_and_deltas(TRUE, new_tokens, cached, c)[1]) for c in (64, 512, 2048))
                for epsilon in (0.1, 0.5):
                    cells = self.cells(batching="mixed", P=new_tokens, K=cached)
                    self.assertClose(summarize.measured_bound(cells, epsilon), least * (1 + epsilon) / epsilon)

    def test_the_budgets(self):
        s_gap, sizes = 5 * T_DEC, summarize.predicted_sizes(self.cells(batching="mixed"))
        self.assertEqual((sizes[0], sizes[-1]), (64, 2000))
        row = next(row for row in self.summary.h1b if row["batching"] == "mixed")
        mixed = self.cells(batching="mixed")
        # At K = 0 it is summary.txt's tau*; at K: the largest c whose every chunk meets S_gap.
        self.assertEqual(summarize.budget_clock(mixed), ("gpu_ms", "T_dec_gpu_ms"))
        self.assertEqual(summarize.measured_budget([cell for cell in mixed if cell.row["K"] == 0], GPU_SHARE * s_gap,
                                                   "gpu_ms"), row["tau_measured"])
        for cached in (0, 32768, 65536):
            expected = max((c for c in (64, 512, 2048) if all(
                T_DEC + delta <= s_gap for new_tokens in (1000, 2000)
                for delta in true_ttft_and_deltas(TRUE, new_tokens, cached, c)[1])), default=None)
            at = [cell for cell in mixed if cell.row["K"] == cached]
            self.assertEqual(summarize.measured_budget(at, s_gap, "interval_ms"), expected, cached)
            # GPU time is 0.9 of the interval here, and T_dec's too.
            self.assertEqual(summarize.measured_budget(at, GPU_SHARE * s_gap, "gpu_ms"), expected, cached)
        self.assertEqual([summarize.measured_budget([cell for cell in mixed if cell.row["K"] == cached], s_gap,
                                                    "interval_ms") for cached in (0, 65536)], [512, 64])
        _, coefficients = summarize.prediction_fit(self.summary.fits, ("mixed", 8, 16384))
        self.assertEqual(summarize.predicted_budget(coefficients, GPU_SHARE * T_DEC, GPU_SHARE * s_gap, 0, sizes),
                         row["tau_predicted"])
        for cached in (0, 40000, 65536):
            self.assertEqual(summarize.predicted_budget(coefficients, T_DEC, s_gap, cached, sizes),
                             max((c for c in range(64, 2001, 16) if T_DEC + true_delta(TRUE, c, cached) <= s_gap),
                                 default=None))

    def test_the_context_part_of_a_chunk(self):
        # Paired by P and index with the K = 0 chunk: delta c_j K + eta K; the median over c_j in {512 x 4, 488, 464}.
        for batching, coefficients in (("mixed", TRUE), ("separate", e1_test.SEPARATE)):
            for clock, share in (("delta_ms", 1.0), ("delta_gpu_ms", GPU_SHARE)):
                parts = figures.context_parts(self.cells(batching=batching, c=512), clock)
                self.assertEqual([(cached, graph) for cached, graph, _ in parts], [(32768, None), (65536, None)])
                for cached, _, value in parts:
                    self.assertClose(value, share * cached * (coefficients["delta"] * 512 + coefficients["eta"]))
        # c = 2048: P = 2000 runs one chunk of 2000 (near full), P = 1000 one of 1000 (not); a cell missing (MISSING).
        parts = figures.context_parts(self.cells(batching="separate", c=2048), "delta_ms")
        expected = {32768: e1_test.SEPARATE["delta"] * 2000 * 32768 + e1_test.SEPARATE["eta"] * 32768}
        self.assertEqual([cached for cached, _, _ in parts], [32768])
        self.assertClose(parts[0][2], expected[32768])
        self.assertEqual(e1_plan.chunk_split(1000, 2048), [1000])


if __name__ == "__main__":
    unittest.main()
