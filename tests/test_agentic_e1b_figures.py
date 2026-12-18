"""agentic_prefill/e1b/figures.py on test_agentic_e1b.py's synthetic campaigns: every figure written or skipped with its
reason, for the propagation grid (a failed window, a missing run), the MoE grid (m = 1, 2, 4), traces reduced before
the router split, no traces, step logs without padded rows, and a campaign without runs; and the numbers that the
figures compute themselves. CPU only; needs matplotlib and yaml; from the repository root:
    python3 -m pytest -q tests/test_agentic_e1b_figures.py
"""
import contextlib
import importlib.util
import io
import json
import shutil
import statistics
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_agentic_e1b as synthetic  # noqa: E402

from agentic_prefill.e1b import figures, moe_phase, summarize, windows  # noqa: E402
from client import engine  # noqa: E402

PROPAGATION = ("propagation", "others_slowdown", "barrier_split", "cost_of_a_prefill")
FORWARD = ("forward_parts", "router_vs_chunk", "moe_vs_aligned", "prefill_latency")


def draw(campaign_dir: Path) -> tuple[set[str], dict[str, str]]:
    """figures.main on the campaign: the PNGs written and figures.md's 'not drawn' reasons."""
    out = campaign_dir.parent / f"{campaign_dir.name}-figures"
    shutil.rmtree(out, ignore_errors=True)
    with contextlib.redirect_stdout(io.StringIO()):
        figures.main([str(campaign_dir), "--out", str(out)])
    index = (out / "figures.md").read_text()
    skipped = dict(line[2:].split(": ", 1) for line in index.split("## Not drawn")[-1].splitlines()
                   if line.startswith("- ")) if "## Not drawn" in index else {}
    written = {path.stem for path in out.glob("*.png")}
    for name in written:
        assert f"## {name}.png" in index, name
    return written, skipped


def rewrite_jsonl(path: Path, change) -> None:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    path.write_text("".join(json.dumps(change(row)) + "\n" for row in rows))


@unittest.skipUnless(importlib.util.find_spec("matplotlib"), "needs matplotlib")
class E1bFiguresTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        root = Path(cls.directory.name)
        cls.propagation_dir, _ = synthetic.write_synthetic_campaign(root / "propagation")
        cls.moe_dir, _ = synthetic.write_synthetic_campaign(root / "moe", synthetic.E1bMoePhaseTest.GRID)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def copy(self, campaign_dir: Path) -> Path:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return Path(shutil.copytree(campaign_dir, Path(directory.name) / "synth"))

    def assertDrawn(self, written: set, skipped: dict, expected_skips: dict[str, str]) -> None:
        self.assertEqual(set(skipped), set(expected_skips), skipped)
        for name, why in expected_skips.items():
            self.assertIn(why, skipped[name], name)
        self.assertEqual(written | set(skipped), set(PROPAGATION + FORWARD))
        self.assertFalse(written & set(skipped))

    def test_the_propagation_grid(self):
        # One layout, c 64 and 512, K 0 and 32K; c 512 K 0's window did not reduce, c 64 K 32K never ran.
        written, skipped = draw(self.propagation_dir)
        one = "one prefill at a time in every run (m = 1)"
        self.assertDrawn(written, skipped, {"moe_vs_aligned": one, "prefill_latency": one})

    def test_the_moe_grid(self):
        written, skipped = draw(self.moe_dir)
        self.assertDrawn(written, skipped, {"others_slowdown": "fewer than two cached contexts"})

    def test_reduced_before_the_router_split(self):
        campaign_dir = self.copy(self.moe_dir)
        for path in campaign_dir.glob("*/trace_costs.jsonl"):
            rewrite_jsonl(path, lambda row: row | {"ranks": [
                {key: value for key, value in rank.items()
                 if key not in ("router_ms", "experts_ms", "simulated_routing_ms", "pre_barrier_router_ms")}
                for rank in row["ranks"]]} if "ranks" in row else row)
        written, skipped = draw(campaign_dir)
        self.assertDrawn(written, skipped, {"others_slowdown": "fewer than two cached contexts",
                                            "router_vs_chunk": figures.NO_SPLIT})
        index = (campaign_dir.parent / "synth-figures" / "figures.md").read_text()
        self.assertIn("The router is not split from the experts here", index)
        self.assertIn("the MoE phase, its router included", index)

    def test_no_traces(self):
        campaign_dir = self.copy(self.moe_dir)
        for path in campaign_dir.glob("*/trace_costs.jsonl"):
            path.unlink()
        written, skipped = draw(campaign_dir)
        self.assertDrawn(written, skipped, {
            "others_slowdown": "fewer than two cached contexts", "barrier_split": figures.NO_TRACES,
            "forward_parts": figures.NO_TRACES, "router_vs_chunk": figures.NO_TRACES,
            "moe_vs_aligned": "no chunk size traced both with one prefill and with several"})

    def test_windows_not_reduced_are_left_as_they_are(self):
        campaign_dir = self.copy(self.propagation_dir)
        costs = sorted(campaign_dir.glob("*/trace_costs.jsonl"))
        rows = windows.read_jsonl(costs[0])
        left = next(row["profile_id"] for row in rows if "error" not in row)
        costs[0].write_text("".join(json.dumps(row) + "\n" for row in rows if row["profile_id"] != left))
        trace = costs[0].parent / engine.TRACES_SUBDIR / left / f"{left}-TP-0-DP-0-EP-0.trace.json.gz"
        trace.parent.mkdir(parents=True, exist_ok=True)
        trace.write_bytes(b"a trace")
        before = costs[0].read_text()
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            figures.main([str(campaign_dir), "--out", str(campaign_dir / "figures")])
        self.assertEqual((costs[0].read_text(), trace.read_bytes()), (before, b"a trace"))
        total = sum(record["record"] == "profile_window" and not record["run"].startswith("warmup")
                    for path in campaign_dir.glob("*/records.jsonl") for record in windows.read_jsonl(path))
        self.assertIn(f"1 of {total} trace windows not reduced, left out of the traced figures: native/e1b_summarize.sh synth",
                      printed.getvalue())
        # The summary reduces it: here an error row, the trace not being one.
        summarize.summarize_campaign(campaign_dir)
        self.assertIn("error", windows.read_jsonl(costs[0])[-1])

    def test_step_logs_without_padded_rows(self):
        campaign_dir = self.copy(self.moe_dir)
        for path in campaign_dir.glob("*/plugin_logs/steplog/rank*.jsonl"):
            rewrite_jsonl(path, lambda row: {key: value for key, value in row.items()
                                             if key not in ("local_tokens", "padded_tokens", "padding_mode")})
        written, skipped = draw(campaign_dir)
        self.assertDrawn(written, skipped, {"others_slowdown": "fewer than two cached contexts"})
        summary = summarize.summarize_campaign(campaign_dir)
        row = summary.cells[0].row
        self.assertIsNone(row["trace_padding_ms"])
        self.assertNotIn("padding", figures.split_percent(row))

    def test_a_campaign_without_runs(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        campaign_dir = Path(directory.name) / "synth"
        campaign_dir.mkdir()
        shutil.copy(self.propagation_dir / "e1b.yaml", campaign_dir / "e1b.yaml")
        written, skipped = draw(campaign_dir)
        self.assertEqual((written, set(skipped)), (set(), set(PROPAGATION + FORWARD)))


class E1bFigureNumbersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        root = Path(cls.directory.name)
        cls.propagation = summarize.summarize_campaign(synthetic.write_synthetic_campaign(root / "propagation")[0])
        cls.moe = summarize.summarize_campaign(
            synthetic.write_synthetic_campaign(root / "moe", synthetic.E1bMoePhaseTest.GRID)[0])

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_split_percent(self):
        for cell in self.propagation.cells:
            row = cell.row
            if not row["trace_points"]:
                self.assertIsNone(row["trace_wait_ms"])
                continue
            parts = {part: row[f"trace_{part}_ms"] for part in summarize.SPLIT}
            positive = sum(max(value, 0.0) for value in parts.values())
            percent = figures.split_percent(row)
            self.assertEqual(list(percent), list(summarize.SPLIT))
            for part, value in parts.items():
                self.assertAlmostEqual(percent[part], value / positive * 100)
            self.assertAlmostEqual(sum(value for value in percent.values() if value > 0), 100.0)
            self.assertAlmostEqual(percent["graph"], synthetic.GRAPH / positive * 100)
        self.assertIsNone(figures.split_percent({f"trace_{part}_ms": 0.0 for part in summarize.SPLIT}))
        # A negative part keeps the others' shares of the positive sum.
        row = {"trace_wait_ms": 6.0, "trace_graph_ms": 2.0, "trace_padding_ms": None, "trace_expert_ms": 2.0,
               "trace_other_ms": -1.0}
        self.assertEqual(figures.split_percent(row), {"wait": 60.0, "graph": 20.0, "expert": 20.0, "other": -10.0})

    def test_forward_parts(self):
        intervals = {}
        for row in self.moe.moe_samples.forwards:
            intervals.setdefault(moe_phase.cell_key(row), []).append(row["interval_traced_ms"])
        for cell in self.moe.moe_cells:
            forward_ms = statistics.median(intervals[tuple(cell[key] for key in moe_phase.CELL_KEYS)])
            parts = figures.forward_parts(cell, forward_ms)
            own = cell["pre_barrier_prefill_ms"] if cell["m"] else cell["pre_barrier_decode_ms"]
            self.assertEqual(parts[:4], [own, cell["transfer_ms"], cell["router_ms"],
                                         cell["moe_phase_ms"] - cell["router_ms"]])
            self.assertAlmostEqual(parts[4], max(forward_ms - sum(parts[:4]), 0.0))
            if not cell["m"]:   # the synthetic decode-only forward: OWN, its MoE phase and transfer, x OVERHEAD
                self.assertAlmostEqual(parts[0], synthetic.OWN)
                self.assertAlmostEqual(parts[3], (1 - synthetic.ROUTER_SHARE) * synthetic.MOE)
                self.assertAlmostEqual(sum(parts), synthetic.OVERHEAD * synthetic.T_DEC)
        cell = self.moe.moe_cells[1] | {"router_ms": None}
        self.assertEqual(figures.forward_parts(cell, 1000.0)[2:4], [0.0, cell["moe_phase_ms"]])
        self.assertIsNone(figures.forward_parts(cell | {"transfer_ms": None}, 1000.0))

    def test_over_one_prefill(self):
        cells = [cell for cell in self.moe.moe_cells if cell["m"]]
        times = figures.over_one_prefill(cells, "moe_ms")
        real = figures.over_one_prefill(cells, "rows", "gathered_rows")
        gathered = figures.over_one_prefill(cells, "gathered_rows")
        latency = figures.over_one_prefill(cells, "e2e_ms_p50")
        self.assertEqual(set(times), {(4, "mixed", c, m) for c in (64, 256) for m in (1, 2, 4)})
        decodes = synthetic.SYNTH_DECODES
        for (_, _, c, m), value in times.items():
            self.assertAlmostEqual(value, 1.0)   # the synthetic MoE phase follows the gathered rows
            self.assertAlmostEqual(gathered[4, "mixed", c, m], 1.0)
            self.assertAlmostEqual(real[4, "mixed", c, m], (m * c + 4 * decodes) / (4 * synthetic.padded_rows(c)))
            self.assertAlmostEqual(latency[4, "mixed", c, m], 1.0, places=4)
        # A cell without its m = 1 is left out.
        self.assertEqual(figures.over_one_prefill([cell for cell in cells if cell["m"] > 1], "moe_ms"), {})


if __name__ == "__main__":
    unittest.main()
