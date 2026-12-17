"""agentic_prefill/e2/figures.py on campaigns of tests/fake_engine.py (tests/test_agentic_e2.py's): every figure drawn
or skipped with its reason, the numbers that figures.py computes itself, and the campaigns the node may hold:
smoke-sized, still running, without a finished run, of separate batching. Needs matplotlib."""
import copy
import json
import shutil
import statistics
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_agentic_e2 import CONFIG, NODE, FakeLauncher  # noqa: E402

from agentic_prefill.e2 import figures as e2_figures  # noqa: E402
from agentic_prefill.e2 import plan as e2_plan  # noqa: E402
from agentic_prefill.e2 import run as e2_run  # noqa: E402
from agentic_prefill.e2 import summarize  # noqa: E402

FIGURES = ("throughput_ratio", "throughput", "chunk_iterations", "slowdown_vs_chunk_share", "token_gaps", "first_token",
           "barrier", "arm_checks")


def run_fake_campaign(directory: Path, config: dict) -> Path:
    """config's campaign "test" on fake engines (test_agentic_e2's), in directory/results/test."""
    directory.mkdir(parents=True)
    config_path = directory / "e2.yaml"
    config_path.write_text(yaml.safe_dump(config))
    (directory / "gates").mkdir()
    launcher = FakeLauncher(e2_plan.plan(config, "test"), directory / "gates")
    outcome = e2_run.run_campaign("test", config_path, directory / "results", launcher.launcher(), NODE)
    assert not outcome["not_finished"], outcome
    return directory / "results" / "test"


def draw(campaign_dir: Path) -> tuple[set[str], dict[str, str]]:
    """figures.py's main on the campaign: the figures drawn, and those not drawn with the reason (figures.md)."""
    e2_figures.main([str(campaign_dir)])
    lines = (campaign_dir / "figures" / "figures.md").read_text().splitlines()
    drawn = {line[3:-4] for line in lines if line.startswith("## ") and line.endswith(".png")}
    skipped = dict(line[2:].split(": ", 1) for line in lines[lines.index("## Not drawn"):] if line.startswith("- ")) \
        if "## Not drawn" in lines else {}
    for name in drawn:
        assert (campaign_dir / "figures" / f"{name}.png").stat().st_size > 0, name
    return drawn, skipped


def profile_windows(campaign_dir: Path) -> list[tuple[Path, dict]]:
    return [(path.parent, record) for path in sorted(campaign_dir.glob("*/records.jsonl"))
            for record in summarize.read_jsonl(path) if record["record"] == "profile_window"]


class E2FiguresTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.directory = Path(directory.name)
        cls.campaign = run_fake_campaign(cls.directory / "full", CONFIG)   # T-D2: c = 4 at M = 8, c = 32 at M = 4, 8
        # Traces reduced for one traced run (I = 3 / 2 in every forward), unreadable for another.
        windows = profile_windows(cls.campaign)
        (engine_dir, window), (bad_dir, bad_window) = windows[0], windows[-1]
        cls.reduced = engine_dir / f"trace_costs-{window['profile_id']}.jsonl"
        cls.reduced.write_text("".join(json.dumps({"forward_ct": forward, "ranks": [{"worker_cost_ms": 3.0},
                                                                                    {"worker_cost_ms": 1.0}]}) + "\n"
                                       for forward in range(window["first_forward_ct"], window["last_forward_ct"] + 1)))
        cls.unreadable = bad_dir / f"trace_costs-{bad_window['profile_id']}.jsonl"
        cls.unreadable.write_text('{"forward_ct": 1, "ran')
        cls.reduced_run, cls.unreadable_run = window["run"], bad_window["run"]
        cls.drawn, cls.skipped = draw(cls.campaign)
        cls.runs = e2_figures.load_runs(cls.campaign, lambda name, why: None)

    def test_every_figure_is_drawn_or_skipped_with_its_reason(self):
        # The fake step log has no graph mode and no padded tokens: arm_checks has nothing to show.
        self.assertEqual(self.drawn, set(FIGURES) - {"arm_checks"})
        self.assertEqual(self.skipped, {"arm_checks": "the step logs hold neither graph modes nor padded tokens"})
        self.assertIn("figures.md", {path.name for path in (self.campaign / "figures").iterdir()})

    def test_the_numbers_figures_computes(self):
        figures = e2_figures.Figures(self.campaign, self.runs, plotting_canvas(self.directory / "numbers"))
        rows = [run.row for run in self.runs]
        self.assertEqual(len(rows), 12)
        for (c, interval, d), ratios in figures.repeats.items():   # paired by repeat
            arms = {(row["arm"], row["repeat"]): row["decode_tok_s"] for row in rows
                    if (row["c"], row["M"], row["d"]) == (c, interval, d)}
            self.assertEqual(ratios, [arms["staggered", repeat] / arms["aligned", repeat] for repeat in (0, 1)])
            self.assertAlmostEqual(statistics.fmean(ratios), figures.cells[c, interval, d][e2_figures.RATIO])
        for c in (4, 32):   # T_dec: the largest M's runs
            self.assertEqual(figures.t_dec_ms[c, 2], statistics.median(
                row["T_dec_ms"] for row in rows if row["c"] == c and row["M"] == 8 and row["T_dec_ms"] is not None))
        for run in self.runs:
            row = run.row
            self.assertEqual(len(run.gaps_ms), row["forwards"])
            self.assertAlmostEqual(statistics.fmean(run.gaps_ms), row["iteration_ms_mean"])
            # A traced run's TTFT leaves out the round that the window leaves out; the others' are summarize.py's.
            self.assertEqual(len(run.ttft_ms), row["ttft_n"] - (2 if row["repeat"] == 0 else 0), row["run"])
            if row["repeat"]:
                self.assertAlmostEqual(summarize.percentile(run.ttft_ms, 50), row["ttft_ms_p50"])
        self.assertEqual(e2_figures.Figures.cost_per_chunk_share([(10.0, 20.0), (20.0, 40.0)]), 2.0)

    def test_already_reduced_traces_only_and_nothing_deleted(self):
        reduced = [run.row for run in self.runs if "I_mean" in run.row]
        self.assertEqual([(row["run"], row["I_mean"]) for row in reduced], [(self.reduced_run, 1.5)])
        self.assertTrue(any("I_error" in run.row and run.row["run"] == self.unreadable_run for run in self.runs))
        self.assertTrue(self.reduced.exists() and self.unreadable.exists())
        self.assertEqual(len(list(self.campaign.glob("*/trace_costs-*.jsonl"))), 2)   # no reduction started

    def test_arms_on_different_graph_paths_are_flagged(self):
        runs = copy.deepcopy(self.runs)
        for run in runs:
            run.row.update(chunk_graph_share=1.0 if run.row["arm"] == "aligned" else 0.0, padding_share=0.5,
                           decode_graph_share=0.5)
        figures = e2_figures.Figures(self.campaign, runs, plotting_canvas(self.directory / "paths"))
        self.assertTrue(all(figures.confounded(cell) for cell in figures.cells))
        figures.draw()
        self.assertEqual({entry["name"] for entry in figures.canvas.entries}, set(FIGURES))
        self.assertIn("hollow", next(entry["reading"] for entry in figures.canvas.entries
                                     if entry["name"] == "throughput_ratio"))

    def test_a_smoke_sized_campaign(self):
        config = copy.deepcopy(CONFIG)
        config["campaigns"]["test"].update(chunk_tokens=[32], interval_iterations=[8], repeats=1)
        drawn, skipped = draw(run_fake_campaign(self.directory / "smoke", config))
        self.assertEqual(set(skipped), {"throughput_ratio", "barrier", "arm_checks"})
        self.assertRegex(skipped["throughput_ratio"], r"^one cell only \(c = 32, M = 8, d = 2\): its ratio is \d")
        self.assertIn("e2_summarize.sh test --traces", skipped["barrier"])
        self.assertEqual(drawn | set(skipped), set(FIGURES))

    def test_a_campaign_still_running(self):
        campaign = self.directory / "running" / "test"
        shutil.copytree(self.campaign, campaign, ignore=shutil.ignore_patterns("figures"))
        steplog = next(campaign.glob("T-D2-mixed-c4-*")) / "plugin_logs" / "steplog" / "rank1.jsonl"
        with steplog.open("a") as output:
            output.write('{"record": "step", "rank": 1, "forw')   # a line being written
        drawn, skipped = draw(campaign)
        self.assertRegex(skipped.pop("T-D2-mixed-c4-1"), "^its logs do not read: JSONDecodeError")
        self.assertEqual(drawn | set(skipped), set(FIGURES))
        self.assertIn("throughput_ratio", drawn)   # c = 32's two cells

    def test_a_campaign_without_a_finished_run(self):
        campaign = self.directory / "empty" / "test"
        campaign.mkdir(parents=True)
        shutil.copy(self.campaign / "e2.yaml", campaign)
        self.assertEqual(draw(campaign), (set(), {"every figure": "no finished measured run to draw"}))

    def test_separate_batching_is_not_drawn(self):
        campaign = self.directory / "separate" / "test"
        shutil.copytree(self.campaign, campaign, ignore=shutil.ignore_patterns("figures"))
        for path in campaign.glob("*/records.jsonl"):
            path.write_text(path.read_text().replace('"batching": "mixed"', '"batching": "separate"'))
        drawn, skipped = draw(campaign)
        self.assertEqual(drawn, set())
        self.assertEqual(set(skipped), {"T-D2-mixed-c4-1", "T-D2-mixed-c32-1", "every figure"})


def plotting_canvas(out: Path):
    from agentic_prefill import plotting
    return plotting.Canvas(out, "test")


if __name__ == "__main__":
    unittest.main()
