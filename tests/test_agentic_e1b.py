"""agentic_prefill/e1b (plan.py, run.py, windows.py, summarize.py): the plans of e1b.yaml's campaigns; a small
campaign against tests/fake_engine.py on one layout of 2 replicas, both decoding, replica 0 receiving the prefills,
both batchings, each run's last injection traced, a rerun that starts no engine, and its summary end to end; the
reduction of a window's traces (synthetic kernel traces, test_traces.py's); the summary on a synthetic campaign of 4
replicas whose step rows and trace costs follow a known model, which the propagation, the barrier split and the fits
must recover; the runs of m aligned prefills (plan, fake engine, summary) and the MoE phase's table. CPU only; needs aiohttp and yaml; from the repository root:
    python3 -m pytest -q tests/test_agentic_e1b.py
"""
import contextlib
import copy
import io
import json
import math
import shutil
import statistics
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_traces  # noqa: E402
from fake_engine import FakeEngine  # noqa: E402

from agentic_prefill.e1b import plan as e1b_plan  # noqa: E402
from agentic_prefill.e1b import run as e1b_run  # noqa: E402
from agentic_prefill.e1b import moe_phase, summarize, windows  # noqa: E402
from agentic_prefill.e2 import run as e2_run  # noqa: E402
from analysis import traces  # noqa: E402
from client import engine  # noqa: E402

ITERATION_S = 0.004
NEW_TOKENS, CACHED_TOKENS, DECODE_CONTEXT = 20, 100, 50
DECODES = 2   # B_r: 1 per GPU at attention TP 2
PACING = {"settle_iterations": 4, "baseline_iterations": 6, "gap_iterations": 6, "tail_iterations": 2,
          "server_warmup_injections": 1, "send_lead_s": 0.0, "min_send_lead_iterations": 4, "step_log_poll_s": 0.001,
          "engine_wait_timeout_s": 20, "run_attempts": 2, "trace": True, "trace_lead_iterations": 3,
          "trace_tail_iterations": 2, "trace_settle_iterations": 2}
CONFIG = {
    "model_path": "test/model",
    "layouts": {"T-D2": {"attn_dp_size": 2, "tp_size": 4, "ep_size": 4},    # attention TP 2
                "T-D4": {"attn_dp_size": 4, "tp_size": 8, "ep_size": 8}},
    "active_rank": 0,
    "population": {"decodes_per_gpu": 1, "context_tokens": DECODE_CONTEXT},
    "campaigns": {"test": {"layouts": ["T-D2"], "batching": ["mixed", "separate"], "chunk_tokens": [4, 16],
                           "new_tokens": [NEW_TOKENS], "cached_tokens": [0, CACHED_TOKENS], "injections_per_run": 2}},
    "pacing": PACING,
    "engine": {"server_flags": {"max_running_requests": 64}, "mem_fraction_static": None,
               "mem_fraction_static_by_engine": {}, "require_tuned_moe": False},
    "keep_traces": False,
    "estimates": {"iteration_s": 0.02, "prefill_token_s": 0.0001, "engine_start_s": 240, "run_overhead_s": 20,
                  "reduce_forward_rank_s": 0.03},
    "analysis": {"gap_target_factor": 5},
}
NODE = {"name": "test-node", "moe_config_dir": "/nonexistent/moe_configs"}


class FakeLauncher:
    """run.py's Launcher on fake engines: one per start, its chunk budget the engine's c, separate batching for a
    separate engine."""

    def __init__(self, campaign_plan: e1b_plan.Plan, gate_dir: Path):
        self.specs = {spec.name: spec for spec in campaign_plan.engines}
        self.gate_dir = gate_dir
        self.fakes: list[tuple[str, FakeEngine]] = []
        self.checked_models: list[str] = []

    def start(self, engine_config: dict, platform_config: dict, load_name: str, run_dir: Path) -> e2_run.EngineHandle:
        spec = self.specs[load_name]
        mixed = spec.batching == "mixed"
        assert engine_config["loads"][load_name] == {
            "chunked_prefill_size": spec.attn_dp_size * (spec.chunk_tokens + (DECODES if mixed else 0)),
            "enable_mixed_chunk": mixed, "pin_kv_pool": False}, engine_config["loads"][load_name]
        fake = FakeEngine(run_dir / engine.PLUGIN_LOGS_SUBDIR, spec.attn_dp_size, ITERATION_S, self.gate_dir,
                          chunk_tokens=spec.chunk_tokens, separate_batching=not mixed)
        self.fakes.append((load_name, fake))
        return e2_run.EngineHandle(fake.start(), run_dir, fake.stop, fake)

    def readback(self, handle, engine_config, platform_config, config, spec, runs) -> dict:
        return {}

    def check_model(self, model_path: str) -> None:
        self.checked_models.append(model_path)

    def launcher(self) -> e2_run.Launcher:
        return e2_run.Launcher(self.start, self.readback, self.check_model)


def read_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def step_rows(engine_dir: Path, rank: int) -> dict[int, dict]:
    return {row["forward_ct"]: row for row in read_records(engine_dir / "plugin_logs" / "steplog" / f"rank{rank}.jsonl")
            if row["record"] == "step"}


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record) + "\n" for record in records))


class E1bPlanTest(unittest.TestCase):
    def test_the_smoke_campaign(self):
        smoke = e1b_plan.plan(e1b_plan.read_config(), "smoke")
        self.assertEqual([spec.name for spec in smoke.engines],
                         ["S-D2-mixed-c512-B32", "S-D4-mixed-c512-B16", "S-D8-mixed-c512-B8"])
        for spec in smoke.engines:
            # 8 decodes per GPU: B_r = 8 x t, the mixed budget c + B_r per replica.
            self.assertEqual(spec.decodes_per_replica, 8 * spec.attn_tp_size, spec.name)
            self.assertEqual(spec.load_flags(), {"chunked_prefill_size": spec.attn_dp_size * (512 + 8 * spec.attn_tp_size),
                                                 "enable_mixed_chunk": True})
            runs = smoke.runs[spec.name]
            self.assertEqual([run.name for run in runs], ["warmup", f"P2000-K0-B{spec.decodes_per_replica}-Kd16384",
                                                          f"P2000-K65536-B{spec.decodes_per_replica}-Kd16384"])
            self.assertEqual((runs[0].kind, runs[0].new_tokens, runs[0].cached_tokens, runs[0].events),
                             ("warmup", 2000, 65536, 2))
            self.assertFalse(e1b_plan.traced(smoke.config, runs[0]))
            self.assertTrue(all(e1b_plan.traced(smoke.config, run) for run in runs[1:]))
        # S-D8: 8 decodes of (16,384 + 248) + 8, then 65,536 + 2,000 + 1, one page; the others hold the population.
        d8 = smoke.runs["S-D8-mixed-c512-B8"]
        self.assertEqual(e1b_plan.capacity_tokens(d8), 8 * (16384 + 248) + 8 + 67537 + 1)
        self.assertEqual(e1b_plan.population_capacity_tokens(d8[1]), 8 * (16384 + 248) + 8 + 1)
        self.assertEqual(e1b_plan.capacity_tokens(smoke.runs["S-D2-mixed-c512-B32"]), 32 * (16384 + 248) + 32 + 67537 + 1)
        self.assertIn("6 measured runs (6 traced)", e1b_plan.describe(smoke))

    def test_the_small_campaign_and_its_windows(self):
        small = e1b_plan.plan(e1b_plan.read_config(), "small")
        self.assertEqual(len(small.engines), 9)
        measured = [run for runs in small.runs.values() for run in runs if not run.warmup]
        self.assertEqual(len(measured), 27)
        run = small.runs["S-D8-mixed-c64-B8"][1]
        self.assertEqual((run.chunks_per_prefill, run.period, run.events), (32, 32 + 24, 3))
        # The last injection's window: 6 forwards before its target, its 32 chunks, 4 after.
        self.assertEqual(e1b_plan.trace_window(small.config, run, 1000), (2, 1000 + 2 * 56 - 6, 1000 + 2 * 56 + 31 + 4))
        self.assertEqual(e1b_plan.window_forwards(small.config, run), 42)
        self.assertEqual(e1b_plan.run_forwards(small.config, run), 16 + 32 + 3 * 56 + 16 + 1)
        for runs in small.runs.values():
            for run in runs:
                self.assertLessEqual(run.population_max_new_tokens, 4096)
        self.assertIn("27 measured runs (27 traced)", e1b_plan.describe(small))

    def test_the_moe_campaign(self):
        moe = e1b_plan.plan(e1b_plan.read_config(), "moe")
        self.assertEqual(len(moe.engines), 2 * 6)
        for spec in moe.engines:
            runs = moe.runs[spec.name]
            counts = [1, 2, 4] if spec.attn_dp_size == 4 else [1, 2, 4, 8]   # up to the layout's replicas
            self.assertEqual([run.aligned_prefills for run in runs], [max(counts), *counts])   # the warm-up: every one
            stem = f"P4096-K32768-B{spec.decodes_per_replica}-Kd16384"
            self.assertEqual([run.name for run in runs], ["warmup", stem, *[f"{stem}-m{count}" for count in counts[1:]]])
            # Every chunk is full: c divides P.
            self.assertEqual(set(e1b_plan.chunk_split(4096, spec.chunk_tokens)), {spec.chunk_tokens})
            for run in runs:
                self.assertLessEqual(run.population_max_new_tokens, 4096)
        self.assertEqual(e1b_plan.active_ranks({"active_rank": 3}, 4, 2), [3, 0])
        self.assertIn("42 measured runs (42 traced)", e1b_plan.describe(moe))
        # The other campaigns' runs keep their names: their finished runs still count.
        small = e1b_plan.plan(e1b_plan.read_config(), "small")
        self.assertTrue(all(run.aligned_prefills == 1 and "-m" not in run.name
                            for runs in small.runs.values() for run in runs))

    def test_the_pacing_must_trace_a_clean_baseline(self):
        for pacing, campaign in (({"trace_lead_iterations": 5}, {}), ({}, {"injections_per_run": 1})):
            config = copy.deepcopy(CONFIG)
            config["pacing"].update(pacing)
            config["campaigns"]["test"].update(campaign)
            with self.assertRaises(AssertionError):
                e1b_plan.plan(config, "test")
        config = copy.deepcopy(CONFIG)
        config["pacing"].update(trace=False)
        config["campaigns"]["test"].update(injections_per_run=1)
        self.assertEqual(len(e1b_plan.plan(config, "test").engines), 4)


class E1bRunTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.config_path = self.directory / "e1b.yaml"
        self.config_path.write_text(yaml.safe_dump(CONFIG))
        self.plan = e1b_plan.plan(CONFIG, "test")
        self.results_dir = self.directory / "results"
        (self.directory / "gates").mkdir()
        self.fake_launcher = FakeLauncher(self.plan, self.directory / "gates")

    def run_campaign(self) -> dict:
        return e1b_run.run_campaign("test", self.config_path, self.results_dir, self.fake_launcher.launcher(), NODE)

    def test_campaign_and_its_summary(self):
        outcome = self.run_campaign()
        self.assertEqual(outcome, {"finished": 8, "total": 8, "not_finished": []})   # 4 engines x 2 K
        self.assertEqual(self.fake_launcher.checked_models, ["test/model"])
        campaign_dir = self.results_dir / "test"
        fakes = dict(self.fake_launcher.fakes)
        for spec in self.plan.engines:
            engine_dir = campaign_dir / f"{spec.name}-1"
            records = read_records(engine_dir / e1b_run.RECORDS_FILE)
            self.assertEqual(records[0]["record"], "engine")
            self.assertEqual((records[0]["active_rank"], records[0]["kv_need_tokens"]),
                             (0, e1b_plan.capacity_tokens(self.plan.runs[spec.name])))
            runs = [record for record in records if record["record"] == "run"]
            self.assertEqual([run["name"] for run in runs], [run.name for run in self.plan.runs[spec.name]])
            rows = [step_rows(engine_dir, rank) for rank in range(2)]
            self.assertEqual(sorted(rows[0]), sorted(rows[1]))
            windows_seen = [record for record in records if record["record"] == "profile_window"]
            self.assertEqual(len(windows_seen), 2)   # the measured runs', not the warm-up's
            self.assertEqual([(window["profile_id"], window["first_forward_ct"], window["last_forward_ct"])
                              for window in windows_seen], fakes[spec.name].profile_windows)
            for run in runs:
                injections = [record for record in records if record["record"] == "injection"
                              and record["run"] == run["name"]]
                self.assertEqual(len(injections), run["events"])
                self.assertEqual((run["ranks"], run["population"]), (2, [DECODES, DECODE_CONTEXT]))
                # Every replica decodes B_r through the run, replica 1 in every forward of it.
                self.assertTrue(all(rows[1][forward]["decodes"] == DECODES and not rows[1][forward]["chunks"]
                                    for forward in range(run["settled_forward_ct"], run["last_forward_ct"] + 1)))
                for record in injections:
                    self.assertEqual((record["rank"], record["late_forwards"]), (0, 0))
                    self.assertEqual(record["target_forward_ct"], run["base_forward_ct"] + record["index"] * run["period"])
                    sizes = e1b_plan.chunk_split(NEW_TOKENS, spec.chunk_tokens)
                    self.assertEqual(record["chunks"], [
                        [record["target_forward_ct"] + index, record["cached_tokens"] + sum(sizes[:index]), size]
                        for index, size in enumerate(sizes)])
                    self.assertEqual({rows[0][forward]["decodes"] for forward, _, _ in record["chunks"]},
                                     {DECODES if spec.batching == "mixed" else 0})
                if run["kind"] == "warmup":
                    self.assertIsNone(run["trace_first_forward_ct"])
                    self.assertFalse(any(record["traced"] for record in injections))
                    continue
                window = next(window for window in windows_seen if window["run"] == run["name"])
                traced = injections[-1]
                self.assertEqual([record["traced"] for record in injections], [False, True])
                self.assertEqual((window["injection"], window["rid"], window["ranks"], window["trace_files"]),
                                 (1, traced["rid"], 2, 2))
                self.assertEqual((run["trace_first_forward_ct"], run["trace_last_forward_ct"]),
                                 (window["first_forward_ct"], window["last_forward_ct"]))
                self.assertEqual(window["first_forward_ct"],
                                 traced["target_forward_ct"] - PACING["trace_lead_iterations"])
                self.assertEqual(window["last_forward_ct"], traced["chunks"][-1][0] + PACING["trace_tail_iterations"])
                self.assertEqual(traced["chunks_traced"], len(traced["chunks"]))
                # The trace is written before the tail.
                self.assertGreaterEqual(run["last_forward_ct"], window["last_forward_ct"] + 1 + PACING["tail_iterations"])
            # The fake's traces do not split (no attention-DP rank in their names): an error row each, kept.
            costs = read_records(engine_dir / windows.TRACE_COSTS_FILE)
            self.assertEqual([row["profile_id"] for row in costs], [window["profile_id"] for window in windows_seen])
            self.assertTrue(all("error" in row for row in costs))
            for window in windows_seen:
                self.assertTrue(windows.has_traces(engine_dir, window))
        steps = e2_run.read_steps(campaign_dir)
        self.assertEqual(len(steps), 8)
        self.assertTrue(all(step["status"] == "finished" for step in steps))
        for name in ("e1b.yaml", "engine.yaml", "checkout.txt", "plan.json"):
            self.assertTrue((campaign_dir / name).exists(), name)
        self.assertFalse((campaign_dir / "failures.jsonl").exists())
        # A rerun finds every run finished and starts no engine.
        starts = len(self.fake_launcher.fakes)
        self.assertEqual(self.run_campaign()["finished"], 8)
        self.assertEqual(len(self.fake_launcher.fakes), starts)

        # The summary, end to end (the fake's intervals jitter: identities only).
        summary = summarize.summarize_campaign(campaign_dir)
        self.assertEqual(summary.problems, [])
        self.assertEqual(len(summary.runs), 8)
        self.assertEqual(len(summary.injections), 8 * 2)
        self.assertEqual(sum(injection.traced for injection in summary.injections), 8)
        self.assertEqual(len(summary.cells), 8)
        self.assertEqual(summary.barrier, [])
        self.assertEqual(summary.windows["counts"], {"windows": 8, "failed": 8})
        for injection in summary.injections:
            row = injection.row
            self.assertEqual(row["n_chunks"], len(e1b_plan.chunk_split(NEW_TOKENS, row["c"])))
            # Replica 1 decodes in every chunk forward; replica 0 too if mixed.
            self.assertAlmostEqual(row["ttft_ms"] - row["delta_launch_active_ms"], row["n_chunks"] * row["T_dec_other_ms"]
                                   + row["W_other_ms"] - row["delta_launch_other_ms"], places=6)
            # The gaps that end in the forward before the chunks, in each of them, and in the next one.
            self.assertEqual(row["tbt_other_n"], row["n_chunks"] + 2)
            if row["batching"] == "mixed":
                self.assertAlmostEqual(row["ttft_ms"], row["n_chunks"] * row["T_dec_active_ms"] + row["W_active_ms"],
                                       places=6)
                self.assertEqual(row["tbt_active_n"], row["n_chunks"] + 2)
            else:
                self.assertAlmostEqual(row["ttft_ms"], row["W_active_ms"], places=6)
                self.assertEqual(row["tbt_active_n"], 2)   # the active replica's decodes wait out the prefill
        for cell in summary.cells:
            self.assertEqual((cell.row["injections"], len(cell.traced), cell.row["trace_points"]), (1, 1, 0))
            self.assertIsNone(cell.row["trace_overhead"])   # no split: the fake's windows fail
        for run_t in summary.t_decs.values():
            self.assertEqual(len(run_t), 2)
            self.assertTrue(all(t_dec["T_dec_baseline_n"] >= PACING["baseline_iterations"] - 2 for t_dec in run_t))
        self.assertEqual({(group, target) for group, target in summary.fits},
                         {(("T-D2", batching, DECODES), target) for batching in ("mixed", "separate")
                          for target in ("active", "other")})
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            summarize.main([str(campaign_dir)])
        text = output.getvalue()
        self.assertEqual(text, (campaign_dir / "summary.txt").read_text())
        for name in ("chunks.csv", "injections.csv", "cells.csv", "barrier.csv", "fits.csv"):
            self.assertTrue((campaign_dir / name).exists(), name)
        n_chunks = 2 * 2 * (5 + 2)   # 2 batchings x 2 K x the chunks of c = 4 and 16, one untraced injection each
        self.assertIn("8 of 8 planned measured runs summarized, 4 engines", text)
        self.assertIn(f"(n = {n_chunks} chunk forwards, {2 * n_chunks} (forward, rank) points, 8 injections)", text)
        self.assertIn("trace windows: 8, reduced 0, failed 8 (traces kept), not reduced 0", text)
        self.assertIn("8 x AttributeError", text)
        self.assertNotIn("failures", text)
        self.assertNotIn("not measured:", text)


class E1bAlignedRunTest(unittest.TestCase):
    def test_aligned_prefills(self):
        config = copy.deepcopy(CONFIG)
        config["active_rank"] = 1
        config["campaigns"]["test"].update(layouts=["T-D4"], batching=["mixed"], chunk_tokens=[5], cached_tokens=[100],
                                           aligned_prefills=[1, 2, 4, 8])
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            (directory / "gates").mkdir()
            (directory / "e1b.yaml").write_text(yaml.safe_dump(config))
            campaign_plan = e1b_plan.plan(config, "test")
            launcher = FakeLauncher(campaign_plan, directory / "gates")
            outcome = e1b_run.run_campaign("test", directory / "e1b.yaml", directory / "results", launcher.launcher(), NODE)
            self.assertEqual(outcome, {"finished": 3, "total": 3, "not_finished": []})   # m = 8 > 4 replicas: no run
            self.assertEqual(len(launcher.fakes), 1)
            engine_dir = directory / "results" / "test" / f"{campaign_plan.engines[0].name}-1"
            records = read_records(engine_dir / e1b_run.RECORDS_FILE)
            expected_ranks = {1: [1], 2: [1, 2], 4: [1, 2, 3, 0]}
            runs = [record for record in records if record["record"] == "run"]
            self.assertEqual([run["aligned_prefills"] for run in runs], [4, 1, 2, 4])
            for run in runs:
                m = run["aligned_prefills"]
                self.assertEqual(run["active_ranks"], expected_ranks[m])
                injections = [record for record in records if record["record"] == "injection"
                              and record["run"] == run["name"]]
                self.assertEqual([(record["index"], record["rank"]) for record in injections],
                                 [(index, rank) for index in range(run["events"]) for rank in expected_ranks[m]])
                for record in injections:   # the m prefills run chunk by chunk on the same forwards
                    self.assertEqual([chunk[0] for chunk in record["chunks"]],
                                     [run["base_forward_ct"] + record["index"] * run["period"] + j for j in range(4)])
                if run["kind"] != "warmup":
                    window = next(record for record in records if record["record"] == "profile_window"
                                  and record["run"] == run["name"])
                    traced = [record for record in injections if record["traced"]]
                    self.assertEqual([record["index"] for record in traced], [window["injection"]] * m)
                    self.assertEqual(window["rid"], traced[0]["rid"])
                    self.assertTrue(all(record["chunks_traced"] == 4 for record in traced))
            # The fake's traces do not split: the step log's columns alone, and the other tables over m = 1.
            summary = summarize.summarize_campaign(directory / "results" / "test")
            self.assertEqual(summary.problems, [])
            self.assertEqual([(cell["m"], cell["iterations"], cell["prefills"], cell["traced_forwards"])
                              for cell in summary.moe_cells], [(0, 3, 0, 0), (1, 4, 1, 0), (2, 4, 2, 0), (4, 4, 4, 0)])
            self.assertEqual({injection.row["run"] for injection in summary.injections}, {"P20-K100-B2-Kd50"})
            self.assertIn("over the m = 1 runs only", summarize.describe(summary))


class E1bWindowsTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.run_dir = Path(directory.name) / "engine-1"
        kernels = test_traces.window_kernels()
        for profile_id, ranks in (("whole", (0, 1)), ("half", (0,))):
            trace_dir = self.run_dir / engine.TRACES_SUBDIR / profile_id
            trace_dir.mkdir(parents=True)
            for rank in ranks:
                test_traces.write_trace(trace_dir / f"{profile_id}-TP-{rank}-DP-{rank}-EP-{rank}.trace.json.gz",
                                        kernels[rank])
        write_jsonl(self.run_dir / windows.RECORDS_FILE, [
            {"record": "profile_window", "run": run, "profile_id": profile_id, "ranks": 2, "first_forward_ct": 7,
             "last_forward_ct": 8} for run, profile_id in (("a", "whole"), ("b", "half"), ("c", "gone"))])

    def test_reduce_windows(self):
        self.assertEqual(windows.reduce_windows(self.run_dir, test_traces.MOE_LAYERS, False, only_with_traces=True),
                         {"reduced": 1, "failed": 1})
        rows = windows.read_jsonl(self.run_dir / windows.TRACE_COSTS_FILE)
        self.assertEqual([(row["profile_id"], row.get("forward_ct")) for row in rows],
                         [("whole", 7), ("whole", 8), ("half", None)])
        kernel_classes = traces.load_kernel_classes(windows.KERNEL_CLASSES_PATH)
        split = {rank: traces.split_iterations(kernels, [7, 8], kernel_classes, test_traces.MOE_LAYERS)
                 for rank, kernels in test_traces.window_kernels().items()}
        for row in rows[:2]:
            expected = traces.iteration_costs({rank: split[rank][row["forward_ct"]] for rank in (0, 1)})
            self.assertEqual({key: value for key, value in row.items() if key not in ("profile_id", "forward_ct")},
                             json.loads(json.dumps(expected)))
        self.assertIn("traces of replicas [0]", rows[2]["error"])
        # The reduced window's traces are deleted, the failed one's kept; "gone" has none and is left.
        self.assertFalse((self.run_dir / engine.TRACES_SUBDIR / "whole").exists())
        self.assertTrue(windows.has_traces(self.run_dir, {"profile_id": "half"}))
        self.assertEqual(windows.reduce_windows(self.run_dir, test_traces.MOE_LAYERS, False, only_with_traces=True),
                         {"reduced": 0, "failed": 0})
        # Without only_with_traces (the driver's), a window without traces gets its error row.
        self.assertEqual(windows.reduce_windows(self.run_dir, test_traces.MOE_LAYERS, False),
                         {"reduced": 0, "failed": 1})


# ----------------------------------------------------------------------------------------------- the summary


TRUE = {"a": 2.0, "gamma": 0.04, "delta": 2e-6, "eta": 1e-6}   # Δ per chunk on every rank: ms, ms/token, ...
T_DEC, AFTER_EVENT_MS, HOST_MS = 20.0, 3.0, 2.0   # a forward's interval, and the part of it without GPU work
OVERHEAD = 1.1          # the profiler's: every traced forward's interval scaled by this
TRACE_WRITE_MS = 500.0  # the forward after a window
BUCKET = 64             # the prefill graph's capture sizes: the chunk forward's rows padded to a multiple
OWN, WAIT, MOE, TRANSFER = 10.0, 0.4, 0.5, 0.1   # a decode-only forward's trace components, every rank
ROUTER_SHARE, EXPERTS_SHARE = 0.25, 0.625   # of the MoE phase, the rest the copy, the norm and the gaps
GRAPH = 1.5             # a decode rank's own work in a chunk forward over its decode-only one
SYNTH_DECODES = 4       # B_r: 2 per GPU at attention TP 2
SYNTH = {"layouts": ["T-D4"], "batching": ["mixed"], "chunk_tokens": [64, 512], "new_tokens": [1000],
         "cached_tokens": [0, 32768], "injections_per_run": 3}
EAGER_TOKENS = 480       # with eager=True, a chunk above this has no graph: every rank launches it slowly, each in its
LAUNCH_MS = [30.0, 25.0, 24.0, 26.0]   # own time, below the forward's (42 ms at least)
FAILED_WINDOW = ("T-D4-mixed-c512-B4", "P1000-K0-B4-Kd50")   # its window's reduction failed
MISSING = ("T-D4-mixed-c64-B4", "P1000-K32768-B4-Kd50")       # failed, never measured


def true_delta(size: int, prefix: int) -> float:
    return TRUE["a"] + TRUE["gamma"] * size + TRUE["delta"] * size * (prefix + size / 2) + TRUE["eta"] * prefix


def z_extra(size: int, prefix: int) -> float:
    """The active rank's own work in a chunk forward over a decode-only one."""
    return 0.002 * size + 1e-6 * size * prefix + GRAPH


def expert(size: int) -> tuple[float, float]:
    """The chunk's MoE and transfer time over a decode-only forward's."""
    return 0.02 * size, 0.005 * size


def padded_rows(size: int) -> int:
    return math.ceil((size + SYNTH_DECODES) / BUCKET) * BUCKET


def rank_costs(own: float, wait: float, moe: float, transfer: float) -> dict:
    return {"worker_cost_ms": own, "gather_wait_ms": 0.75 * wait, "combine_wait_ms": 0.25 * wait, "moe_ms": moe,
            "router_ms": ROUTER_SHARE * moe, "experts_ms": EXPERTS_SHARE * moe, "simulated_routing_ms": 0.07,
            "pre_barrier_router_ms": 0.0,
            "transfer_ms": transfer, "kernel_group_ms": {}, "prefill_attention": {}}


class SyntheticLogs:
    """The step logs of 4 replicas of one engine start, forward by forward, in lockstep: their result times from the
    intervals; a decode-only forward replays the decode graph unpadded, a chunk forward the prefill graph, MAX_LEN, its
    rows padded to BUCKET."""
    RANKS = 4

    def __init__(self):
        self.forward_ct, self.result_ns = 0, 10 ** 12
        self.lines = [[] for _ in range(self.RANKS)]
        self.after_event = 0       # decode forwards left at T_DEC + AFTER_EVENT_MS
        self.clean = 0             # clean decode-only forwards (run_t_decs' definition) since the last reset
        self.excluded = range(0)   # a run's trace window and its settle: not clean
        self.scaled = range(0)     # the trace window: intervals x OVERHEAD

    def forward(self, interval_ms: float, decodes: list[int], chunks: dict[int, list[dict]], graph: str,
                local: list[int], padded: list[int], launch_ms: list[float] | None = None) -> int:
        """launch_ms: per rank, the part of the forward's time in its launch, before the result of the one before is
        processed: that result is so much later, and the forward's own interval so much shorter."""
        self.forward_ct += 1
        if self.forward_ct in self.scaled:
            interval_ms *= OVERHEAD
        self.result_ns += round(interval_ms * 1e6)
        for rank in range(self.RANKS):
            self.lines[rank].append({
                "record": "step", "rank": rank, "forward_ct": self.forward_ct, "launch_ns": self.result_ns - 10 ** 6,
                "result_ns": self.result_ns, "forward_mode": "MIXED" if chunks.get(rank) else "DECODE",
                "decodes": decodes[rank], "decode_kv_tokens": 0, "chunks": chunks.get(rank, []), "graph_mode": graph,
                "padding_mode": "MAX_LEN", "local_tokens": local[rank], "padded_tokens": padded[rank]})
            self.lines[rank].append({"record": "device_time", "forward_ct": self.forward_ct,
                                     "gpu_ms": interval_ms - HOST_MS * (OVERHEAD if self.forward_ct in self.scaled else 1),
                                     "category": "decode"})
            if launch_ms:
                previous = self.lines[rank][-4]   # two records per forward
                assert previous["record"] == "step" and previous["forward_ct"] == self.forward_ct - 1
                previous["result_ns"] += round(launch_ms[rank] * 1e6)
        return self.forward_ct

    def decode(self, interval_ms: float | None = None) -> int:
        decodes = [SYNTH_DECODES] * self.RANKS
        after = self.after_event > 0
        self.after_event = max(self.after_event - 1, 0)
        if interval_ms is None:
            interval_ms = T_DEC + AFTER_EVENT_MS if after else T_DEC
        forward = self.forward(interval_ms, decodes, {}, "decode_graph", decodes, decodes)
        if not after and forward not in self.excluded:
            self.clean += 1
        return forward


def synthetic_run(logs: SyntheticLogs, config: dict, spec, run: e1b_plan.RunSpec, window_failed: bool,
                  eager: bool) -> tuple[list[dict], list[dict], int]:
    """One run's forwards on the logs and its records (run.py's), and its trace costs (windows.py's rows): every rank
    decodes SYNTH_DECODES; a chunk forward at T_DEC + true_delta on every rank, its chunk on the run's first
    aligned_prefills ranks. Returns the records, the cost rows and
    the run's count of clean decode-only forwards."""
    first_forward_ct, m = logs.forward_ct + 1, run.aligned_prefills
    admission = {rank: [{"rid": f"population-{rank}-{index}", "prefix_tokens": run.decode_context_tokens - 1,
                         "chunk_tokens": 1} for index in range(SYNTH_DECODES)] for rank in range(logs.RANKS)}
    logs.forward(T_DEC, [0] * logs.RANKS, admission, "eager", [SYNTH_DECODES] * logs.RANKS, [SYNTH_DECODES] * logs.RANKS)
    for _ in range(run.settle_iterations):
        logs.decode()
    settled = logs.forward_ct
    base = settled + run.baseline_iterations + 1
    traced = e1b_plan.traced(config, run)
    window = None
    if traced:
        index, first, last = e1b_plan.trace_window(config, run, base)
        logs.scaled = range(first, last + 1)
        logs.excluded = range(first, last + config["pacing"]["trace_settle_iterations"] + 1)
        window = {"record": "profile_window", "run": run.name, "injection": index, "rid": None,
                  "profile_id": f"{spec.name}-{run.name}", "trace_dir": "/nonexistent", "ranks": logs.RANKS,
                  "first_forward_ct": first, "last_forward_ct": last, "trace_files": logs.RANKS}
    logs.clean = 0
    events, chunk_forwards = [], {}
    for index in range(run.events):
        target = base + index * run.period
        while logs.forward_ct < target - 1:
            logs.decode()
        rids = [f"{run.name}-{index:08d}-{rank}" for rank in range(m)]
        chunks, prefix = [], run.cached_tokens
        for size in e1b_plan.chunk_split(run.new_tokens, spec.chunk_tokens):
            rows = padded_rows(size)
            forward = logs.forward(T_DEC + true_delta(size, prefix), [SYNTH_DECODES] * logs.RANKS,
                                   {rank: [{"rid": rids[rank], "prefix_tokens": prefix, "chunk_tokens": size}]
                                    for rank in range(m)}, "eager" if eager and size > EAGER_TOKENS else "prefill_graph",
                                   [size + SYNTH_DECODES] * m + [SYNTH_DECODES] * (logs.RANKS - m), [rows] * logs.RANKS,
                                   LAUNCH_MS if eager and size > EAGER_TOKENS else None)
            chunks.append([forward, prefix, size])
            chunk_forwards[forward] = (size, prefix)
            prefix += size
        logs.after_event = 2
        events += [{"record": "injection", "run": run.name, "index": index, "rank": rank, "rid": rids[rank],
                    "cached_tokens": run.cached_tokens, "new_tokens": run.new_tokens, "target_forward_ct": target,
                    "send_forward_ct": target - 6, "send_ns": 0, "response_ns": 0,
                    "meta_info": {"completion_tokens": 1, "num_retractions": 0}, "chunks": chunks,
                    "expected_chunks": True, "late_forwards": 0, "traced": traced and index == run.events - 1}
                   for rank in range(m)]
    if window:
        window["rid"] = events[-m]["rid"]
        for record in events[-m:]:
            record["chunks_traced"] = len(record["chunks"])
        while logs.forward_ct < window["last_forward_ct"]:
            logs.decode()
        logs.decode(TRACE_WRITE_MS)
    for _ in range(run.tail_iterations + 4):
        logs.decode()
    run_record = {"record": "run", **asdict(run), "chunk_tokens": spec.chunk_tokens, "batching": spec.batching,
                  "active_rank": 0, "ranks": logs.RANKS, "population": [SYNTH_DECODES, run.decode_context_tokens],
                  "base_forward_ct": base, "first_forward_ct": first_forward_ct, "settled_forward_ct": settled,
                  "last_forward_ct": logs.forward_ct,
                  "trace_first_forward_ct": window["first_forward_ct"] if window else None,
                  "trace_last_forward_ct": window["last_forward_ct"] if window else None, "step_ms_estimate": T_DEC,
                  "send_lead_iterations": 6, "late_events": 0, "start_ns": 0, "end_ns": 0}
    costs = []
    if window and window_failed:
        costs.append({"profile_id": window["profile_id"], "error": "AssertionError: traces of replicas [0, 1]"})
    elif window:
        for forward in range(window["first_forward_ct"], window["last_forward_ct"] + 1):
            if forward in chunk_forwards:
                size, prefix = chunk_forwards[forward]
                extra, (moe, transfer) = z_extra(size, prefix), expert(size)
                ranks = [rank_costs(OWN + extra, WAIT, MOE + moe, TRANSFER + transfer)] * m + [
                    rank_costs(OWN + GRAPH, WAIT + extra - GRAPH, MOE + moe, TRANSFER + transfer)] * (logs.RANKS - m)
            else:
                ranks = [rank_costs(OWN, WAIT, MOE, TRANSFER)] * logs.RANKS
            costs.append({"profile_id": window["profile_id"], "forward_ct": forward, "transfer_ms": 0, "moe_ms": 0,
                          "layer_barrier_ms": 0, "ranks": ranks})
    logs.excluded = logs.scaled = range(0)
    return [*events, *([window] if window else []), run_record], costs, logs.clean


def write_synthetic_campaign(results_dir: Path, grid: dict = SYNTH,
                             eager: bool = False) -> tuple[Path, dict[tuple[str, str], int]]:
    """A campaign "synth" of the grid as run.py writes it, every run synthetic (synthetic_run): FAILED_WINDOW's window
    did not reduce, MISSING failed. eager: see EAGER_TOKENS. Returns its directory and each measured run's count of clean
    decode-only forwards."""
    config = {**CONFIG, "population": {"decodes_per_gpu": 2, "context_tokens": DECODE_CONTEXT},
              "campaigns": {"synth": grid}}
    campaign_plan = e1b_plan.plan(config, "synth")
    campaign_dir = results_dir / "synth"
    campaign_dir.mkdir(parents=True)
    (campaign_dir / "e1b.yaml").write_text(yaml.safe_dump(config))
    (campaign_dir / "checkout.txt").write_text("synthetic\n")
    (campaign_dir / "engine.yaml").write_text(yaml.safe_dump({"moe_layers": 2}))
    clean, steps = {}, []
    for spec in campaign_plan.engines:
        engine_dir = campaign_dir / f"{spec.name}-1"
        logs, records, costs = SyntheticLogs(), [{"record": "engine", **asdict(spec), "load_flags": spec.load_flags(),
                                                  "active_rank": 0, "kv_need_tokens": 0}], []
        for run in campaign_plan.runs[spec.name]:
            if (spec.name, run.name) == MISSING:
                steps.append({"engine": spec.name, "run": run.name, "status": "failed", "engine_dir": str(engine_dir)})
                continue
            run_records, run_costs, clean[(spec.name, run.name)] = synthetic_run(
                logs, campaign_plan.config, spec, run, (spec.name, run.name) == FAILED_WINDOW, eager)
            records += run_records
            costs += run_costs
            if not run.warmup:
                steps.append({"engine": spec.name, "run": run.name, "status": "finished",
                              "engine_dir": str(engine_dir)})
        write_jsonl(engine_dir / windows.RECORDS_FILE, records)
        write_jsonl(engine_dir / windows.TRACE_COSTS_FILE, costs)
        for rank, lines in enumerate(logs.lines):
            write_jsonl(engine_dir / "plugin_logs" / "steplog" / f"rank{rank}.jsonl",
                        [{"record": "hooks", "rank": rank, "targets": []}, *lines])
    write_jsonl(campaign_dir / "steps.jsonl", steps)
    write_jsonl(campaign_dir / "failures.jsonl", [
        {"engine": MISSING[0], "attempt": 1, "engine_dir": str(campaign_dir / f"{MISSING[0]}-1"), "status": "failed",
         "run": MISSING[1], "traceback": "Traceback\nAssertionError: step log: no forward 812 after 600 s",
         "server_log": ["torch.OutOfMemoryError: CUDA out of memory"], "time": 0}])
    return campaign_dir, clean


class E1bSummarizeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.campaign_dir, cls.clean = write_synthetic_campaign(Path(cls.directory.name))
        cls.summary = summarize.summarize_campaign(cls.campaign_dir)
        cls.text = summarize.write_outputs(cls.summary)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def assertClose(self, actual: float, expected: float, rel: float = 1e-4, msg=None):
        self.assertLessEqual(abs(actual - expected), rel * abs(expected) + 1e-9, msg or (actual, expected))

    def cell(self, chunk_tokens: int, cached: int) -> summarize.Cell:
        return next(cell for cell in self.summary.cells if (cell.row["c"], cell.row["K"]) == (chunk_tokens, cached))

    def test_t_dec_leaves_out_the_trace_window(self):
        self.assertEqual(self.summary.problems, [])
        self.assertEqual(len(self.summary.runs), 3)
        for run in self.summary.runs:
            run_t = self.summary.t_decs[(run["engine_dir"], run["name"])]
            self.assertEqual(len(run_t), 4)
            for t_dec in run_t:   # the window's x OVERHEAD and the trace's write are not in it
                self.assertClose(t_dec["T_dec_ms"], T_DEC, 1e-9)
                self.assertClose(t_dec["T_dec_gpu_ms"], T_DEC - HOST_MS, 1e-9)
                self.assertEqual(t_dec["T_dec_n"], self.clean[(run["engine"], run["name"])], run["name"])
                self.assertEqual(t_dec["T_dec_baseline_n"], run["baseline_iterations"])

    def test_propagation(self):
        for chunk_tokens, cached in ((64, 0), (512, 0), (512, 32768)):
            cell = self.cell(chunk_tokens, cached)
            row = cell.row
            sizes = e1b_plan.chunk_split(1000, chunk_tokens)
            deltas, prefix = [], cached
            for size in sizes:
                deltas.append(true_delta(size, prefix))
                prefix += size
            self.assertEqual((row["injections"], len(cell.traced), row["chunk_forwards"]), (2, 1, 2 * len(sizes)))
            for injection in cell.injections:
                for chunk, delta in zip(injection.chunks, deltas):
                    self.assertClose(chunk["delta_active_ms"], delta)
                    self.assertClose(chunk["delta_other_ms"], delta)
                    self.assertClose(chunk["pad_share"], 1 - (chunk["c_j"] + 4 * SYNTH_DECODES)
                                     / (4 * padded_rows(chunk["c_j"])))
                self.assertClose(injection.row["W_other_ms"], sum(deltas))
                self.assertClose(injection.row["ttft_ms"], len(sizes) * T_DEC + sum(deltas))
                # Each other rank's gaps: the forward's before, every chunk forward's interval, then the next forward's.
                expected = [T_DEC] + [T_DEC + delta for delta in deltas] + [T_DEC + AFTER_EVENT_MS]
                self.assertEqual(len(injection.gaps_other), 3 * len(expected))
                for gap, value in zip(injection.gaps_other, expected * 3):
                    self.assertClose(gap, value)
            self.assertClose(row["delta_other_median_ms"], sorted(deltas)[len(deltas) // 2] if len(deltas) % 2
                             else (sorted(deltas)[len(deltas) // 2 - 1] + sorted(deltas)[len(deltas) // 2]) / 2)
            self.assertClose(row["other_over_active"], 1.0)
            self.assertClose(row["W_other_over_T_dec"], sum(deltas) / T_DEC)
            self.assertClose(row["T_dec_other_ms"], T_DEC, 1e-9)
            self.assertEqual(row["other_graph_modes"], f"prefill:{3 * 2 * len(sizes)}")
            self.assertEqual(row["active_graph_modes"], f"prefill:{2 * len(sizes)}")
            self.assertEqual(row["pad_share_decode"], 0.0)
            gaps_over = sum(T_DEC + delta > 5 * T_DEC for delta in deltas) * 3 * 2
            self.assertEqual(row["gaps_over_S_gap_other"], gaps_over)
            # The traced injection's Δ, against the window's decode-only forwards: x OVERHEAD (none without a split).
            if (chunk_tokens, cached) == (512, 0):
                self.assertIsNone(row["trace_overhead"])
            else:
                self.assertClose(row["trace_overhead"], OVERHEAD)

    def test_barrier_split(self):
        self.assertEqual(self.summary.windows["counts"], {"windows": 3, "reduced": 2, "failed": 1})
        failed = self.cell(512, 0)
        self.assertEqual((failed.row["trace_points"], failed.row["trace_wait_ms"]), (0, None))
        for chunk_tokens, cached in ((64, 0), (512, 32768)):
            cell = self.cell(chunk_tokens, cached)
            sizes = e1b_plan.chunk_split(1000, chunk_tokens)
            self.assertEqual(cell.row["trace_points"], 3 * len(sizes))
            self.assertEqual(cell.row["trace_forwards"], len(sizes))
            prefix = cached
            points = iter(cell.barrier)
            for size in sizes:
                extra, (moe, transfer) = z_extra(size, prefix), expert(size)
                share = 1 - (size + 4 * SYNTH_DECODES) / (4 * padded_rows(size))
                for _ in range(3):
                    point = next(points)
                    self.assertEqual((point["c_j"], point["K_j"], point["graph_mode"]), (size, prefix, "prefill_graph"))
                    # The window's lead forwards but its first, which lacks the LM head before it.
                    self.assertEqual(point["baseline_n"], PACING["trace_lead_iterations"] - 1)
                    self.assertClose(point["wait_ms"], extra - GRAPH)
                    self.assertClose(point["graph_ms"], GRAPH)
                    # Capped at c = 64 (share 0.84 of 2.2 ms > Δ 1.6 ms; its last chunk, 40), not at 512 or 488.
                    bound = share * (MOE + moe + TRANSFER + transfer)
                    self.assertEqual(bound > moe + transfer, size < 488)
                    self.assertClose(point["padding_ms"], min(bound, moe + transfer))
                    self.assertClose(point["expert_ms"], moe + transfer - point["padding_ms"])
                    self.assertClose(point["delta_traced_ms"], OVERHEAD * true_delta(size, prefix))
                    self.assertClose(point["other_ms"], OVERHEAD * true_delta(size, prefix) - extra - moe - transfer)
                    self.assertClose(point["own_active_ms"], OWN + extra)
                    self.assertClose(point["delta_own_active_ms"], extra)
                    self.assertClose(point["imbalance"], (OWN + extra) / ((OWN + extra + 3 * (OWN + GRAPH)) / 4))
                prefix += size
            # Per cell, the medians over the points.
            self.assertClose(cell.row["trace_graph_ms"], GRAPH)
            self.assertClose(cell.row["trace_graph_share"], GRAPH / cell.row["trace_delta_traced_ms"])

    def test_fits_recover_the_cost_model(self):
        for target in ("active", "other"):
            fit = self.summary.fits[(("T-D4", "mixed", SYNTH_DECODES), target)]
            self.assertIn("coefficients", fit, (target, fit))
            for name in summarize.COST_TERMS:
                self.assertClose(fit["coefficients"][name], TRUE[name], 1e-3, (target, name))
            # c = 64: K = 0's 16 chunk indices (K = 32768's run is MISSING); c = 512: 2 indices x 2 K.
            self.assertEqual(fit["points"], 16 + 2 * 2)
        rows = {row["target"]: row for row in summarize.fit_rows(self.summary.fits)}
        self.assertClose(rows["other"]["gamma_us_per_token"], 40.0, 1e-3)

    def test_summary_text_and_csvs(self):
        text = self.text
        self.assertIn("E1b synth (checkout synthetic): 3 of 4 planned measured runs summarized, 2 engines", text)
        n_chunks = 2 * (16 + 2 + 2)   # 2 untraced injections: c = 64 at K = 0, c = 512 at both K
        self.assertIn(f"(n = {n_chunks} chunk forwards, {4 * n_chunks} (forward, rank) points, 6 injections)", text)
        self.assertIn(f"(n = {3 * (16 + 2)} (forward, rank) points, {16 + 2} chunk forwards, 2 windows)", text)
        self.assertIn("trace windows: 3, reduced 2, failed 1 (traces kept), not reduced 0 (no traces)\n"
                      "  1 x AssertionError: traces of replicas [0, 1]", text)
        self.assertIn("not measured: T-D4-mixed-c64-B4 P1000-K32768-B4-Kd50", text)
        self.assertIn("T-D4 mixed B4 Δ_other, GPU time: 20 points, R² 1.0000", text)
        # chunks.csv: every injection's chunk forwards, the traced ones' too (20: the failed window's run included).
        for name, count in (("chunks.csv", 4 * (n_chunks + 20)), ("injections.csv", 9), ("cells.csv", 3),
                            ("barrier.csv", 3 * 18), ("fits.csv", 2)):
            lines = (self.campaign_dir / name).read_text().splitlines()
            self.assertEqual(len(lines), count + 1, name)


class E1bEagerLaunchTest(unittest.TestCase):
    """Chunks that run eagerly: every rank's launch of one is in its forward before (LAUNCH_MS), and the chunk's own cost is
    unchanged, so every metric must come out as without it."""
    GRID = {**SYNTH, "chunk_tokens": [64, 512, 1024]}   # 1,000 tokens: 16 graph chunks, 2 eager ones, a single eager one

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.campaign_dir, _ = write_synthetic_campaign(Path(cls.directory.name), cls.GRID, eager=True)
        cls.summary = summarize.summarize_campaign(cls.campaign_dir)
        cls.text = summarize.write_outputs(cls.summary)
        # The same without the device timer's GPU times.
        cls.wall_dir = Path(cls.directory.name) / "wall" / "synth"
        shutil.copytree(cls.campaign_dir, cls.wall_dir)
        for path in cls.wall_dir.glob("*/plugin_logs/steplog/rank*.jsonl"):
            write_jsonl(path, [record for record in read_records(path) if record["record"] != "device_time"])
        cls.wall = summarize.summarize_campaign(cls.wall_dir)
        cls.wall_text = summarize.write_outputs(cls.wall)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    assertClose = E1bSummarizeTest.assertClose

    @staticmethod
    def deltas(row: dict) -> list[float]:
        sizes = e1b_plan.chunk_split(1000, row["c"])
        return [true_delta(size, row["K"] + sum(sizes[:index])) for index, size in enumerate(sizes)]

    def test_wall_time_counts_the_first_launch(self):
        for summary in (self.summary, self.wall):
            self.assertEqual(summary.problems, [])
            self.assertEqual(len(summary.cells), 5)
            for cell in summary.cells:
                row, deltas = cell.row, self.deltas(cell.row)
                eager = row["c"] > EAGER_TOKENS
                launches = LAUNCH_MS if eager else [0.0] * 4
                others = sum(launches[1:]) / 3
                self.assertClose(row["delta_launch_active_ms"], launches[0])
                self.assertClose(row["delta_launch_other_ms"], others)
                self.assertClose(row["W_active_ms"], sum(deltas))
                self.assertClose(row["W_other_ms"], sum(deltas))
                self.assertClose(row["ttft_ms_p50"], len(deltas) * T_DEC + sum(deltas))
                # The longest iteration as the decodes wait it: each holds the next launch, the last none.
                waits = [[launches[rank]] + [delta + (launches[rank] if index + 1 < len(deltas) else 0.0) - launches[rank]
                                             for index, delta in enumerate(deltas)] for rank in range(4)]
                self.assertClose(row["delta_active_max_ms"], max(waits[0]))
                self.assertClose(row["delta_other_max_ms"], max(max(wait) for wait in waits[1:]))
                for injection in cell.injections:
                    expected = [T_DEC + added for wait in waits[1:] for added in [*wait, AFTER_EVENT_MS]]
                    self.assertEqual(len(injection.gaps_other), len(expected))
                    for gap, value in zip(injection.gaps_other, expected):
                        self.assertClose(gap, value)

    def test_a_chunks_own_time_is_its_gpu_time(self):
        for cell in self.summary.cells:
            row, deltas = cell.row, self.deltas(cell.row)
            self.assertEqual(row["clock"], "GPU time")
            for injection in cell.injections:
                for chunk, delta in zip(injection.chunks, deltas):
                    self.assertClose(chunk["delta_active_gpu_ms"], delta)
                    self.assertClose(chunk["delta_other_gpu_ms"], delta)
            self.assertClose(row["delta_active_median_ms"], statistics.median(deltas))
            self.assertClose(row["other_over_active"], 1.0)
            if row["trace_points"]:
                self.assertClose(row["trace_overhead"], OVERHEAD)
        for target in ("active", "other"):
            fit = self.summary.fits[("T-D4", "mixed", SYNTH_DECODES), target]
            for name in summarize.COST_TERMS:
                self.assertClose(fit["coefficients"][name], TRUE[name], 1e-3, (target, name))
        self.assertEqual(len(self.summary.barrier), 3 * (16 + 2 + 1 + 1))
        for point in self.summary.barrier:
            delta, (moe, transfer) = true_delta(point["c_j"], point["K_j"]), expert(point["c_j"])
            self.assertEqual(point["clock"], "GPU time")
            self.assertClose(point["delta_traced_ms"], OVERHEAD * delta)
            self.assertClose(point["other_ms"], OVERHEAD * delta - z_extra(point["c_j"], point["K_j"]) - moe - transfer)
        self.assertNotIn("no GPU times", self.text)

    def test_the_moe_table(self):
        for cell in self.summary.moe_cells:
            if cell["m"]:
                deltas = self.deltas(cell)
                full = [delta for delta, size in zip(deltas, e1b_plan.chunk_split(1000, cell["c"]))
                        if size == min(cell["c"], 1000)]
                self.assertClose(cell["iteration_ms"], T_DEC + statistics.median(full))
                self.assertEqual(cell["iteration_clock"], "GPU time")
                self.assertClose(cell["e2e_ms_p50"], len(deltas) * T_DEC + sum(deltas))
        for row in self.summary.moe_samples.forwards:
            if row["m"]:
                size = e1b_plan.chunk_split(1000, row["c"])[0]
                self.assertClose(row["forward_traced_ms"], OVERHEAD * (T_DEC + true_delta(size, row["K_j"])))
        for cell in self.wall.moe_cells:   # the sum holds without GPU times
            if cell["m"]:
                self.assertEqual(cell["iteration_clock"], "wall time")
                self.assertClose(cell["e2e_ms_p50"], len(self.deltas(cell)) * T_DEC + sum(self.deltas(cell)))

    def test_without_gpu_times_the_summary_says_so(self):
        self.assertTrue(all(cell.row["clock"] == "wall time" for cell in self.wall.cells))
        self.assertIn("no GPU times in the step log for 5 cells", self.wall_text)
        self.assertIn("iter: no GPU times for ", self.wall_text)
        self.assertIn("Δ_other, wall time: ", self.wall_text)
        self.assertIn("Δ_traced in GPU time or, without it, wall time", self.wall_text)
        for point in self.wall.barrier:   # a single eager chunk: its interval without its launch, against a clean baseline
            if point["c"] == 1024:
                self.assertClose(point["delta_traced_ms"], OVERHEAD * true_delta(point["c_j"], point["K_j"])
                                 - LAUNCH_MS[point["rank"]])
        single = next(cell.row for cell in self.wall.cells if (cell.row["c"], cell.row["K"]) == (1024, 0))
        delta = self.deltas(single)[0]   # what the note warns of: each rank's launch is missing from its chunk's interval
        self.assertClose(single["other_over_active"], (delta - sum(LAUNCH_MS[1:]) / 3) / (delta - LAUNCH_MS[0]))


class E1bMoePhaseTest(unittest.TestCase):
    GRID = {**SYNTH, "chunk_tokens": [64, 256], "new_tokens": [1000], "cached_tokens": [4096], "aligned_prefills": [1, 2, 4]}

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.campaign_dir, _ = write_synthetic_campaign(Path(cls.directory.name), cls.GRID)
        cls.summary = summarize.summarize_campaign(cls.campaign_dir)
        cls.text = summarize.write_outputs(cls.summary)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_cells(self):
        self.assertEqual(self.summary.problems, [])
        cells = {(cell["c"], cell["m"]): cell for cell in self.summary.moe_cells}
        self.assertEqual(list(cells), [(None, 0), *[(c, m) for c in (64, 256) for m in (1, 2, 4)]])
        lead = PACING["trace_lead_iterations"] - 1   # the window's first forward left out
        decode = cells[(None, 0)]
        self.assertEqual((decode["traced_forwards"], decode["iterations"], decode["prefills"]), (6 * lead, 6, 0))
        self.assertAlmostEqual(decode["router_ms"], ROUTER_SHARE * MOE)
        self.assertAlmostEqual(decode["pre_barrier_decode_ms"], OWN)
        self.assertIsNone(decode["pre_barrier_prefill_ms"])
        self.assertAlmostEqual(decode["iteration_ms"], T_DEC, places=5)
        for (size, m), cell in cells.items():
            if m == 0:
                continue
            full = 1000 // size   # the last chunk of 1,000 tokens is partial: not the cell's c
            prefixes = [4096 + size * index for index in range(full)]
            self.assertEqual((cell["traced_forwards"], cell["iterations"], cell["prefills"]), (full, 2 * full, 2 * m))
            # The real rows grow with m; the gathered ones, padded to the largest replica's, do not.
            self.assertEqual((cell["rows"], cell["gathered_rows"], cell["padding_mode"]),
                             (m * size + 4 * SYNTH_DECODES, 4 * padded_rows(size), "MAX_LEN"))
            moe = MOE + expert(size)[0]
            self.assertAlmostEqual(cell["moe_ms"], (1 - ROUTER_SHARE) * moe)   # without the router
            self.assertAlmostEqual(cell["moe_phase_ms"], moe)
            self.assertAlmostEqual(cell["router_ms"], ROUTER_SHARE * moe)
            self.assertAlmostEqual(cell["experts_ms"], EXPERTS_SHARE * moe)
            self.assertAlmostEqual(cell["transfer_ms"], TRANSFER + expert(size)[1])
            middle = (z_extra(size, prefixes[(full - 1) // 2]) + z_extra(size, prefixes[full // 2])) / 2
            self.assertAlmostEqual(cell["pre_barrier_prefill_ms"], OWN + middle)
            if m == 4:
                self.assertIsNone(cell["pre_barrier_decode_ms"])   # every replica prefills
            else:
                self.assertAlmostEqual(cell["pre_barrier_decode_ms"], OWN + GRAPH)
            middle = (true_delta(size, prefixes[(full - 1) // 2]) + true_delta(size, prefixes[full // 2])) / 2
            self.assertAlmostEqual(cell["iteration_ms"], T_DEC + middle, places=4)   # untraced: no OVERHEAD
            e2e, prefix = 0.0, 4096
            for chunk in e1b_plan.chunk_split(1000, size):
                e2e += T_DEC + true_delta(chunk, prefix)
                prefix += chunk
            for key in ("mean", "p50", "p75", "p99"):
                self.assertAlmostEqual(cell[f"e2e_ms_{key}"], e2e, places=3)

    def test_the_other_tables_are_over_one_prefilling_replica(self):
        self.assertEqual(len(self.summary.cells), 2)
        self.assertTrue(all(cell.row["injections"] == 2 for cell in self.summary.cells))
        self.assertTrue(all("-m" not in row["run"] for row in self.summary.barrier))
        self.assertEqual(self.summary.windows["counts"], {"windows": 6, "reduced": 6})
        self.assertIn("6 of 6 planned measured runs summarized", self.text)

    def test_text_and_csvs(self):
        self.assertIn("the router is after the barrier: router kernels before a gather in 0 of ", self.text)
        self.assertNotIn("pre_pf-r", self.text)
        self.assertNotIn("no router split", self.text)
        self.assertIn("the gate's matrix product and the top-k ran in every layer of 66 of 66 traced forwards", self.text)
        self.assertIn("overwrites their choice: 0.07 ms per forward", self.text)
        for name, count in (("moe.csv", 7), ("moe_forwards.csv", 3 * (15 + 3) + 12)):
            self.assertEqual(len((self.campaign_dir / name).read_text().splitlines()), count + 1, name)

    def test_a_router_before_the_barrier_is_reported_apart(self):
        samples = moe_phase.Samples([{**row} for row in self.summary.moe_samples.forwards])
        for row in samples.forwards:
            row |= {"router_before_gather": True, "pre_barrier_prefill_no_router_ms": 5.0,
                    "pre_barrier_decode_no_router_ms": 4.0}
        cells = moe_phase.cell_rows(samples, [])
        text = "\n".join(moe_phase.describe(samples, cells, summarize.e1_summary.table))
        self.assertIn("NOT all after the barrier", text)
        self.assertIn("pre_pf-r", text)
        self.assertTrue(all(cell["pre_barrier_prefill_no_router_ms"] == 5.0 for cell in cells))

    def test_rows_reduced_before_the_split(self):
        run = {"name": "old", "chunk_tokens": 64, "new_tokens": 64}
        costs = {key: value for key, value in rank_costs(10.0, 0.0, 2.0, 0.1).items() if "router" not in key
                 and key not in ("experts_ms", "simulated_routing_ms")}

        class Log:
            rows = {1: {"local_tokens": 4, "padded_tokens": 4}}

            def interval_ms(self, forward):
                return 20.0

            def gpu_ms(self, forward):
                return None

        fields = {key: 0 for key in moe_phase.CELL_KEYS}
        samples = moe_phase.run_samples(run, fields, [], [Log(), Log()], [{"T_dec_gpu_ms": None}] * 2, {"profile_id": "w"},
                                        {1: {"ranks": [costs, costs]}}, [1], "engine-1")
        row = samples.forwards[0]
        self.assertEqual((row["moe_phase_ms"], row["moe_ms"], row["pre_barrier_decode_ms"]), (2.0, None, 10.0))
        self.assertEqual((row["router_ms"], row["router_before_gather"]), (None, None))
        self.assertEqual((row["forward_traced_ms"], row["clock"]), (20.0, "wall time"))
        text = "\n".join(moe_phase.describe(samples, moe_phase.cell_rows(samples, []), summarize.e1_summary.table))
        self.assertIn("no router split in 1 of 1 traced forwards", text)
        self.assertNotIn("after the barrier", text)
        self.assertNotIn("ran in every layer", text)


if __name__ == "__main__":
    unittest.main()
