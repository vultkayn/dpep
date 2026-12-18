"""agentic_prefill/e2 (plan.py, run.py) against tests/fake_engine.py: a small campaign on one layout of 2 replicas,
every injection placed at its forward by the forward gate, the arms' offsets, the measured and traced windows, a
saturated cell skipped, a resumed campaign, and a late injection that fails its run and restarts the engine."""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fake_engine import FakeEngine  # noqa: E402

from agentic_prefill.e2 import plan as e2_plan  # noqa: E402
from agentic_prefill.e2 import run as e2_run  # noqa: E402
from agentic_prefill.e2 import summarize as e2_summarize  # noqa: E402
from client import engine  # noqa: E402

ITERATION_S = 0.004
NEW_TOKENS, CACHED_TOKENS = 20, 100
CONFIG = {
    "model_path": "test/model",
    "layouts": {"T-D2": {"attn_dp_size": 2, "tp_size": 4, "ep_size": 4}},   # attention TP 2: B_r = 2 x 1
    "injection": {"new_tokens": NEW_TOKENS, "cached_tokens": CACHED_TOKENS},
    "population": {"decodes_per_gpu": 1, "context_tokens": 50},
    "campaigns": {"test": {"layouts": ["T-D2"], "chunk_tokens": [4, 32], "interval_iterations": [4, 8],
                           "arms": ["aligned", "staggered"], "batching": ["mixed"], "repeats": 2}},
    "pacing": {"settle_iterations": 4, "warmup_rounds": 1, "measured_iterations": 8, "min_measured_rounds": 2,
               "skip_saturated": True, "send_lead_s": 0.0, "min_send_lead_iterations": 4, "max_late_fraction": 0.0,
               "tail_iterations": 2, "traced_repeats": [0], "max_traced_iterations": 8, "server_warmup_rounds": 1,
               "step_log_poll_s": 0.001, "engine_wait_timeout_s": 20, "run_attempts": 2},
    "engine": {"server_flags": {"max_running_requests": 64}, "mem_fraction_static": None, "require_tuned_moe": False},
    "estimates": {"iteration_s": 0.035, "engine_start_s": 240, "run_overhead_s": 20},
}
NODE = {"name": "test-node", "moe_config_dir": "/nonexistent/moe_configs"}


class FakeLauncher:
    """run.Launcher's three calls on fake engines: one per start, its chunk budget the engine's c."""

    def __init__(self, campaign_plan: e2_plan.Plan, gate_dir: Path):
        self.specs = {spec.name: spec for spec in campaign_plan.engines}
        self.gate_dir = gate_dir
        self.fakes: list[tuple[str, FakeEngine]] = []
        self.late_arrivals_at_first_start = 0
        self.checked_models: list[str] = []

    def start(self, engine_config: dict, platform_config: dict, load_name: str, run_dir: Path) -> e2_run.EngineHandle:
        spec = self.specs[load_name]
        load = engine_config["loads"][load_name]
        assert load == {"chunked_prefill_size": spec.attn_dp_size * (spec.chunk_tokens + spec.decodes_per_replica),
                        "enable_mixed_chunk": True, "pin_kv_pool": False}, load
        assert {name: engine_config["server_flags"][name] for name in ("tp_size", "attn_dp_size", "ep_size")} \
            == CONFIG["layouts"][spec.layout]
        assert engine_config["model_path"] == CONFIG["model_path"] and platform_config["moe_config_dir"] == NODE["moe_config_dir"]
        command, _ = engine.build_server_command(engine_config, platform_config, load_name, run_dir)
        assert "--enable-mixed-chunk" in command and "--max-total-tokens" not in command, command
        fake = FakeEngine(run_dir / engine.PLUGIN_LOGS_SUBDIR, spec.attn_dp_size, ITERATION_S, self.gate_dir,
                          chunk_tokens=spec.chunk_tokens)
        if not self.fakes:
            fake.late_arrivals, fake.late_arrival_forwards = self.late_arrivals_at_first_start, 12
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


class E2PlanTest(unittest.TestCase):
    def test_the_full_campaign(self):
        full = e2_plan.plan(e2_plan.read_config(), "full")
        measured = [run for runs in full.runs.values() for run in runs if not run.warmup]
        self.assertEqual(len(full.engines), 9)
        self.assertEqual(len(measured), (3 * 3 * 3 - 3 * 2) * 2 * 3)   # less c = 64 at M = 8, 32 on every layout
        self.assertEqual(sorted((cell["engine"], cell["interval"]) for cell in full.skipped),
                         sorted((f"{layout}-mixed-c64", interval) for layout in ("S-D2", "S-D4", "S-D8")
                                for interval in (8, 32)))
        engines = {spec.name: spec for spec in full.engines}
        self.assertEqual([engines[f"{layout}-mixed-c512"].load_flags()["chunked_prefill_size"]
                          for layout in ("S-D2", "S-D4", "S-D8")], [2 * (512 + 32), 4 * (512 + 16), 8 * (512 + 8)])
        for run in measured:
            self.assertLessEqual(run.population_max_new_tokens, e2_plan.CLIP_MAX_NEW_TOKENS)
            self.assertGreaterEqual(run.measured_rounds, 16)
            self.assertEqual(run.traced_iterations > 0, run.repeat == 0)
        staggered = next(run for run in measured if run.engine == "S-D8-mixed-c512" and run.interval == 32
                         and run.arm == "staggered")
        self.assertEqual(staggered.offsets, (0, 4, 8, 12, 16, 20, 24, 28))
        # Arms alternate their order from one repeat to the next.
        order = [(run.repeat, run.arm) for run in full.runs["S-D4-mixed-c512"] if not run.warmup and run.interval == 8]
        self.assertEqual(order, [(0, "aligned"), (0, "staggered"), (1, "staggered"), (1, "aligned"),
                                 (2, "aligned"), (2, "staggered")])

    def test_the_smoke_campaign_fits_its_reservation(self):
        smoke = e2_plan.plan(e2_plan.read_config(), "smoke")
        self.assertEqual([spec.name for spec in smoke.engines], ["S-D4-mixed-c512"])
        self.assertEqual([run.name for run in smoke.runs["S-D4-mixed-c512"]],
                         ["warmup-aligned", "warmup-staggered", "M32-aligned-r0", "M32-staggered-r0"])

    def test_only_s_d8_at_c_4096_sets_its_mem_fraction_static(self):
        # SGLang's own reserves activations for the global chunk flag, 8 x 4,104 tokens at S-D8 c = 4096: a KV pool
        # of 190,731 tokens per replica on the node (2026-12-10), below this need.
        full = e2_plan.plan(e2_plan.read_config(), "full")
        with tempfile.TemporaryDirectory() as directory:
            for spec in full.engines:
                engine_config, platform_config = e2_run.engine_configs(full.config, spec, NODE)
                command, _ = engine.build_server_command(engine_config, platform_config, spec.name, Path(directory))
                expected = ["--mem-fraction-static", "0.5"] if spec.name == "S-D8-mixed-c4096" else []
                flag = command.index("--mem-fraction-static") if "--mem-fraction-static" in command else None
                self.assertEqual(command[flag:flag + 2] if flag is not None else [], expected, spec.name)
                self.assertNotIn("--max-total-tokens", command)
        s_d8 = next(spec for spec in full.engines if spec.name == "S-D8-mixed-c4096")
        self.assertEqual(e2_plan.capacity_tokens(full.config, s_d8, full.runs[s_d8.name]), 204_002)
        self.assertIn("S-D8-mixed-c4096: (d, t, e) = (8, 1, 8)", e2_plan.describe(full))
        self.assertIn("(mem_fraction_static 0.5)", e2_plan.describe(full))

    def test_the_native_build_replaces_the_images_sglang_version(self):
        spec = e2_plan.plan(e2_plan.read_config(), "smoke").engines[0]
        image_version = yaml.safe_load((e2_run.REPOSITORY / "configs" / "engine.yaml").read_text())["sglang_version"]
        engine_config, _ = e2_run.engine_configs(CONFIG, spec, NODE)
        self.assertEqual(engine_config["sglang_version"], image_version)
        engine_config, _ = e2_run.engine_configs(CONFIG, spec, {**NODE, "sglang_version": "0.5.23.dev3675+gf434170b9"})
        self.assertEqual(engine_config["sglang_version"], "0.5.23.dev3675+gf434170b9")


class E2RunTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.config_path = self.directory / "e2.yaml"
        self.config_path.write_text(yaml.safe_dump(CONFIG))
        self.plan = e2_plan.plan(CONFIG, "test")
        self.results_dir = self.directory / "results"
        (self.directory / "gates").mkdir()
        self.fake_launcher = FakeLauncher(self.plan, self.directory / "gates")

    def run_campaign(self) -> dict:
        return e2_run.run_campaign("test", self.config_path, self.results_dir, self.fake_launcher.launcher(), NODE)

    def engine_records(self) -> dict[str, list[dict]]:
        """Each engine start's records, by its directory name."""
        return {path.parent.name: read_records(path)
                for path in sorted((self.results_dir / "test").glob(f"*/{e2_run.RECORDS_FILE}"))}

    def test_campaign(self):
        outcome = self.run_campaign()
        self.assertEqual(outcome, {"finished": 12, "total": 12, "not_finished": []})   # c = 4: M = 4 skipped
        self.assertEqual(self.plan.skipped, [{"engine": "T-D2-mixed-c4", "interval": 4,
                                              "reason": "saturated: 5 chunk iterations per prefill >= M = 4"}])
        self.assertEqual(self.fake_launcher.checked_models, ["test/model"])
        records = self.engine_records()
        self.assertEqual(sorted(records), ["T-D2-mixed-c32-1", "T-D2-mixed-c4-1"])
        profile_windows = {window[0]: window[1:] for _, fake in self.fake_launcher.fakes
                           for window in fake.profile_windows}
        for engine_dir, engine_records in records.items():
            spec = next(spec for spec in self.plan.engines if engine_dir.startswith(spec.name + "-"))
            self.assertEqual(engine_records[0]["record"], "engine")
            self.assertEqual(engine_records[0]["load_flags"]["chunked_prefill_size"], 2 * (spec.chunk_tokens + 2))
            runs = [record for record in engine_records if record["record"] == "run"]
            self.assertEqual([run["name"] for run in runs], [run.name for run in self.plan.runs[spec.name]])
            for run in runs:
                injections = [record for record in engine_records
                              if record["record"] == "injection" and record["run"] == run["name"]]
                self.assertEqual(len(injections), run["injections"])
                self.assertEqual(len(injections), 2 * (run["warmup_rounds"] + run["measured_rounds"]
                                                       + run["traced_rounds"]))
                self.assertEqual(run["late_injections"], 0)
                for record in injections:
                    offset = 0 if run["arm"] == "aligned" else record["rank"] * run["interval"] // 2
                    self.assertEqual(record["target_forward_ct"],
                                     run["base_forward_ct"] + record["round"] * run["interval"] + offset)
                    # The forward gate ran its first chunk in its target forward, then a chunk per forward.
                    self.assertEqual(record["late_forwards"], 0)
                    self.assertEqual([chunk[0] for chunk in record["chunks"]],
                                     [record["target_forward_ct"] + index
                                      for index in range(math.ceil(NEW_TOKENS / spec.chunk_tokens))])
                    self.assertEqual(record["chunks"][0][1], CACHED_TOKENS)
                    self.assertEqual(sum(chunk[2] for chunk in record["chunks"]), NEW_TOKENS)
                    self.assertGreater(record["target_forward_ct"], record["send_forward_ct"])
                self.assertEqual(run["window_first_forward_ct"],
                                 run["base_forward_ct"] + run["warmup_rounds"] * run["interval"])
                self.assertEqual(run["window_last_forward_ct"] - run["window_first_forward_ct"] + 1,
                                 run["measured_rounds"] * run["interval"])
                windows = [record for record in engine_records
                           if record["record"] == "profile_window" and record["run"] == run["name"]]
                self.assertEqual(len(windows), 1 if run["repeat"] == 0 else 0)
                for window in windows:
                    self.assertEqual(window["first_forward_ct"], run["window_last_forward_ct"] + 1)
                    self.assertEqual(profile_windows[window["profile_id"]],
                                     (window["first_forward_ct"], window["last_forward_ct"]))
                    self.assertTrue(Path(window["trace_dir"]).is_dir())
        steps = e2_run.read_steps(self.results_dir / "test")
        self.assertEqual(len(steps), 12)
        self.assertTrue(all(step["status"] == "finished" for step in steps))
        for name in ("e2.yaml", "engine.yaml", "checkout.txt", "plan.json"):
            self.assertTrue((self.results_dir / "test" / name).exists(), name)
        # The summary: on whole periods, f is H2's prediction in both arms (n_c / M aligned, d n_c / M staggered,
        # at most 1) and the chunk occupancy is the same, d n_c / M.
        run_rows, cells = e2_summarize.summarize_campaign(self.results_dir / "test", with_traces=False)
        self.assertEqual(len(run_rows), 12)
        for row in run_rows:
            self.assertAlmostEqual(row["f"], row["f_predicted"], msg=row["run"])
            self.assertAlmostEqual(row["rho"], 2 * row["n_c"] / row["M"], msg=row["run"])
            rounds = 1 if row["repeat"] == 0 else 2   # 2 measured rounds; repeat 0 is traced
            self.assertEqual(row["ttft_n"], rounds * 2)   # x 2 replicas
            self.assertEqual(row["sample"], "whole measured window")
            self.assertEqual(row["forwards"], rounds * row["M"])
        self.assertEqual([(cell["engine"], cell["M"], cell["paired_repeats"]) for cell in cells],
                         [("T-D2-mixed-c4", 8, 2), ("T-D2-mixed-c32", 4, 2), ("T-D2-mixed-c32", 8, 2)])
        self.assertIn("whole measured window", e2_summarize.describe(self.results_dir / "test", run_rows, cells))
        # A rerun finds every run finished and starts no engine.
        starts = len(self.fake_launcher.fakes)
        self.assertEqual(self.run_campaign()["finished"], 12)
        self.assertEqual(len(self.fake_launcher.fakes), starts)

    def test_a_late_injection_fails_its_run_and_the_engine_restarts(self):
        # The first engine's first injection on its last rank arrives 12 forwards after its send, past its
        # target: its run (the engine's first warm-up) fails, and a fresh engine runs every run.
        self.fake_launcher.late_arrivals_at_first_start = 1
        outcome = self.run_campaign()
        self.assertEqual(outcome["not_finished"], [])
        failures = read_records(self.results_dir / "test" / "failures.jsonl")
        self.assertEqual([(failure["engine"], failure["run"]) for failure in failures],
                         [("T-D2-mixed-c4", "warmup-aligned")])
        self.assertIn("missed their forward", failures[0]["traceback"])
        self.assertEqual(sorted(self.engine_records()), ["T-D2-mixed-c32-1", "T-D2-mixed-c4-1", "T-D2-mixed-c4-2"])
        self.assertEqual([record["record"] for record in self.engine_records()["T-D2-mixed-c4-1"]], ["engine"])


class ProfilerStartTest(unittest.TestCase):
    def test_a_traced_runs_window_ends_before_the_profilers_start(self):
        # Rounds of 4 forwards, a chunk in the first; the profiler's start falls in the window's last interval.
        interval, rounds = 4, 3
        rows, now_ms, first = {}, 0.0, 10
        for forward in range(first - 1, first + interval * rounds):
            duration = 2000.0 if forward == first + interval * rounds - 1 else 10.0
            launch_ms, now_ms = now_ms, now_ms + duration
            chunks = [{"rid": f"r{(forward - first) // interval}"}] if (forward - first) % interval == 0 else []
            rows[forward] = {"launch_ns": launch_ms * 1e6, "result_ns": now_ms * 1e6, "decodes": 1, "chunks": chunks,
                             "graph_mode": "eager" if chunks else "decode_graph"}
        run = {"name": "r", "engine": "e", "arm": "aligned", "repeat": 0, "interval": interval, "warmup_rounds": 0,
               "measured_rounds": rounds, "chunks_per_prefill": 1, "window_first_forward_ct": first,
               "window_last_forward_ct": first + interval * rounds - 1, "late_injections": 0, "injections": rounds}
        injections = [{"rid": f"r{index}", "rank": 0, "round": index, "target_forward_ct": first + index * interval,
                       "chunks": [[first + index * interval, 0, 1]]} for index in range(rounds)]
        spec = {"attn_dp_size": 1, "tp_size": 1, "layout": "l", "batching": "mixed", "chunk_tokens": 1,
                "decodes_per_replica": 1}
        for traced, forwards, longest in ((8, 8, 10.0), (0, 12, 2000.0)):
            row = e2_summarize.summarize_run({**run, "traced_iterations": traced}, injections, spec, [rows], {})
            self.assertEqual((row["forwards"], row["f"], row["chunk_graph_share"]), (forwards, 0.25, 0.0))
            self.assertAlmostEqual(row["iteration_ms_max"], longest)
            self.assertAlmostEqual(row["ttft_ms_p50"], 10.0)   # from the first chunk's launch

    def test_a_staggered_prefill_that_ends_in_the_profilers_start_is_not_counted(self):
        # Rounds of 4 forwards; the second replica's one chunk runs in the round's last forward, the window's last of
        # which waits for the profiler's start.
        interval, rounds, first = 4, 3, 10
        last = first + interval * rounds - 1
        rows, now_ms = {}, 0.0
        for forward in range(first - 1, last + 1):
            launch_ms, now_ms = now_ms, now_ms + (2000.0 if forward == last else 10.0)
            rows[forward] = {"launch_ns": launch_ms * 1e6, "result_ns": now_ms * 1e6, "decodes": 1, "chunks": []}
        injections = [{"rid": f"r{index}", "rank": 1, "round": index, "target_forward_ct": forward,
                       "chunks": [[forward, 0, 1]]}
                      for index, forward in enumerate(range(first + interval - 1, last + 1, interval))]
        run = {"name": "r", "warmup_rounds": 0, "measured_rounds": rounds}
        self.assertEqual(e2_summarize.window_ttft_ms({**run, "traced_iterations": 8}, injections, [rows, rows]),
                         [10.0, 10.0])
        self.assertEqual(e2_summarize.window_ttft_ms({**run, "traced_iterations": 0}, injections, [rows, rows]),
                         [10.0, 10.0, 2000.0])
        with self.assertRaises(AssertionError):
            e2_summarize.window_rounds({**run, "measured_rounds": 1, "traced_iterations": 8})


if __name__ == "__main__":
    unittest.main()
