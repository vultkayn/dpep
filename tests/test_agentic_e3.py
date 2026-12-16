"""agentic_prefill/e3 (sessions.py, plan.py, metrics.py, run.py, summarize.py): the plans of e3.yaml's campaigns; the
workload's transform and draws; the λ search and Γ; a campaign of two arms against tests/fake_engine.py (2 replicas,
its prefix cache on): every turn's prompt the previous prompt, its output and new ids, found cached, pinned, the
reference warm-up the same in both arms, a rerun that starts no engine, and the summary end to end; a pilot whose
pilot.json a campaign from the pilot then reads; a run that fails its hit check, retried on a fresh engine. CPU only;
needs aiohttp, numpy and yaml; from the repository root:
    python3 -m pytest -q tests/test_agentic_e3.py
"""
import contextlib
import copy
import gzip
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fake_engine import FakeEngine  # noqa: E402

from agentic_prefill.e2 import run as e2_run  # noqa: E402
from agentic_prefill.e3 import metrics  # noqa: E402
from agentic_prefill.e3 import plan as e3_plan  # noqa: E402
from agentic_prefill.e3 import run as e3_run  # noqa: E402
from agentic_prefill.e3 import sessions as e3_sessions  # noqa: E402
from agentic_prefill.e3 import summarize  # noqa: E402
from client import engine  # noqa: E402

ITERATION_S = 0.004
REAL = e3_plan.read_config()
WORKLOAD = {**REAL["workload"], "warm_prefix_tokens": 64, "max_new_tokens": 12, "max_cached_tokens": 240,
            "max_output_tokens": 6, "max_idle_s": 0.02}
PACING = {"warmup_s": 0.5, "measured_s": 0.8, "drain_s": 2.0, "warmup_mode": "reference", "reference_ttft_s": 0.05,
          "reference_tpot_s": 0.012, "engine_warmup_s": 0.2, "probe_output_tokens": 24, "probe_context_tokens": 40,
          "probe_skip_tokens": 2, "start_lead_s": 0.05, "poll_s": 0.02, "engine_wait_timeout_s": 20,
          "run_attempts": 2}
CONFIG = {
    "model_path": "test/model",
    "layouts": {"T-D2": {"attn_dp_size": 2, "tp_size": 4, "ep_size": 4}},
    "alignments": REAL["alignments"],
    "workload": WORKLOAD,
    "campaigns": {
        "test": {"layouts": ["T-D2"], "batching": ["separate", "mixed"],
                 "alignments": {"none": [{}], "atom": [{"target_fill": 0.9, "ttft_max_ticks": 200}]},
                 "arms": ["separate-none", "mixed-atom"], "chunk_tokens": [8], "seeds": [0],
                 "loads": {"rates": [12.0]}, "checks": {"min_hit_share": 0.9}},
        "pilot": {"layouts": ["T-D2"], "batching": ["separate"], "alignments": {"none": [{}]}, "chunk_tokens": [8],
                  "seeds": [0], "loads": {"search": {"start": 4.0, "factor": 2.0, "min_rate": 1.0, "max_rate": 8.0,
                                                     "bisection_steps": 1}},
                  "pacing": {"warmup_mode": "closed", "measured_s": 0.5}},
        "after": {"layouts": ["T-D2"], "batching": ["separate"], "alignments": {"none": [{}]}, "chunk_tokens": [8],
                  "seeds": [0, 1], "loads": {"knee_factors": [0.5, 1.0], "from": "pilot"}},
    },
    "pacing": PACING,
    "engine": {"server_flags": {"max_running_requests": 64}, "mem_fraction_static": None,
               "mem_fraction_static_by_engine": {}, "require_tuned_moe": False, "min_kv_tokens_per_replica": 1000},
    "analysis": {**REAL["analysis"], "bootstrap_resamples": 50},
    "estimates": REAL["estimates"],
}
NODE = {"name": "test-node", "moe_config_dir": "/nonexistent/moe_configs"}


class FakeLauncher:
    """run.py's Launcher on fake engines with a prefix cache: one per start, its chunk budget c, separate batching for
    a separate engine; fail_hits makes the next start's engine cache nothing (every later turn misses)."""

    def __init__(self, gate_dir: Path):
        self.gate_dir = gate_dir
        self.fakes: list[tuple[str, FakeEngine]] = []
        self.fail_hits = 0

    def start(self, engine_config: dict, platform_config: dict, load_name: str, run_dir: Path) -> e2_run.EngineHandle:
        load = engine_config["loads"][load_name]
        mixed = load["enable_mixed_chunk"]
        command, _ = engine.build_server_command(engine_config, platform_config, load_name, run_dir)
        assert ("--enable-mixed-chunk" in command) == mixed, command
        assert ("--enable-atom-prefill-delayer" in command) == ("atom" in load_name), command
        fake = FakeEngine(run_dir / engine.PLUGIN_LOGS_SUBDIR, 2, ITERATION_S, self.gate_dir,
                          chunk_tokens=load["chunked_prefill_size"] // 2, separate_batching=not mixed,
                          prefix_cache=not self.fail_hits)
        self.fail_hits = max(0, self.fail_hits - 1)
        self.fakes.append((load_name, fake))
        return e2_run.EngineHandle(fake.start(), run_dir, fake.stop, fake)

    def readback(self, handle, engine_config, platform_config, config, spec, runs) -> dict:
        return {"kv_capacity_tokens": [100_000, 100_000]}

    def check_model(self, model_path: str) -> None:
        pass

    def launcher(self) -> e2_run.Launcher:
        return e2_run.Launcher(self.start, self.readback, self.check_model)


def read_turns(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as source:
        return [json.loads(line) for line in source]


class E3PlanTest(unittest.TestCase):
    def test_the_campaigns(self):
        smoke = e3_plan.plan(REAL, "smoke")
        self.assertEqual([spec.name for spec in smoke.engines],
                         ["S-D4-separate-none-c512", "S-D4-mixed-atom-f0.9-t200-c512"])
        atom = smoke.engines[1]
        self.assertEqual(atom.load_flags(), {"chunked_prefill_size": 2048, "enable_mixed_chunk": True,
                                             "enable_atom_prefill_delayer": True,
                                             "atom_prefill_delayer_disable_cost_balance": True,
                                             "atom_prefill_delayer_target_fill": 0.9,
                                             "atom_prefill_delayer_ttft_max_ticks": 200})
        self.assertEqual(atom.arm, "mixed-atom-f0.9-t200")
        pilot = e3_plan.plan(REAL, "pilot")
        self.assertTrue(pilot.is_search)
        self.assertEqual([spec.name for spec in pilot.engines], ["S-D4-separate-none-c512", "S-D4-mixed-none-c512"])
        small = e3_plan.plan(REAL, "small")
        self.assertEqual([spec.arm for spec in small.engines],
                         [f"{batching}-{alignment}" for batching in ("separate", "mixed")
                          for alignment in ("none", "sglang-p30", "atom-f0.9-t200", "workaware-f0.9-t200-w5235")])
        work_aware = {"enable_atom_prefill_delayer": True, "atom_prefill_delayer_target_fill": 0.9,
                      "atom_prefill_delayer_ttft_max_ticks": 200, "atom_prefill_delayer_balance_token_weight": 5235}
        self.assertEqual(small.engines[7].load_flags(), {"chunked_prefill_size": 2048, "enable_mixed_chunk": True,
                                                         **work_aware})
        self.assertEqual([spec.arm for spec in e3_plan.plan(REAL, "smoke_work_aware").engines],
                         ["separate-workaware-f0.9-t200-w5235", "mixed-workaware-f0.9-t200-w5235"])
        self.assertEqual(small.engines[1].load_flags(), {"chunked_prefill_size": 2048, "enable_mixed_chunk": False,
                                                         "enable_prefill_delayer": True,
                                                         "prefill_delayer_max_delay_passes": 30})
        self.assertEqual([run.name for run in small.runs["S-D4-mixed-none-c512"]],
                         ["L0.6-s0", "L0.8-s0", "L1-s0", "L1.2-s0"])
        e3_plan.resolve_rates(small, {"knee_rate": 0.5, "reference_ttft_s": 0.7, "reference_tpot_s": 0.03})
        self.assertEqual([run.rate for run in small.runs["S-D4-mixed-none-c512"]], [0.3, 0.4, 0.5, 0.6])
        self.assertEqual((small.config["pacing"]["reference_ttft_s"], small.config["pacing"]["reference_tpot_s"]),
                         (0.7, 0.03))
        self.assertIn("32 runs", e3_plan.describe(small))
        self.assertEqual(len(e3_plan.plan(REAL, "sweep").engines), 3 * 2 * 13)


class E3WorkloadTest(unittest.TestCase):
    def test_transform_and_draws(self):
        pool = e3_sessions.load_pool(WORKLOAD)
        self.assertEqual(len(pool), 8395)
        for session in pool[:200]:
            context = WORKLOAD["warm_prefix_tokens"]
            for turn in session.turns:
                self.assertEqual(turn.cached_tokens, context)
                self.assertLessEqual(turn.cached_tokens, WORKLOAD["max_cached_tokens"])
                self.assertTrue(1 <= turn.new_tokens <= 12 and 1 <= turn.output_tokens <= 6)
                context += turn.new_tokens + turn.output_tokens
            self.assertEqual(session.turns[-1].idle_s, 0.0)
        slow, fast = (e3_sessions.draw(pool, 7, rate, 100.0, 4) for rate in (1.0, 2.0))
        self.assertEqual([s.session.pool_index for s in slow], [s.session.pool_index for s in fast[:len(slow)]])
        for a, b in zip(slow, fast):
            self.assertAlmostEqual(a.arrival_s, 2 * b.arrival_s)
            self.assertEqual(a.rank, a.position % 4)
        self.assertNotEqual([s.session.pool_index for s in slow[:20]],
                            [s.session.pool_index for s in e3_sessions.draw(pool, 8, 1.0, 100.0, 4)[:20]])
        reference = e3_sessions.reference_issue_s(slow[0], 0.5, 0.01)
        turns = slow[0].session.turns
        self.assertAlmostEqual(reference[1] - reference[0], 0.5 + (turns[0].output_tokens - 1) * 0.01 + turns[0].idle_s)
        ids = e3_sessions.private_prefix_ids(0, 5, 10, (0, 1000))
        self.assertEqual(ids[:2], [5, 0])
        self.assertEqual(ids, e3_sessions.private_prefix_ids(0, 5, 10, (0, 1000)))


class E3MetricsTest(unittest.TestCase):
    def test_search_and_crossing(self):
        search = {"start": 0.2, "factor": 2.0, "min_rate": 0.0125, "max_rate": 12.8, "bisection_steps": 2}
        history = []
        while (state := metrics.search_state(history, search, 0.95))["next"] is not None:
            history.append((state["next"], 0.99 if state["next"] < 0.55 else 0.5))
        self.assertEqual(state["outcome"], "bracketed")
        self.assertEqual([round(rate, 3) for rate, _ in history], [0.2, 0.4, 0.8, 0.566, 0.476])
        self.assertTrue(0.476 < metrics.crossing_rate(history, 0.95) < 0.566)
        history = []
        while (state := metrics.search_state(history, search, 0.95))["next"] is not None:
            history.append((state["next"], 1.0))
        self.assertEqual((state["outcome"], history[-1][0]), ("above_max", 12.8))
        self.assertIsNone(metrics.crossing_rate(history, 0.95))
        self.assertAlmostEqual(metrics.crossing_rate([(1.0, 1.0), (4.0, 0.9)], 0.95), 2.0)

    def test_turn_metrics_and_bootstrap(self):
        turn = {"phase": "measured", "status": "completed", "output_tokens": 4, "token_us": [100_000, 110_000,
                                                                                               130_000, 160_000],
                "new_tokens": 1000, "session": 0, "turn": 1, "cached_tokens": 500, "cached_hit": 499}
        values = metrics.turn_metrics(turn)
        self.assertAlmostEqual(values["ttft_s"], 0.1)
        self.assertAlmostEqual(values["tpot_s"], 0.02)
        self.assertAlmostEqual(values["gap_max_s"], 0.03)
        target = {"name": "t", "ttft_base_s": 0.05, "ttft_per_token_ms": 0.1, "gap_factor": 5}
        self.assertTrue(metrics.meets(turn, values, target, 0.01))      # 0.1 <= 0.15, p99 gap 0.0298 <= 0.05
        self.assertFalse(metrics.meets(turn, values, target, 0.005))
        self.assertTrue(metrics.context_hit(turn))
        turns = [{**turn, "session": s, "token_us": [t + 1000 * s for t in turn["token_us"]]} for s in range(30)]
        result = metrics.paired_bootstrap(turns, turns, target, 0.01, 100, 0)
        self.assertEqual(result["attainment"], (0.0, 0.0, 0.0))
        self.assertEqual(result["ttft_p90_s"][0], 0.0)


class E3RunTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.config_path = self.root / "e3.yaml"
        self.config_path.write_text(yaml.safe_dump(CONFIG))
        self.results = self.root / "results"
        self.gate_dir = self.root / "gates"
        self.gate_dir.mkdir()
        self.launcher = FakeLauncher(self.gate_dir)

    def run_campaign(self, campaign: str) -> dict:
        with contextlib.redirect_stdout(io.StringIO()):
            return e3_run.run_campaign(campaign, self.config_path, self.results, self.launcher.launcher(), NODE)

    def test_a_campaign_end_to_end(self):
        outcome = self.run_campaign("test")
        self.assertEqual(outcome["not_finished"], [])
        campaign_dir = self.results / "test"
        steps = e2_run.read_steps(campaign_dir)
        self.assertEqual([(step["engine"], step["status"]) for step in steps],
                         [("T-D2-separate-none-c8", "finished"), ("T-D2-mixed-atom-f0.9-t200-c8", "finished")])
        arms = {}
        for (name, fake) in self.launcher.fakes:
            engine_dir = campaign_dir / f"{name}-1"
            records = [json.loads(line) for line in (engine_dir / "records.jsonl").read_text().splitlines()]
            self.assertEqual([record["record"] for record in records], ["engine", "probe", "warmup", "run"])
            self.assertAlmostEqual(records[1]["t_dec_s"], ITERATION_S, delta=0.003)
            run = records[-1]
            turns = read_turns(engine_dir / "turns" / "r12-s0.jsonl.gz")
            arms[name] = turns
            self.assertEqual(run["spilled_warmup_turns"], 0)
            self.assertGreater(run["metrics"]["turns"], 20)
            self.assertEqual(run["metrics"]["censored"], 0)
            bodies = {body["rid"]: body for body in fake.received_bodies}
            by_session = {}
            for turn in turns:
                by_session.setdefault(turn["session"], []).append(turn)
            for session_turns in by_session.values():
                session_turns.sort(key=lambda turn: turn["turn"])
                for earlier, later in zip(session_turns, session_turns[1:]):
                    if earlier["status"] != "completed":
                        continue
                    previous, current = bodies[earlier["rid"]], bodies[later["rid"]]
                    output = list(range(1, earlier["output_tokens"] + 1))   # the fake's output ids
                    self.assertEqual(current["input_ids"][:len(previous["input_ids"]) + len(output)],
                                     previous["input_ids"] + output)
                    self.assertEqual(len(current["input_ids"]), later["context_tokens"] + later["new_tokens"])
                    self.assertEqual(later["context_tokens"], later["cached_tokens"])
                    if later["cached_hit"] is None:   # cancelled at the run's stop before any response
                        self.assertEqual((later["status"], later["phase"]), ("cancelled", "tail"))
                        continue
                    self.assertEqual(later["cached_hit"], later["cached_tokens"] - 1)
                    self.assertEqual(current["kv_hints"]["actions"][0]["payload"]["prefix_tokens"], 0)
                first = bodies[session_turns[0]["rid"]]
                self.assertEqual(first["kv_hints"]["actions"][0]["payload"]["prefix_tokens"], 64)
                self.assertTrue(all(turn["dp_rank"] == turn["rank"] == turn["session"] % 2
                                    for turn in session_turns if turn["dp_rank"] is not None))
            self.assertEqual({turn["phase"] for turn in turns} - {"warmup", "measured", "tail"}, set())
        # The same sessions, ids and warm-up in both arms (one seed, one λ, the reference warm-up).
        separate, mixed = arms.values()

        def warmup(turns):
            return {(turn["session"], turn["turn"], turn["pool_index"]) for turn in turns if turn["phase"] == "warmup"}

        self.assertEqual(warmup(separate), warmup(mixed))
        self.assertEqual({(t["session"], t["arrival_s"]) for t in separate if t["turn"] == 0},
                         {(t["session"], t["arrival_s"]) for t in mixed if t["turn"] == 0})
        prompts = []   # each arm's turn-0 prompts by session: the warm prefix and the first new ids, the same ids
        for (_, fake), turns in zip(self.launcher.fakes, (separate, mixed)):
            bodies = {body["rid"]: body["input_ids"] for body in fake.received_bodies}
            prompts.append({turn["session"]: bodies[turn["rid"]] for turn in turns if turn["turn"] == 0})
        self.assertEqual(prompts[0], prompts[1])
        sources = {turn["session"]: turn["source"] for turn in separate}
        by_source = {}
        for session, prompt in prompts[0].items():   # a source's sessions share its prefix, then diverge
            by_source.setdefault(sources[session], []).append(prompt)
        for source_prompts in by_source.values():
            shared = min(CONFIG["workload"]["warm_prefix_tokens"] - 2, 62)
            self.assertEqual(len({tuple(prompt[:shared]) for prompt in source_prompts}), 1)
            self.assertEqual(len({tuple(prompt[:shared + 2]) for prompt in source_prompts}), len(source_prompts))
        # A rerun starts no engine; the summary reads it all back.
        starts = len(self.launcher.fakes)
        self.assertEqual(self.run_campaign("test")["not_finished"], [])
        self.assertEqual(len(self.launcher.fakes), starts)
        text = summarize.summarize_campaign(campaign_dir, work_weight=100.0)
        for section in ("LATENCY", "SLO AND FRONT", "GOODPUT", "MECHANISM", "PAIRED BOOTSTRAP", "NOT MEASURED: none",
                        "FAILURES: 0"):
            self.assertIn(section, text)
        self.assertIn("separate-none-c8", text)
        self.assertTrue((campaign_dir / "runs.csv").exists())
        self.assertNotIn("no forwards in the window", text)

    def test_a_pilot_then_a_campaign_from_it(self):
        outcome = self.run_campaign("pilot")
        self.assertEqual(outcome["not_finished"], [])
        pilot = json.loads((self.results / "pilot" / "pilot.json").read_text())
        entry = pilot["engines"]["T-D2-separate-none-c8"]
        self.assertEqual([rate for rate, _ in entry["history"]], [4.0, 8.0])   # the fake meets every target
        self.assertEqual((entry["outcome"], pilot["knee_rate"]), ("above_max", None))
        self.assertAlmostEqual(pilot["t_dec_s"], ITERATION_S, delta=0.003)
        with self.assertRaises(AssertionError):   # no knee: the campaign from the pilot refuses to start
            self.run_campaign("after")
        pilot.update(knee_rate=6.0, reference_ttft_s=0.04, reference_tpot_s=0.01)
        (self.results / "pilot" / "pilot.json").write_text(json.dumps(pilot))
        outcome = self.run_campaign("after")
        self.assertEqual(outcome["not_finished"], [])
        steps = e2_run.read_steps(self.results / "after")
        self.assertEqual([(step["run"], step["rate"]) for step in steps],
                         [("L0.5-s0", 3.0), ("L0.5-s1", 3.0), ("L1-s0", 6.0), ("L1-s1", 6.0)])
        records = [json.loads(line) for line in
                   (self.results / "after" / "T-D2-separate-none-c8-1" / "records.jsonl").read_text().splitlines()]
        runs = [record for record in records if record["record"] == "run"]
        self.assertTrue(all(record["t_dec_s"] == pilot["t_dec_s"] for record in runs))
        self.assertTrue(all(record["reference_tpot_s"] == 0.01 for record in runs))
        text = summarize.summarize_campaign(self.results / "after")
        self.assertIn("pilot: knee 6", text)
        pilot_text = summarize.summarize_campaign(self.results / "pilot")
        self.assertIn("PILOT: knee 6", pilot_text)   # the pilot.json edited above
        self.assertIn("T-D2-separate-none-c8: above_max, knee -; λ → strict attainment: 4 → 1.000, 8 → 1.000",
                      pilot_text)

    def test_a_failed_check_is_retried_on_a_fresh_engine(self):
        config = copy.deepcopy(CONFIG)
        config["campaigns"]["test"]["arms"] = ["separate-none"]
        self.config_path.write_text(yaml.safe_dump(config))
        self.launcher.fail_hits = 1
        outcome = self.run_campaign("test")
        self.assertEqual(outcome["not_finished"], [])
        campaign_dir = self.results / "test"
        self.assertEqual([step["status"] for step in e2_run.read_steps(campaign_dir)], ["failed", "finished"])
        failures = [json.loads(line) for line in (campaign_dir / "failures.jsonl").read_text().splitlines()]
        self.assertEqual(len(failures), 1)
        self.assertIn("found their context cached", failures[0]["traceback"])
        text = summarize.summarize_campaign(campaign_dir)
        self.assertIn("(measured since)", text)

    def test_a_rerun_on_another_build_is_refused(self):
        campaign_dir = self.results / "test"
        engine_dir = campaign_dir / "T-D2-separate-none-c8-1"
        engine_dir.mkdir(parents=True)
        (engine_dir / "readback.json").write_text(json.dumps({"server_info": {"version": "1.0.1.dev1+gf434170b9"}}))
        e2_run.append_line(campaign_dir / "steps.jsonl", {
            "engine": "T-D2-separate-none-c8", "run": "r12-s0", "status": "finished",
            "engine_dir": f"/elsewhere/{engine_dir.name}"})   # results moved since
        e3_run.check_build(campaign_dir, "1.0.1.dev1+gf434170b9")
        e3_run.check_build(campaign_dir, None)
        e3_run.check_build(self.results / "never-run", "1.0.1.dev2+g3153ef0df")
        node = {**NODE, "sglang_version": "1.0.1.dev2+g3153ef0df"}
        with self.assertRaisesRegex(AssertionError, r"gf434170b9: T-D2-separate-none-c8 r12-s0\. Move .* or pass "
                                                    r"--accept-other-build"):
            e3_run.run_campaign("test", self.config_path, self.results, self.launcher.launcher(), node)
        self.assertEqual(self.launcher.fakes, [])                        # no engine started,
        self.assertFalse((campaign_dir / "e3.yaml").exists())            # nothing of the campaign overwritten
        with contextlib.redirect_stdout(io.StringIO()):
            outcome = e3_run.run_campaign("test", self.config_path, self.results, self.launcher.launcher(), node,
                                          accept_other_build=True)
        self.assertEqual(outcome["not_finished"], [])
        self.assertEqual([name for name, _ in self.launcher.fakes], ["T-D2-mixed-atom-f0.9-t200-c8"])


if __name__ == "__main__":
    unittest.main()
