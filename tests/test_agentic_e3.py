"""agentic_prefill/e3 (sessions.py, plan.py, metrics.py, run.py, summarize.py): the plans of e3.yaml's campaigns; the
workload's transform and draws; the λ search and Γ; a campaign of two arms against tests/fake_engine.py (2 replicas,
its prefix cache on): every turn's prompt the previous prompt, its output and new ids, found cached, pinned, the
reference warm-up the same in both arms, a rerun that starts no engine, and the summary end to end, its agentic
metrics' CSVs against the turn log; those metrics (trajectories.py) on turns of known times; a pilot whose
pilot.json a campaign from the pilot then reads; a run that fails its hit check, retried on a fresh engine; the realized
delay of a delayer's decisions. CPU only;
needs aiohttp, numpy and yaml; from the repository root:
    python3 -m pytest -q tests/test_agentic_e3.py
"""
import contextlib
import copy
import csv
import gzip
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fake_engine import FakeEngine  # noqa: E402

from agentic_prefill.e2 import run as e2_run  # noqa: E402
from agentic_prefill.e3 import figures  # noqa: E402
from agentic_prefill.e3 import metrics  # noqa: E402
from agentic_prefill.e3 import plan as e3_plan  # noqa: E402
from agentic_prefill.e3 import run as e3_run  # noqa: E402
from agentic_prefill.e3 import series  # noqa: E402
from agentic_prefill.e3 import sessions as e3_sessions  # noqa: E402
from agentic_prefill.e3 import summarize  # noqa: E402
from agentic_prefill.e3 import trajectories  # noqa: E402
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
        "planned": {"layouts": ["T-D2"], "batching": ["mixed"],
                    "alignments": {"none": [{}], "tcp_slo": [{"ttft_ms": 5000}]}, "chunk_tokens": [8], "seeds": [0],
                    "loads": {"rates": [12.0]}, "reference_arm": "mixed-none"},
        "pilot": {"layouts": ["T-D2"], "batching": ["separate"], "alignments": {"none": [{}]}, "chunk_tokens": [8],
                  "seeds": [0], "loads": {"search": {"criterion": "overload", "start": 4.0, "factor": 2.0,
                                                     "min_rate": 1.0, "max_rate": 16.0, "bisection_steps": 1}},
                  "pacing": {"warmup_mode": "closed", "measured_s": 0.5}},
        "after": {"layouts": ["T-D2"], "batching": ["separate"], "alignments": {"none": [{}]}, "chunk_tokens": [8],
                  "seeds": [0, 1], "loads": {"knee_factors": [0.5], "highest_knee_factors": [1.0], "from": "pilot"}},
    },
    "pacing": PACING,
    "engine": {"server_flags": {"max_running_requests": 64}, "mem_fraction_static": None,
               "mem_fraction_static_by_engine": {}, "require_tuned_moe": False, "min_kv_tokens_per_replica": 1000},
    "analysis": {**REAL["analysis"], "bootstrap_resamples": 50,
                 "overload": {"pile_up": 5.0, "backlog": 10, "sample_s": 0.05}},   # windows too short for a pile-up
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
        assert ("--tcp-slo-cost-model" in command) == ("tcpslo" in load_name), command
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


def replay_for(run: dict, replayed: tuple) -> tuple:
    """metrics.load_metrics' turns, run and sessions."""
    turns, sessions = replayed
    return turns, run, sessions


class E3PlanTest(unittest.TestCase):
    def test_the_campaigns(self):
        smoke = e3_plan.plan(REAL, "smoke")
        self.assertEqual([spec.name for spec in smoke.engines],
                         ["S-D4-separate-atom-f0.9-t200-c512", "S-D4-mixed-none-c512"])
        atom = smoke.engines[0]
        self.assertEqual(atom.load_flags(), {"chunked_prefill_size": 2048, "enable_mixed_chunk": False,
                                             "enable_atom_prefill_delayer": True,
                                             "atom_prefill_delayer_decode_interval": 4,
                                             "atom_prefill_delayer_max_queue_ms": 5000,
                                             "atom_prefill_delayer_cost_gate": "on",
                                             "atom_prefill_delayer_balance_token_weight": 5235,
                                             "atom_prefill_delayer_disable_cost_balance": True,
                                             "atom_prefill_delayer_target_fill": 0.9,
                                             "atom_prefill_delayer_ttft_max_ticks": 200})
        self.assertEqual(atom.arm, "separate-atom-f0.9-t200")
        pilot = e3_plan.plan(REAL, "pilot")
        self.assertTrue(pilot.is_search)
        self.assertEqual([spec.name for spec in pilot.engines], ["S-D4-separate-none-c512", "S-D4-separate-none-c4096"])
        self.assertEqual(pilot.loads["search"]["criterion"], "overload")
        self.assertEqual((pilot.config["pacing"]["warmup_s"], pilot.config["pacing"]["measured_s"]), (600, 600))
        pilot_json = {"criterion": "overload", "knee_rate": 0.5, "highest_knee_rate": 1.0, "reference_ttft_s": 0.7,
                      "reference_tpot_s": 0.03}
        load_sweep = e3_plan.plan(REAL, "load_sweep")
        self.assertEqual([spec.name[5:] for spec in load_sweep.engines],
                         [f"{arm}-c{c}" for c in (512, 4096) for arm in
                          ("separate-none", "separate-sglang-p30", "separate-atom-f0.9-t200",
                           "separate-workaware-f0.9-t200-w5235", "mixed-none")]
                         + [f"mixed-tcpslo-s{ttft_ms}-c4096" for ttft_ms in (5000, 2000)])
        for atom, work_aware in ((load_sweep.engines[i], load_sweep.engines[i + 1]) for i in (2, 7)):
            self.assertEqual(atom.load_flags(), {**work_aware.load_flags(),   # they differ by the balancing alone
                                                 "atom_prefill_delayer_disable_cost_balance": True})
        e3_plan.resolve_rates(load_sweep, pilot_json)
        for runs in load_sweep.runs.values():
            self.assertEqual([(run.name, round(run.rate, 6)) for run in runs],
                             [("L0.67-s0", 0.335), ("L0.92-s0", 0.46), ("H1.3-s0", 1.3)])
        self.assertIn("[1.3] x the highest of the pilot's knees, 1/s = 1.3 sessions/s",
                      e3_plan.describe(load_sweep, pilot_json))
        small = e3_plan.plan(REAL, "small")
        self.assertEqual([spec.arm for spec in small.engines],
                         [f"{batching}-{alignment}" for batching in ("separate", "mixed")
                          for alignment in ("none", "sglang-p30", "atom-f0.9-t200", "workaware-f0.9-t200-w5235")])
        work_aware = {"enable_atom_prefill_delayer": True, "atom_prefill_delayer_decode_interval": 4,
                      "atom_prefill_delayer_max_queue_ms": 5000,
                      "atom_prefill_delayer_cost_gate": "on", "atom_prefill_delayer_target_fill": 0.9,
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
        with self.assertRaisesRegex(AssertionError, "a latency target's, not a capacity"):   # the pilot before
            e3_plan.resolve_rates(small, {"knee_rate": 0.5})
        e3_plan.resolve_rates(small, pilot_json)
        self.assertEqual([run.rate for run in small.runs["S-D4-mixed-none-c512"]], [0.3, 0.4, 0.5, 0.6])
        self.assertEqual((small.config["pacing"]["reference_ttft_s"], small.config["pacing"]["reference_tpot_s"]),
                         (0.7, 0.03))
        self.assertIn("32 runs", e3_plan.describe(small))
        sweep = e3_plan.plan(REAL, "sweep")
        # A delayer under its system's default batching only (separate); at c = 64, ATOM's fill 0.9 only.
        self.assertEqual(len(sweep.engines), 11 + 17 + 17 + 2)
        self.assertEqual({spec.alignment for spec in sweep.engines if spec.batching == "mixed"}, {"none", "tcp_slo"})
        self.assertEqual([spec.name for spec in sweep.engines if spec.alignment == "tcp_slo"],
                         ["S-D4-mixed-tcpslo-s5000-c4096", "S-D4-mixed-tcpslo-s2000-c4096"])
        self.assertEqual([spec.arm for spec in sweep.engines if spec.chunk_tokens == 64],
                         ["separate-none", "separate-sglang-p6", "separate-sglang-p30", "separate-sglang-p150",
                          "separate-atom-f0.9-t6", "separate-atom-f0.9-t30", "separate-atom-f0.9-t200",
                          "separate-workaware-f0.9-t6-w5235", "separate-workaware-f0.9-t30-w5235",
                          "separate-workaware-f0.9-t200-w5235", "mixed-none"])
        # Each work-aware engine has its atom engine, the same flags but for the balancing.
        flags = {spec.name: spec.load_flags() for spec in sweep.engines}
        work_aware = [name for name in flags if "workaware" in name]
        self.assertEqual(len(work_aware), 9)
        for name in work_aware:
            atom_name = name.replace("workaware", "atom").replace("-w5235", "")
            self.assertEqual(flags[atom_name], {**flags[name], "atom_prefill_delayer_disable_cost_balance": True})
        typo = copy.deepcopy(REAL)
        typo["campaigns"]["sweep"]["exclude"][1]["target_fill"] = [0.5]
        with self.assertRaisesRegex(AssertionError, "excludes no engine"):
            e3_plan.plan(typo, "sweep")
        # ATOM's tick caps: two of SGLang's pass caps, and ATOM's default.
        self.assertEqual({spec.arm.split("-", 1)[1] for spec in sweep.engines if spec.alignment != "none"},
                         {"sglang-p6", "sglang-p30", "sglang-p150",
                          *(f"atom-f{fill}-t{ticks}" for fill in (0.3, 0.6, 0.9) for ticks in (6, 30, 200)),
                          *(f"workaware-f0.9-t{ticks}-w5235" for ticks in (6, 30, 200)),
                          "tcpslo-s5000", "tcpslo-s2000"})


    def test_the_tcp_slo_campaigns(self):
        result = e3_plan.plan(REAL, "tcp_slo")
        self.assertEqual([spec.name for spec in result.engines],
                         ["S-D4-mixed-none-c512", "S-D4-separate-atom-f0.9-t200-c4096", "S-D4-mixed-none-c4096",
                          "S-D4-mixed-tcpslo-s5000-c4096", "S-D4-mixed-tcpslo-s2000-c4096"])
        costs = Path(e3_plan.__file__).resolve().parent / "tcp_slo_costs.json"
        for spec, ttft_ms in zip(result.engines[3:], (5000, 2000)):
            self.assertEqual(spec.load_flags(), {"chunked_prefill_size": 16384, "enable_mixed_chunk": True,
                                                 "tcp_slo_cost_model": str(costs), "tcp_slo_tbt_ratio": 0,
                                                 "tcp_slo_late_tolerance": 0.2, "tcp_slo_ttft_ms": ttft_ms})
        # Its references are load_sweep's engines, at the second of its loads.
        load_sweep = e3_plan.plan(REAL, "load_sweep")
        flags = {spec.name: spec.load_flags() for spec in load_sweep.engines}
        for spec in result.engines[:3]:
            self.assertEqual(spec.load_flags(), flags[spec.name])
        self.assertEqual([[run.name for run in runs] for runs in result.runs.values()], [["L0.92-s0"]] * 5)
        for planned in (result, load_sweep):
            e3_plan.resolve_rates(planned, {"criterion": "overload", "knee_rate": 0.2, "highest_knee_rate": 0.25,
                                            "reference_ttft_s": 0.5, "reference_tpot_s": 0.03})
        name = result.engines[2].name
        [run], same = result.runs[name], load_sweep.runs[name][1]
        self.assertEqual((run.name, run.rate, run.seed), (same.name, same.rate, same.seed))
        self.assertEqual(result.config["pacing"], load_sweep.config["pacing"])
        # Paired with the campaign's own reference; another campaign with the analysis's.
        self.assertEqual(result.config["analysis"]["reference_arm"], "mixed-none")
        self.assertEqual(e3_plan.plan(REAL, "sweep").config["analysis"]["reference_arm"], "separate-none")
        self.assertEqual(REAL["analysis"]["reference_arm"], "separate-none")
        short = e3_plan.plan(REAL, "smoke_tcp_slo")   # needs no pilot
        self.assertNotIn("from", short.loads)
        [smoke] = short.engines
        self.assertEqual((smoke.name, smoke.load_flags()), (result.engines[3].name, result.engines[3].load_flags()))
        # The constants hold for the layout the arm runs on.
        constants = json.loads(costs.read_text())["constants"]
        self.assertEqual((constants["ep_size"], constants["attn_tp"], constants["ep_size"] // constants["attn_tp"]),
                         (smoke.ep_size, smoke.attn_tp_size, smoke.attn_dp_size))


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

    def test_the_load_an_engine_holds(self):
        """Sessions of 3 turns of 11 tokens, one arriving every 10 s; 100 s of warm-up, 300 s measured."""
        def replay(tpot_ms, idle_s=lambda position: 1.0):
            """Turns whose token time is tpot_ms(issue)."""
            sessions, turns = {}, []
            for position in range(40):
                planned = tuple(e3_sessions.Turn(100, 11, 0.0 if j == 2 else idle_s(position), 0, 100, 11, 0)
                                for j in range(3))
                sessions[position] = e3_sessions.Session(position, "claude", "s", 0, 0, False, 0, planned, 0)
                now = position * 10.0
                for j, turn in enumerate(planned):
                    pace = tpot_ms(now)
                    tokens = [round(100_000 + k * pace * 1e3) for k in range(11)]
                    turns.append({"session": position, "turn": j, "pool_index": position, "arrival_s": position * 10.0,
                                  "issue_us": round(now * 1e6), "token_us": tokens, "new_tokens": 100,
                                  "output_tokens": 11, "status": "completed"})
                    now += tokens[-1] / 1e6 + turn.idle_s
            return turns, sessions

        run = {"warmup_s": 100.0, "measured_s": 300.0, "rate": 0.1}
        steady = metrics.load_metrics(*replay_for(run, replay(lambda now: 500.0)), backlog=3)
        self.assertEqual((round(steady["pile_up"], 6), steady["overloaded"]), (0.0, False))
        # A draw whose sessions get longer, at a constant pace: the raw slope rises, the pile-up does not.
        drawn = metrics.load_metrics(*replay_for(run, replay(lambda now: 500.0, lambda position: 4.0 * position)),
                                     backlog=0)
        self.assertGreater(drawn["raw_pile_up"], 0.4)
        self.assertEqual((round(drawn["pile_up"], 6), drawn["overloaded"]), (0.0, False))
        # An engine that slows down once the window opens, and one whose queue is long when it closes.
        slowing = metrics.load_metrics(*replay_for(run, replay(lambda now: 500.0 * max(1.0, now / 25))), backlog=0)
        self.assertGreater(slowing["pile_up"], 0.25)
        self.assertGreater(slowing["active_end"], slowing["active_start"])
        self.assertTrue(slowing["overloaded"])
        self.assertTrue(metrics.load_metrics(*replay_for(run, replay(lambda now: 500.0)), backlog=11)["overloaded"])

    def test_waiting_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(metrics.waiting_requests(Path(directory), 100))
            logs = Path(directory) / "plugin_logs" / "steplog"
            logs.mkdir(parents=True)
            for rank, rows in enumerate([[(10, 1), (90, 4), (110, 50)], [(50, 2)]]):
                (logs / f"rank{rank}.jsonl").write_text("".join(json.dumps(
                    {"record": "step", "forward_ct": at, "result_ns": at, "waiting_requests": waiting}) + "\n"
                    for at, waiting in rows))
            self.assertEqual(metrics.waiting_requests(Path(directory), 100), 6)
            self.assertEqual(summarize.waiting_at(summarize.step_rows(Path(directory), 2), 100), 6)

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
        short = {**turn, "cached_hit": turn["cached_tokens"] - 300}
        self.assertFalse(metrics.context_hit(short))
        self.assertTrue(metrics.context_hit({**short, "hit_slack_tokens": 320}))   # a hybrid model's
        turns = [{**turn, "session": s, "token_us": [t + 1000 * s for t in turn["token_us"]]} for s in range(30)]
        result = metrics.paired_bootstrap(turns, turns, target, 0.01, 100, 0)
        self.assertEqual(result["attainment"], (0.0, 0.0, 0.0))
        self.assertEqual(result["ttft_p90_s"][0], 0.0)


def decisions(*passes: tuple[float, bool, str]) -> list[dict]:
    """Step-log delayer_decision records from (ms, allow, reason)."""
    return [{"record": "delayer_decision", "time_ns": round(ms * 1e6), "allow": allow, "reason": reason,
             "prefillable": "mixed"} for ms, allow, reason in passes]


class E3DelayTest(unittest.TestCase):
    RUN = {"start_ns": 0, "warmup_end_ns": 100_000_000, "measured_end_ns": 1_100_000_000}   # 0.1 s to 1.1 s
    HELD = decisions((50, False, "interval"), (90, False, "delay"), (130, True, "wait_success"),    # begun before the window
                     (200, True, "no_wait"),
                     (300, False, "interval"), (330, False, "delay"), (360, False, "delay"), (400, True, "wait_timeout"),
                     (500, False, "delay"), (520, True, ""),                                     # its request went away
                     (1080, False, "delay"), (1120, False, "delay"), (1180, True, "wait_success"),   # ends after it
                     (1200, False, "delay"))                                                     # the log's end

    @staticmethod
    def turn(rid: str, issue_ms: int, ttft_ms: int, **fields) -> dict:
        return {"rid": rid, "phase": "measured", "status": "completed", "issue_us": issue_ms * 1000,
                "token_us": [ttft_ms * 1000], "output_tokens": 1, **fields}

    def test_holds(self):
        holds = metrics.prefill_holds(self.HELD)
        self.assertEqual([(hold["start_ns"] // 10**6, hold["end_ns"] // 10**6, hold["passes"], hold["interval_passes"],
                           hold["reason"]) for hold in holds],
                         [(50, 130, 2, 1, "wait_success"), (300, 400, 3, 1, "wait_timeout"), (500, 520, 1, 0, ""),
                          (1080, 1180, 2, 0, "wait_success")])
        self.assertEqual(metrics.prefill_holds([]), [])

    def test_delay_metrics(self):
        turns = [self.turn("a", 350, 200),                        # 350-550: 50 of the 2nd hold, 20 of the 3rd
                 self.turn("b", 150, 100),                        # 150-250: none
                 self.turn("c", 350, 200, phase="warmup"),
                 self.turn("d", 350, 200, status="cancelled")]
        result = metrics.delay_metrics(self.HELD, turns, self.RUN, None)
        self.assertEqual((result["decisions"], result["holds"], result["released"]),
                         (9, 3, {"wait_timeout": 1, "none left": 1, "wait_success": 1}))
        self.assertEqual((result["hold_passes"]["mean"], result["hold_passes"]["p50"]), (2, 2))
        self.assertAlmostEqual(result["hold_ms"]["mean"], (100 + 20 + 100) / 3)
        self.assertAlmostEqual(result["ms_per_held_pass"], 220 / 6)
        self.assertAlmostEqual(result["cap_share"], 1 / 3)
        self.assertAlmostEqual(result["interval_share"], 1 / 6)
        self.assertAlmostEqual(result["held_share"], (30 + 100 + 20 + 20) / 1000)   # clipped to the window
        self.assertAlmostEqual(result["turn_held_ms"]["mean"], 35)
        # SGLang's delayer holds admissions only: a turn counts holds up to its first chunk; one that logged none is out.
        sglang = metrics.delay_metrics(self.HELD, turns, self.RUN, {"a": 401_000_000})
        self.assertAlmostEqual(sglang["turn_held_ms"]["mean"], 50)
        self.assertEqual({key: value for key, value in sglang.items() if key != "turn_held_ms"},
                         {key: value for key, value in result.items() if key != "turn_held_ms"})

    def test_without_holds(self):
        result = metrics.delay_metrics([], [self.turn("a", 350, 200)], self.RUN, None)
        self.assertEqual((result["decisions"], result["holds"], result["ms_per_held_pass"], result["cap_share"],
                          result["held_share"], result["released"], result["turn_held_ms"]["mean"]),
                         (0, 0, None, None, 0, {}, 0))


FIT = {"a": 5.0, "gamma": 0.1, "delta": 2e-6, "eta": 1e-5}   # ms per unit: E1's Δ = a + γc + δc(K + c/2) + ηK


def write_fits(path: Path, batching: str = "separate", **changes) -> None:
    """E1's fits.csv with FIT as its W fit of `batching`, and a chunk fit and a mixed W fit that must not be read."""
    units = {"a_ms": 1.0, "gamma_us_per_token": 1e3, "delta_ns_per_token_pair": 1e6, "eta_ns_per_cached_token": 1e6}
    rows = []
    for kind, mode, factor in (("chunk", batching, 3.0), ("W", "mixed" if batching == "separate" else "other", 7.0),
                               ("W", batching, 1.0)):
        rows.append({"batching": mode, "B": 8, "K_d": 16384, "fit": kind, "points": 24, "status": "fitted",
                     "reason": "", "R2": 0.999, "rel_error_median": 0.01, "rel_error_max": 0.03,
                     **{column: value * scale * factor for (column, scale), value
                        in zip(units.items(), {**FIT, **changes}.values())}})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def lone_prefill(new: int, cached: int, chunk: int) -> float:
    """f in closed form: the chunks' Σ c = P, Σ c (K_j + c/2) = K P + P²/2, Σ K_j = n K + chunk n (n - 1) / 2."""
    n = -(-new // chunk)
    return (FIT["a"] * n + FIT["gamma"] * new + FIT["delta"] * (cached * new + new * new / 2)
            + FIT["eta"] * (n * cached + chunk * n * (n - 1) / 2))


def make_session(session: int, arrival_s: float, sizes: list[tuple[int, int]], slowdown: float, mu_ms: float,
                 idle_s: float = 2.0, cut: int | None = None, context: int = 32768) -> list[dict]:
    """A session's turn records, each (P, O) of sizes served in slowdown x (f + μ (O - 1)), its first token after
    slowdown x f; the turn at position `cut` cancelled by the run's stop."""
    turns, issue = [], arrival_s * 1e3
    for index, (new, output) in enumerate(sizes):
        last = index == len(sizes) - 1
        f = lone_prefill(new, context, 512)
        token_ms = [slowdown * (f + mu_ms * step) for step in range(output)]
        cancelled = index == cut
        turns.append({"rid": f"s{session}-t{index}", "session": session, "turn": index, "source": "claude",
                      "pool_index": session, "phase": "measured", "arrival_s": arrival_s, "new_tokens": new,
                      "cached_tokens": context, "output_tokens": output, "idle_s": 0.0 if last else idle_s,
                      "issue_us": round(issue * 1e3), "status": "cancelled" if cancelled else "completed",
                      "token_us": [] if cancelled else [round(value * 1e3) for value in token_ms]})
        if cancelled:
            break
        issue += token_ms[-1] + idle_s * 1e3
        context += new + output
    return turns


class E3TrajectoriesTest(unittest.TestCase):
    MU_MS = 20.0
    SIZES = [(4000, 50), (60, 200), (512, 1), (1300, 30)]

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.fits = Path(directory.name) / "fits.csv"
        write_fits(self.fits)

    def effort(self) -> trajectories.BestEffort:
        effort, fit = trajectories.prepare({"prefill_chunk_tokens": 512}, self.fits, [0.02], [])
        self.assertEqual((effort.mu_ms, fit["label"], fit["points"]), (20.0, "separate B8 Kd16384", 24))
        return effort

    def run_of(self, arm: str, turns: list[dict], by_forward: dict | None = None, seed: int = 0) -> trajectories.Run:
        record = {"rate": 0.4, "seed": seed, "warmup_s": 10.0, "measured_s": 100.0, "warmup_end_ns": 0,
                  "measured_end_ns": 10 ** 12}
        return trajectories.read_run(arm, 512, record, turns, by_forward or {},
                                     {session: len(self.SIZES) for session in range(20)}, self.effort())

    def test_lone_prefill_from_e1_fit(self):
        effort = self.effort()
        for new, cached in ((1, 32768), (512, 32768), (513, 40000), (4000, 65536)):
            self.assertAlmostEqual(effort.prefill_ms(new, cached), lone_prefill(new, cached, 512), places=9)
        write_fits(self.fits, batching="mixed")
        effort, fit = trajectories.prepare({}, self.fits, [0.02], [])
        self.assertIsNone(effort.coefficients)
        self.assertIn("no fitted W fit of the separate batching", fit["reason"])
        write_fits(self.fits, a=-50.0)   # a fit that gives a short prefill a negative time is not used
        effort, fit = trajectories.prepare({}, self.fits, [0.02], [[{"new_tokens": 10, "cached_tokens": 32768}]])
        self.assertIsNone(effort.prefill_ms(10, 32768))
        self.assertIn("10 new tokens after 32768 cached", fit["reason"])

    def test_turns_past_e1_contexts(self):
        e1 = yaml.safe_load((e2_run.REPOSITORY / "agentic_prefill" / "e1" / "e1.yaml").read_text())
        self.assertEqual(trajectories.FIT_MAX_CACHED_TOKENS, max(e1["campaigns"]["small"]["cached_tokens"]))
        for contexts, expected in (((32768, 65536), None), ((32768, 65536, 65537, 100000), "50% of the turns have more "
                                                            "than 64K cached, where f extrapolates E1's fit; μ")):
            effort, fit = trajectories.prepare({}, self.fits, [0.02], [[{"new_tokens": 10, "cached_tokens": cached}
                                                                        for cached in contexts]])
            line, = trajectories.effort_lines(effort, fit)
            if expected is None:
                self.assertNotIn("extrapolates", line)
            else:
                self.assertIn(expected, line)

    def test_work_aware_arm_against_the_reference(self):
        """e3.yaml's small arms, one run each, the work-aware ones the fastest: one row per arm, its columns aligned."""
        arms = [spec.arm for spec in e3_plan.plan(REAL, "small").engines]
        runs = [self.run_of(f"{arm}-c512", make_session(2, 12.0, self.SIZES, 1.5 if "workaware" in arm else 2.0,
                                                        self.MU_MS)) for arm in arms]
        fit = trajectories.read_prefill_fit(self.fits)
        lines = trajectories.summary_lines(runs, self.effort(), fit, "separate-none", 100, 0)
        rows = [line for line in lines if line.startswith(("separate-", "mixed-"))]
        self.assertEqual(len(rows), 8 + 8 + 7)   # TRAJECTORIES, THOUGHTS, PAIRED (all but the reference)
        self.assertEqual({row.index("    0.4  ") for row in rows}, {41})
        for arm in ("separate-workaware-f0.9-t200-w5235-c512", "mixed-workaware-f0.9-t200-w5235-c512"):
            self.assertTrue(any(row.startswith(arm) and "P 0.750 [0.750, 0.750]" in row for row in rows), rows)

    def test_a_trajectory(self):
        run = self.run_of("arm-c512", make_session(3, 12.0, self.SIZES, 2.0, self.MU_MS))
        thoughts = run.trajectories[3]["thoughts"]
        self.assertEqual((len(thoughts), run.trajectories[3]["planned"]), (4, 4))
        span = llm = best = 0.0
        for row, (new, output) in zip(thoughts, self.SIZES):
            p_star = lone_prefill(new, row["h"], 512) + self.MU_MS * (output - 1)
            for name, expected in (("P", llm), ("C", span), ("P_star", best), ("p", 2 * p_star), ("p_star", p_star),
                                   ("ttft", 2 * lone_prefill(new, row["h"], 512))):
                self.assertAlmostEqual(row[name], expected, delta=0.01, msg=(row["j"], name))
            llm, best, span = llm + 2 * p_star, best + p_star, span + 2 * p_star + row["a"]
        self.assertAlmostEqual(thoughts[0]["a"], 2000.0, delta=0.01)
        self.assertAlmostEqual(thoughts[3]["C_star"] - thoughts[3]["P_star"], 3 * 2000.0, delta=0.05)
        end = trajectories.cut_ends(thoughts, 4)
        self.assertAlmostEqual(end["P"] / end["P_star"], 2.0, places=4)
        self.assertAlmostEqual(end["C"] - end["P"], 3 * 2000.0, delta=0.05)   # the actions, the last thought's none
        self.assertAlmostEqual(end["C_star"] - end["P_star"], 3 * 2000.0, delta=0.05)
        ratios = trajectories.thought_statistics(run.thoughts)
        self.assertEqual([len(ratios[name]) for name in ("whole", "prefill", "decode")], [4, 4, 3])   # o = 1: no decode
        for name in ("whole", "prefill", "decode"):
            for value in ratios[name]:
                self.assertAlmostEqual(value, 2.0, places=3)
        self.assertEqual(ratios["whole_run"], [])   # no step log: no μ_run

    def test_samples_and_cuts(self):
        early = make_session(1, 5.0, self.SIZES, 1.0, self.MU_MS)       # arrived in the warm-up: thoughts only
        for turn in early[:2]:
            turn["phase"] = "warmup"
        fast = self.run_of("fast-c512", [*early, *make_session(2, 12.0, self.SIZES, 1.0, self.MU_MS),
                                         *make_session(3, 13.0, self.SIZES, 1.0, self.MU_MS, cut=3),
                                         *make_session(4, 14.0, self.SIZES, 1.0, self.MU_MS)])
        slow = self.run_of("none-c512", [*make_session(2, 12.0, self.SIZES, 1.5, self.MU_MS, cut=2),
                                         *make_session(3, 13.0, self.SIZES, 3.0, self.MU_MS),
                                         *make_session(4, 14.0, self.SIZES, 1.5, self.MU_MS, cut=0)])
        self.assertEqual(sorted(fast.trajectories), [2, 3, 4])
        self.assertEqual(len(fast.thoughts), 2 + 4 + 3 + 4)
        self.assertEqual([row["P"] for row in fast.rows if row["session"] == 1 and "P" in row], [])
        self.assertEqual(trajectories.common_cuts([fast, slow]), {2: 2, 3: 3})   # 4: cut before its first thought ends
        result = trajectories.arm_trajectories([slow], {0: {2: 2, 3: 3}})
        self.assertEqual((result["started"], result["complete"], result["cut"], result["cut_thoughts"]), (3, 1, 2, 5))
        for value, expected in zip(result["P_ratio"], (1.5, 3.0)):
            self.assertAlmostEqual(value, expected, places=3)
        pair = trajectories.paired([(fast, slow)], 100, 0)
        self.assertEqual((pair["trajectories"], pair["trajectory_thoughts"], pair["thoughts"]), (2, 5, 5))
        self.assertAlmostEqual(pair["P"][0], (1 / 1.5 / 3.0) ** 0.5, places=4)
        self.assertTrue(pair["P"][1] <= pair["P"][0] <= pair["P"][2])
        self.assertEqual(pair["faster_share"], 1.0)
        self.assertTrue(pair["P"][0] < pair["C"] < 1)   # the same actions in both: diluted
        self.assertAlmostEqual(pair["ttft"][0], (1 / 1.5 / 3.0) ** 0.5, places=3)   # its two 60-token turns
        text = "\n".join(trajectories.summary_lines([fast, slow], self.effort(), trajectories.read_prefill_fit(
            self.fits), "none", 100, 0))
        self.assertIn("3 started, 66.7% complete; cut 2, 5; P/P* 1/1;", text)
        self.assertIn("P 0.471 [0.333, 0.667], faster 100% of 2 (5 thoughts)", text)
        self.assertIn("separate B8 Kd16384 (24 cells, R² 0.999, relative error median 0.01, max 0.03), chunks of 512",
                      text)

    def test_decode_only_pace(self):
        def forward(result_ms: float, decodes: list[int], chunk: bool = False) -> dict[int, dict]:
            return {rank: {"launch_ns": result_ms * 1e6 - 1, "result_ns": result_ms * 1e6, "decodes": count,
                           "chunks": [{"chunk_tokens": 8}] if chunk and rank == 1 else []}
                    for rank, count in enumerate(decodes)}
        by_forward = {1: forward(10, [1, 1]), 2: forward(30, [1, 1]), 3: forward(90, [4, 0], chunk=True),
                      4: forward(120, [5, 1]), 5: forward(500, [1, 1])}
        window = {"warmup_end_ns": 15e6, "measured_end_ns": 400e6}
        mu_run, share = trajectories.decode_only_pace(by_forward, window)
        self.assertAlmostEqual(mu_run, (20 * 2 + 30 * 6) / 8)
        self.assertAlmostEqual(share, 8 / 12)
        run = self.run_of("arm-c512", make_session(3, 12.0, self.SIZES, 1.0, 27.5),
                          {key: value for key, value in by_forward.items() if key < 5})
        self.assertAlmostEqual(run.mu_run_ms, 27.5)
        for value in trajectories.thought_statistics(run.thoughts)["whole_run"]:
            self.assertAlmostEqual(value, 1.0, places=3)


class E3SeriesTest(unittest.TestCase):
    """series.py on turns of known times: make_session's, served in slowdown x p*, at every T_dec a token."""
    MU_MS = 20.0
    SIZES = [(4000, 50), (60, 200), (512, 1), (1300, 30)]

    def setUp(self):
        with tempfile.TemporaryDirectory() as directory:   # FIT under E1's own names for its terms
            write_fits(Path(directory) / "fits.csv")
            self.effort, _ = trajectories.prepare({"prefill_chunk_tokens": 512}, Path(directory) / "fits.csv", [0.02], [])

    def turns(self, slowdown: float, count: int = 30, **options) -> list[dict]:
        return [turn for session in range(count)
                for turn in make_session(session, 1.0 * session, self.SIZES, slowdown, self.MU_MS, **options)]

    def test_rows(self):
        early = make_session(1, 0.5, self.SIZES, 2.0, self.MU_MS)
        for turn in early[:2]:
            turn["phase"] = "warmup"
        cut = make_session(2, 1.0, self.SIZES, 2.0, self.MU_MS, cut=1)
        aborted = make_session(3, 2.0, self.SIZES, 2.0, self.MU_MS, cut=0)
        aborted[0] |= {"status": "aborted", "end_us": 5_000_000}
        rows = series.turn_rows([*early, *cut, *aborted], 1e3, 1.2e3, self.effort)
        self.assertEqual([row["issue_s"] for row in rows], sorted(row["issue_s"] for row in rows))
        by_key = {(row["session"], row["turn"]): row for row in rows}
        self.assertEqual(len(by_key), 4 + 2 + 1)
        P = best = 0.0
        for index, (new, output) in enumerate(self.SIZES):
            row = by_key[1, index]   # a session that arrived in the warm-up has its P too
            p_star = lone_prefill(new, row["cached"], 512) + self.MU_MS * (output - 1)
            P, best = P + 2 * p_star, best + p_star
            for name, expected in (("e2e", 2 * p_star), ("p_star", p_star), ("P", P), ("P_star", best),
                                   ("done_s", row["issue_s"] + 2 * p_star / 1e3)):
                self.assertAlmostEqual(row[name], expected, delta=0.01, msg=(index, name))
            if output == 1:
                self.assertIsNone(row["tpot"])
            else:
                self.assertAlmostEqual(row["tpot"], 2 * self.MU_MS, places=3)
        self.assertAlmostEqual(by_key[2, 1]["so_far"], (1.2e3 - by_key[2, 1]["issue_s"]) * 1e3)   # cut by the run's stop
        self.assertAlmostEqual(by_key[3, 0]["so_far"], 3000.0)
        self.assertNotIn("e2e", by_key[3, 0])
        self.assertEqual(len(series.turn_rows(early, early[2]["issue_us"] * 1e-6, 1.2e3, self.effort)), 2)

    def test_trailing(self):
        at = series.numpy.array([5.0, 10.0, 15.0])
        values = series.trailing([10, 1, 2, 3, 4, 5, 6], [60, 1, 2, 3, 4, 5, 6], at, 5.0, sum)
        self.assertEqual(values[0], 15)                      # (0, 5]
        self.assertTrue(series.numpy.isnan(values[1]))       # 6 and 10: two samples
        self.assertEqual(series.trailing([], [], at, 5.0, len, 0).tolist(), [0, 0, 0])

    def test_curves(self):
        turns = self.turns(2.0)
        rows = series.turn_rows(turns, 40.0, 60.0, self.effort)
        at, window_s = series.sample_times(40.0)
        self.assertEqual((len(at), at[0], at[-1], window_s), (series.POINTS, 2.0, 40.0, 2.0))
        lines = series.curves(turns, rows, self.effort, at, 8.0)
        for name, expected in (("p_ratio", 2.0), ("P_ratio", 2.0)):
            known = lines[name][~series.numpy.isnan(lines[name])]
            self.assertGreater(len(known), 100)
            self.assertAlmostEqual(known.min(), expected, places=3)
            self.assertAlmostEqual(known.max(), expected, places=3)
        self.assertAlmostEqual(series.numpy.nanmedian(lines["gap_mean"]), 2 * self.MU_MS, places=3)
        last = len(at) - 1
        within = [row for row in rows if "done_s" in row and 32.0 < row["done_s"] <= 40.0]
        self.assertEqual((lines["thoughts"][last], lines["trajectories"][last]),
                         (len(within), len({row["session"] for row in within})))
        bare = series.curves(turns, rows, trajectories.BestEffort(None, 512, 20.0), at, 8.0)
        self.assertEqual(set(lines) - set(bare), {"p_ratio", "P_ratio", "payload"})

    def test_payload_counts_the_turns_still_waiting(self):
        """dP / dP* over the whole run is the slowdown; a turn that never got its first token adds its wait."""
        turns, window = self.turns(2.0), series.numpy.array([100.0])
        rows = series.turn_rows(turns, 100.0, 100.0, self.effort)
        self.assertAlmostEqual(series.curves(turns, rows, self.effort, window, 100.0)["payload"][0], 2.0, places=3)
        best = sum(row["p_star"] for row in rows)
        stuck = make_session(99, 50.0, self.SIZES, 2.0, self.MU_MS, cut=0)
        waiting = series.curves([*turns, *stuck], rows, self.effort, window, 100.0)["payload"][0]
        self.assertAlmostEqual(waiting, 2.0 + 50_000 / best, places=3)

    def test_tables_against_the_reference(self):
        record = {"warmup_s": 10.0, "measured_s": 40.0, "start_ns": 0, "stop_ns": 60 * 10 ** 9}
        names = {"c": 512, "rate": 0.4, "seed": 0}
        result = series.tables([({"arm": "separate-none-c512", **names}, record, self.turns(1.0)),
                                ({"arm": "mixed-none-c512", **names}, record, self.turns(3.0))], self.effort,
                               "separate-none")
        rows = {arm: [row for row in result["series"] if row["arm"] == arm] for arm in ("separate-none-c512",
                                                                                        "mixed-none-c512")}
        for arm, expected in (("separate-none-c512", 1.0), ("mixed-none-c512", 3.0)):
            self.assertEqual(len(rows[arm]), series.POINTS)
            for name in ("p_vs_reference", "P_vs_reference"):
                known = [row[name] for row in rows[arm] if row[name] is not None]
                self.assertTrue(known)
                self.assertTrue(all(abs(value - expected) < 1e-3 for value in known))
        self.assertEqual(sum(row["measured"] for row in rows["mixed-none-c512"]),
                         sum(row["time_s"] >= 10.0 for row in rows["mixed-none-c512"]))
        self.assertTrue(all(row["issue_s"] < 50.0 for row in result["requests"]))


    @unittest.skipIf(importlib.util.find_spec("matplotlib") is None, "matplotlib is not installed")
    def test_the_distributions_samples(self):
        """Figures.slowdowns: P after the thoughts both (P / P*: every arm) completed; a session of the warm-up left out."""
        def run_data(arm: str, slowdown: float, cut: int | None) -> figures.RunData:
            early = make_session(5, 1.0, self.SIZES, slowdown, self.MU_MS)
            early[0]["phase"] = "warmup"
            turns = [*early, *make_session(6, 12.0, self.SIZES, slowdown, self.MU_MS, cut=cut)]
            rows = series.turn_rows(turns, 1e3, 1.1e3, self.effort)
            run = figures.RunData(arm, arm, 512, 0.4, "r0.4", 0, 10.0, [1, 1], None, 1.0)
            run.requests = {(row["session"], row["turn"]): {"phase": row["phase"], **{key: row.get(key) for key in
                                                                                      figures.REQUEST_FIELDS}} for row in rows}
            return run
        drawn = figures.Figures([run_data("separate-none", 2.0, None), run_data("mixed-none", 3.0, 2)], "a test",
                                Path("unused"), "separate-none")
        values = drawn.slowdowns(512, 0.4)
        self.assertEqual({name: {arm: len(sample) for arm, sample in arms.items()} for name, arms in values.items()},
                         {"p_ratio": {"separate-none": 3 + 4, "mixed-none": 3 + 2},
                          "P_ratio": {"separate-none": 1, "mixed-none": 1},
                          "p_vs_reference": {"mixed-none": 3 + 2}, "P_vs_reference": {"mixed-none": 1}})
        for name, arm, expected in (("P_ratio", "separate-none", 2.0), ("P_ratio", "mixed-none", 3.0),
                                    ("P_vs_reference", "mixed-none", 1.5), ("p_vs_reference", "mixed-none", 1.5)):
            for value in values[name][arm]:
                self.assertAlmostEqual(value, expected, places=3)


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
        write_fits(self.root / "e1" / "small" / "fits.csv")   # <results>/../e1/small, as on the node
        text = summarize.summarize_campaign(campaign_dir, work_weight=100.0)
        for section in ("LATENCY", "SLO AND FRONT", "GOODPUT", "MECHANISM", "PAIRED BOOTSTRAP", "NOT MEASURED: none",
                        "FAILURES: 0", "f from E1's W fit", "TRAJECTORIES: ", "best-effort LLM share", "THOUGHTS: ",
                        "PAIRED TRAJECTORIES vs separate-none"):
            self.assertIn(section, text)
        self.check_trajectory_tables(campaign_dir, {"separate-none-c8": separate, "mixed-atom-f0.9-t200-c8": mixed})
        self.assertIn("separate-none-c8", text)
        self.assertTrue((campaign_dir / "runs.csv").exists())
        self.assertNotIn("no forwards in the window", text)
        self.assertRegex(text, r"mixed-atom-f0.9-t200-c8 +12 s0: no decision logged")   # the fake engine has no delayer
        self.assertNotRegex(text, r"separate-none-c8 +12 s0: no decision logged")
        # The same with the port's decisions in the step log: held 2 passes of 3, at 5 ms a pass.
        engine_dir = campaign_dir / "T-D2-mixed-atom-f0.9-t200-c8-1"
        run = json.loads((engine_dir / "records.jsonl").read_text().splitlines()[-1])
        first_ms, last_ms = run["warmup_end_ns"] / 1e6, run["measured_end_ns"] / 1e6
        passes = [(first_ms + 5 * index, index % 3 == 2, "fill" if index % 3 == 2 else "delay")
                  for index in range(int((last_ms - first_ms) / 5))]
        with (engine_dir / "plugin_logs" / "steplog" / "rank0.jsonl").open("a") as step_log:
            step_log.writelines(json.dumps(record) + "\n" for record in decisions(*passes))
        text = summarize.summarize_campaign(campaign_dir, work_weight=100.0)
        self.assertRegex(text, r"mixed-atom-f0.9-t200-c8 +12 s0: 5\d holds, 2/2/2/2 passes, 10/10/10/10 ms, 5 ms/pass, interval 0\.0%, "
                               r"held 6\d\.\d%, cap 0\.0%, fill 5\d; turns ")
        with (campaign_dir / "runs.csv").open() as source:
            by_arm = {row["arm"]: row for row in csv.DictReader(source)}
        self.assertEqual((by_arm["separate-none-c8"]["d_holds"], json.loads(
            by_arm["mixed-atom-f0.9-t200-c8"]["d_hold_passes"])["p99"]), ("", 2))
        with (campaign_dir / "digest.csv").open() as source:
            digest = {row["arm"]: row for row in csv.DictReader(source)}
        self.assertEqual(list(digest), ["mixed-atom-f0.9-t200-c8", "separate-none-c8"])
        self.assertEqual(digest["separate-none-c8"]["dttft"], "0")   # the reference against itself
        self.assertEqual((digest["separate-none-c8"]["share3"], digest["separate-none-c8"]["over"]), ("", "0"))   # 2 replicas
        self.assertGreater(float(digest["mixed-atom-f0.9-t200-c8"]["held"]), 0)
        self.assertAlmostEqual(float(digest["separate-none-c8"]["ttft50"]),
                               json.loads(by_arm["separate-none-c8"]["m_ttft_s"])["p50"] * 1e3, delta=0.1)
        self.check_series(campaign_dir, {name.removeprefix("T-D2-"): turns for name, turns in arms.items()})
        self.check_figures(campaign_dir)

    def check_series(self, campaign_dir: Path, turns_by_arm: dict[str, list[dict]]) -> None:
        """requests.csv against the turn logs: every turn issued before the window closes; series.csv's curves."""
        with (campaign_dir / "requests.csv").open() as source:
            requests = list(csv.DictReader(source))
        with (campaign_dir / "series.csv").open() as source:
            rows = list(csv.DictReader(source))
        end_s = PACING["warmup_s"] + PACING["measured_s"]
        for arm, turns in turns_by_arm.items():
            kept = {(turn["session"], turn["turn"]): turn for turn in turns if turn["issue_us"] < end_s * 1e6}
            own = {(int(row["session"]), int(row["turn"])): row for row in requests if row["arm"] == arm}
            self.assertEqual(set(own), set(kept))
            for key, turn in kept.items():
                values = metrics.turn_metrics(turn)
                if turn["status"] == "completed":
                    self.assertAlmostEqual(float(own[key]["e2e"]), values["e2e_s"] * 1e3, places=6)
                    self.assertGreater(float(own[key]["P_star"]), 0)
                    if values["tpot_s"] is not None:
                        self.assertAlmostEqual(float(own[key]["tpot"]), values["tpot_s"] * 1e3, places=6)
            curve = [row for row in rows if row["arm"] == arm]
            self.assertEqual(len(curve), series.POINTS)
            for name in ("tpot", "e2e", "gap_mean", "gap_p99", "p_ratio", "P_ratio", "payload", "P_vs_reference"):
                self.assertTrue(any(row[name] for row in curve), name)

    def check_figures(self, campaign_dir: Path) -> None:
        """Every figure of the campaign but those over its loads (it has one) and, without delayed pairs, the holds'."""
        with contextlib.redirect_stdout(io.StringIO()):
            runs = figures.load_runs(campaign_dir)
        self.assertEqual([(run.arm, run.family, run.c, run.load) for run in runs],
                         [("mixed-atom-f0.9-t200", "atom", 8, "r12"), ("separate-none", "separate-none", 8, "r12")])
        self.assertTrue(all(len(run.turns) > 20 and len(run.shares) == 3 for run in runs))
        self.assertGreater(sum(turn["held_ms"] for turn in runs[0].turns.values()), 0)
        self.assertTrue(all(len(run.series["time_s"]) == series.POINTS and len(run.requests) >= len(run.turns)
                            for run in runs))
        if importlib.util.find_spec("matplotlib") is None:
            return
        with contextlib.redirect_stdout(io.StringIO()):
            figures.Figures(runs, "a test", campaign_dir / "figures", "separate-none").draw()
        self.assertEqual({path.stem for path in (campaign_dir / "figures").glob("*.png")},
                         {"active_sessions", "prefill_overlap", "hold_vs_ttft", "ttft_vs_gap", "ttft_by_new_tokens",
                          "ttft_distribution", "gap_distribution", "tpot_distribution", "e2e_distribution",
                          "requests_tpot_c8", "requests_e2e_c8", "latency_over_time_c8", "recent_trajectory_thoughts_c8",
                          "recent_trajectory_cumulative_c8", "thought_slowdown_distribution",
                          "payload_slowdown_distribution", "trajectory_vs_reference_c8",
                          "thought_vs_reference_distribution", "payload_vs_reference_distribution"})
        # A campaign whose summary was not written: the figures of the logs alone.
        (campaign_dir / "requests.csv").unlink()
        (campaign_dir / "series.csv").unlink()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            figures.Figures(figures.load_runs(campaign_dir), "a test", campaign_dir / "bare", "separate-none").draw()
        self.assertEqual({path.stem for path in (campaign_dir / "bare").glob("*.png")},
                         {"active_sessions", "prefill_overlap", "hold_vs_ttft", "ttft_vs_gap", "ttft_by_new_tokens",
                          "ttft_distribution", "gap_distribution", "tpot_distribution", "e2e_distribution"})
        self.assertIn("lacks 2 of 2 runs", output.getvalue())

    def test_sarathi_tcp_slo_end_to_end(self):
        self.assertEqual(self.run_campaign("planned")["not_finished"], [])
        campaign_dir = self.results / "planned"
        write_fits(self.root / "e1" / "small" / "fits.csv", batching="mixed")
        self.assertIn("T-D2-mixed-tcpslo-s5000-c8", [name for name, _ in self.launcher.fakes])
        text = summarize.summarize_campaign(campaign_dir, work_weight=100.0)
        self.assertRegex(text, r"mixed-tcpslo-s5000-c8 +12 s0: FAIL plans: no pass with every replica's plan")
        # The fake engine plans nothing: the plans of the forwards it ran, held every fifth pass without a chunk, replica
        # 1's other than replica 0's at two passes of the window.
        engine_dir = campaign_dir / "T-D2-mixed-tcpslo-s5000-c8-1"
        run = json.loads((engine_dir / "records.jsonl").read_text().splitlines()[-1])
        paths = [engine_dir / "plugin_logs" / "steplog" / f"rank{rank}.jsonl" for rank in range(2)]
        steps = [[row for row in map(json.loads, path.read_text().splitlines()) if row["record"] == "step"]
                 for path in paths]
        window = [step["forward_ct"] for step in steps[0]
                  if run["warmup_end_ns"] <= step["launch_ns"] < run["measured_end_ns"]]
        chunked = {step["forward_ct"] for rows in steps for step in rows if step["chunks"]}
        for rank, path in enumerate(paths):
            with path.open("a") as step_log:
                for step in steps[rank]:
                    forward = step["forward_ct"]
                    held = forward % 5 == 0 and forward not in chunked
                    step_log.write(json.dumps({
                        "record": "delayer_decision", "time_ns": step["launch_ns"], "allow": not held,
                        "reason": "delay" if held else "deadline" if forward in chunked else "", "prefillable": "mixed",
                        "forward_ct": forward, "decode_kv": [100] * step["decodes"],
                        "planned": [[chunk["prefix_tokens"], chunk["chunk_tokens"]] for chunk in step["chunks"]],
                        "predicted_ms": 1e3 * ITERATION_S + (rank == 1 and forward in (window[3], window[8])),
                        "plan_ms": 0.1, "pass_ms": 0.3}) + "\n")
        text = summarize.summarize_campaign(campaign_dir, work_weight=100.0)
        self.assertRegex(text, r"mixed-tcpslo-s5000-c8 +12 s0: \d+ holds, .*, cap \d+\.\d%, .*deadline \d+")
        plans = text[text.index("PLANS ("):text.index("PAIRED BOOTSTRAP")]
        self.assertRegex(plans, rf"mixed-tcpslo-s5000-c8 +12 s0: plans: {len(window)} passes, DIFFERENT on 2 "
                                r"replicas; \d+ with chunks, 100\.0% run as planned")
        self.assertRegex(plans, r" FAIL plans: the replicas' differ at 2 passes, first at forward "
                                rf"{window[3]}\n")
        self.assertRegex(plans, r" refit: not computed \(")
        self.assertNotIn("mixed-none-c8", plans)
        # Apart too, in a file small enough to leave the node.
        self.assertEqual((campaign_dir / "plans.txt").read_text().strip(), plans.strip())
        # The campaign's own reference arm, in the summary, the digest and the figures.
        self.assertIn("PAIRED BOOTSTRAP vs mixed-none ", text)
        self.assertIn("PAIRED TRAJECTORIES vs mixed-none ", text)
        with (campaign_dir / "digest.csv").open() as source:
            digest = {row["arm"]: row for row in csv.DictReader(source)}
        self.assertEqual(digest["mixed-none-c8"]["dttft"], "0")
        self.assertNotEqual(digest["mixed-tcpslo-s5000-c8"]["dttft"], "")
        with contextlib.redirect_stdout(io.StringIO()):
            runs = figures.load_runs(campaign_dir)
        self.assertEqual([(run.arm, run.family) for run in runs],
                         [("mixed-none", "mixed-none"), ("mixed-tcpslo-s5000", "tcpslo-s5000")])
        self.assertTrue(all(run.family in figures.STYLES for run in runs))
        if importlib.util.find_spec("matplotlib") is not None:
            drawn = figures.Figures(runs, "a test", campaign_dir / "figures", "mixed-none")
            held, added = drawn.paired(runs[1].arm, 8, 12)
            self.assertGreater(held, 0)
            self.assertIsNotNone(added)

    def check_trajectory_tables(self, campaign_dir: Path, turns_by_arm: dict[str, list[dict]]) -> None:
        """The agentic metrics' CSVs against the turn logs: every measured turn a thought, the trajectories those
        arriving in the window, their spans the turns' issues and last tokens."""
        with (campaign_dir / "thoughts.csv").open() as source:
            thoughts = list(csv.DictReader(source))
        with (campaign_dir / "trajectories.csv").open() as source:
            ends = list(csv.DictReader(source))
        start, stop = PACING["warmup_s"], PACING["warmup_s"] + PACING["measured_s"]
        planned = {session.pool_index: len(session.turns) for session in e3_sessions.load_pool(WORKLOAD)}
        for arm, turns in turns_by_arm.items():
            by_key = {(turn["session"], turn["turn"]): turn for turn in turns}
            rows = {(int(row["session"]), int(row["j"])): row for row in thoughts if row["arm"] == arm}
            measured = {key for key, turn in by_key.items() if turn["phase"] == "measured"}
            self.assertTrue(measured <= set(rows), measured - set(rows))
            started = {turn["session"] for turn in turns if start <= turn["arrival_s"] < stop}
            members = [row for row in ends if row["arm"] == arm]
            self.assertEqual({int(row["session"]) for row in members}, started)
            self.assertTrue(any(int(row["completed"]) == int(row["n"]) for row in members))
            for row in members:
                session, count = int(row["session"]), int(row["completed"])
                self.assertEqual(int(row["n"]), planned[by_key[(session, 0)]["pool_index"]])
                self.assertLessEqual(int(row["common"]), count)
                if not count:
                    continue
                last = by_key[(session, count - 1)]
                self.assertAlmostEqual(float(row["C_end"]), (last["issue_us"] + last["token_us"][-1]
                                                             - by_key[(session, 0)]["issue_us"]) / 1e3, places=6)
                self.assertAlmostEqual(float(row["P_end"]), sum(by_key[(session, j)]["token_us"][-1]
                                                                for j in range(count)) / 1e3, places=6)
            for (session, j), row in rows.items():
                turn = by_key[(session, j)]
                self.assertEqual((int(row["h"]), int(row["iota"]), int(row["o"])),
                                 (turn["cached_tokens"], turn["new_tokens"], turn["output_tokens"]))
                self.assertAlmostEqual(float(row["f"]), lone_prefill(turn["new_tokens"], turn["cached_tokens"], 512))
                self.assertEqual(row["P"] != "", session in started)

    def test_a_pilot_then_a_campaign_from_it(self):
        measured = metrics.load_metrics

        def overloaded_past_5(turns, run, *arguments):
            return {**measured(turns, run, *arguments), "overloaded": run["rate"] > 5}

        outcome = self.run_campaign("pilot")
        self.assertEqual(outcome["not_finished"], [])
        pilot = json.loads((self.results / "pilot" / "pilot.json").read_text())
        entry = pilot["engines"]["T-D2-separate-none-c8"]
        self.assertEqual(entry["history"], [[4.0, 1.0], [8.0, 1.0], [16.0, 1.0]])   # the fake holds every load
        self.assertEqual((entry["outcome"], pilot["knee_rate"]), ("above_max", None))
        with self.assertRaises(AssertionError):   # no knee: the campaign from the pilot refuses to start
            self.run_campaign("after")
        (self.results / "pilot").rename(self.results / "pilot-1")
        with mock.patch.object(metrics, "load_metrics", overloaded_past_5):
            self.run_campaign("pilot")
        pilot = json.loads((self.results / "pilot" / "pilot.json").read_text())
        entry = pilot["engines"]["T-D2-separate-none-c8"]
        self.assertEqual([value for _, value in entry["history"]], [1.0, 0.0, 0.0])   # 4 held, 8 not, then 5.66 not
        self.assertEqual((entry["outcome"], pilot["knee_rate"], pilot["highest_knee_rate"]), ("bracketed", 4.0, 4.0))
        self.assertAlmostEqual(entry["bracket"][1], 4 * 2 ** 0.5)
        self.assertAlmostEqual(pilot["t_dec_s"], ITERATION_S, delta=0.003)
        pilot.update(knee_rate=6.0, highest_knee_rate=8.0, reference_ttft_s=0.04, reference_tpot_s=0.01)
        (self.results / "pilot" / "pilot.json").write_text(json.dumps(pilot))
        outcome = self.run_campaign("after")
        self.assertEqual(outcome["not_finished"], [])
        steps = e2_run.read_steps(self.results / "after")
        self.assertEqual([(step["run"], step["rate"]) for step in steps],
                         [("L0.5-s0", 3.0), ("L0.5-s1", 3.0), ("H1-s0", 8.0), ("H1-s1", 8.0)])
        records = [json.loads(line) for line in
                   (self.results / "after" / "T-D2-separate-none-c8-1" / "records.jsonl").read_text().splitlines()]
        runs = [record for record in records if record["record"] == "run"]
        self.assertTrue(all(record["t_dec_s"] == pilot["t_dec_s"] for record in runs))
        self.assertTrue(all(record["reference_tpot_s"] == 0.01 for record in runs))
        text = summarize.summarize_campaign(self.results / "after")
        self.assertIn("pilot: knee 6", text)
        pilot_text = summarize.summarize_campaign(self.results / "pilot")
        self.assertIn("PILOT: knee 6", pilot_text)   # the pilot.json edited above
        self.assertIn("T-D2-separate-none-c8: bracketed, knee 4; λ → 4 → held, 8 → OVERLOADED, 5.657 → OVERLOADED",
                      pilot_text)
        # Run again after another pilot, the campaign refuses its finished runs, of the same names but other loads.
        pilot.update(knee_rate=5.0)
        (self.results / "pilot" / "pilot.json").write_text(json.dumps(pilot))
        with self.assertRaisesRegex(AssertionError, "2 finished runs of another load or window"):
            self.run_campaign("after")
        # So does a pilot beside the steps of the one that searched an attainment.
        steps_path = self.results / "pilot" / "steps.jsonl"
        old = [{key: value for key, value in step.items() if key != "load"} for step in e2_run.read_steps(steps_path.parent)]
        steps_path.write_text("".join(json.dumps(step) + "\n" for step in old))
        with self.assertRaisesRegex(AssertionError, "searched an attainment"):
            self.run_campaign("pilot")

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
        self.assertIn("fits.csv not found), so no p*", text)   # no E1 results: the sections without p*
        self.assertIn("THOUGHTS: ", text)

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
