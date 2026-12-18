"""agentic_prefill/e1 (plan.py, run.py, summarize.py): the plans of e1.yaml's campaigns; a small campaign against
tests/fake_engine.py on one layout of 2 replicas, replica 0 active, both batchings (the fake's separate batching for
the separate engines), every event placed at its forward by the forward gate, a rerun that starts no engine, and its
summary end to end; the summary on a synthetic campaign whose step rows follow a known cost model, which the fits,
H1 and H1b must recover. CPU only; needs aiohttp and yaml; from the repository root:
    python3 -m pytest -q tests/test_agentic_e1.py
"""
import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fake_engine import FakeEngine  # noqa: E402

from agentic_prefill.e1 import plan as e1_plan  # noqa: E402
from agentic_prefill.e1 import run as e1_run  # noqa: E402
from agentic_prefill.e1 import summarize  # noqa: E402
from agentic_prefill.e2 import run as e2_run  # noqa: E402
from client import engine  # noqa: E402

ITERATION_S = 0.004
NEW_TOKENS, CACHED_TOKENS, DECODES, DECODE_CONTEXT = 20, 100, 2, 50
PACING = {"settle_iterations": 4, "baseline_iterations": 6, "gap_iterations": 4, "tail_iterations": 2,
          "phantom_settle_iterations": 2, "phantom_iterations": 6, "phantoms_per_run": 2,
          "server_warmup_injections": 1, "send_lead_s": 0.0, "min_send_lead_iterations": 4, "step_log_poll_s": 0.001,
          "engine_wait_timeout_s": 20, "run_attempts": 2}
CONFIG = {
    "model_path": "test/model",
    "layouts": {"T-D2": {"attn_dp_size": 2, "tp_size": 4, "ep_size": 4}},   # attention TP 2
    "active_rank": 0,
    "campaigns": {"test": {"layouts": ["T-D2"], "batching": ["mixed", "separate"], "chunk_tokens": [4, 16],
                           "decodes": [DECODES], "decode_context_tokens": [DECODE_CONTEXT],
                           "new_tokens": [NEW_TOKENS], "cached_tokens": [0, CACHED_TOKENS],
                           "phantom_cached_tokens": [CACHED_TOKENS], "injections_per_run": 2}},
    "pacing": PACING,
    "engine": {"server_flags": {"max_running_requests": 64}, "mem_fraction_static": None,
               "mem_fraction_static_by_engine": {}, "require_tuned_moe": False},
    "estimates": {"iteration_s": 0.02, "prefill_token_s": 0.0001, "engine_start_s": 240, "run_overhead_s": 20},
    "analysis": {"epsilons": [0.1, 0.25, 0.5], "gap_target_factor": 5, "ttft_slo_base_s": 1.0,
                 "ttft_slo_per_token_ms": 0.5},
}
NODE = {"name": "test-node", "moe_config_dir": "/nonexistent/moe_configs"}


class FakeLauncher:
    """run.py's Launcher on fake engines: one per start, its chunk budget the engine's c, separate batching for a
    separate engine."""

    def __init__(self, campaign_plan: e1_plan.Plan, gate_dir: Path):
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
        assert {name: engine_config["server_flags"][name] for name in ("tp_size", "attn_dp_size", "ep_size")} \
            == CONFIG["layouts"][spec.layout]
        command, _ = engine.build_server_command(engine_config, platform_config, load_name, run_dir)
        assert ("--enable-mixed-chunk" in command) == mixed and "--max-total-tokens" not in command, command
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


class E1PlanTest(unittest.TestCase):
    def test_the_smoke_campaign(self):
        smoke = e1_plan.plan(e1_plan.read_config(), "smoke")
        self.assertEqual([spec.name for spec in smoke.engines], ["S-D4-mixed-c512-B8"])
        self.assertEqual([run.name for run in smoke.runs["S-D4-mixed-c512-B8"]],
                         ["warmup", "P2000-K0-B8-Kd16384", "P2000-K49152-B8-Kd16384", "phantom-K49152-B8-Kd16384"])
        warmup, phantom = smoke.runs["S-D4-mixed-c512-B8"][0], smoke.runs["S-D4-mixed-c512-B8"][-1]
        self.assertEqual((warmup.kind, warmup.new_tokens, warmup.cached_tokens, warmup.events),
                         ("warmup", 2000, 49152, 2))
        self.assertEqual((phantom.kind, phantom.events, phantom.phantom_max_new_tokens), ("phantom", 1, 1 + 4 + 64))

    def test_the_small_campaign(self):
        small = e1_plan.plan(e1_plan.read_config(), "small")
        names = [spec.name for spec in small.engines]
        self.assertEqual(names, ["S-D4-mixed-c64-B8", "S-D4-mixed-c512-B8", "S-D4-mixed-c2048-B8",
                                 "S-D4-separate-c64", "S-D4-separate-c512", "S-D4-separate-c2048"])
        measured = [run for runs in small.runs.values() for run in runs if not run.warmup]
        self.assertEqual(sum(run.kind == "injection" for run in measured), 48)
        self.assertEqual(sum(run.kind == "phantom" for run in measured), 3)
        self.assertEqual({run.engine for run in measured if run.kind == "phantom"}, {"S-D4-mixed-c64-B8"})
        self.assertTrue(all(runs[0].warmup and sum(run.warmup for run in runs) == 1 for runs in small.runs.values()))
        for spec in small.engines:
            # SGLang counts a mixed batch's decodes against its budget.
            budget = spec.chunk_tokens + (8 if spec.batching == "mixed" else 0)
            self.assertEqual(spec.chunk_budget_per_replica, budget, spec.name)
            self.assertEqual(spec.load_flags(), {"chunked_prefill_size": 4 * budget,
                                                 "enable_mixed_chunk": spec.batching == "mixed"}, spec.name)
            for run in small.runs[spec.name]:
                self.assertLessEqual(run.population_max_new_tokens, 4096, (spec.name, run.name))
                self.assertEqual(run.chunks_per_prefill,
                                 0 if run.kind == "phantom" else math.ceil(run.new_tokens / spec.chunk_tokens))
        # c = 64's most demanding run: P4000-K65536, 3 injections of 63 chunks, period 63 + 24: population
        # max_new_tokens 16 + 32 + 3 x 87 + 16 + 128 = 453; 8 x (16,384 + 453) + 8, then 65,536 + 4,000 + 1, one page.
        self.assertEqual(e1_plan.capacity_tokens(small.runs["S-D4-mixed-c64-B8"]), 8 * (16384 + 453) + 8 + 69537 + 1)
        self.assertEqual(e1_plan.capacity_tokens(small.runs["S-D4-separate-c2048"]), 8 * (16384 + 270) + 8 + 69537 + 1)
        self.assertEqual(e1_plan.chunk_split(2000, 512), [512, 512, 512, 464])
        self.assertEqual(e1_plan.chunk_split(2000, 2048), [2000])
        self.assertIn("51 measured runs (48 injection, 3 phantom)", e1_plan.describe(small))


class E1RunTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.config_path = self.directory / "e1.yaml"
        self.config_path.write_text(yaml.safe_dump(CONFIG))
        self.plan = e1_plan.plan(CONFIG, "test")
        self.results_dir = self.directory / "results"
        (self.directory / "gates").mkdir()
        self.fake_launcher = FakeLauncher(self.plan, self.directory / "gates")

    def run_campaign(self) -> dict:
        return e1_run.run_campaign("test", self.config_path, self.results_dir, self.fake_launcher.launcher(), NODE)

    def test_campaign_and_its_summary(self):
        outcome = self.run_campaign()
        self.assertEqual(outcome, {"finished": 9, "total": 9, "not_finished": []})   # 4 engines x 2 K, 1 phantom
        self.assertEqual(self.fake_launcher.checked_models, ["test/model"])
        campaign_dir = self.results_dir / "test"
        engine_dirs = sorted(path.parent for path in campaign_dir.glob(f"*/{e1_run.RECORDS_FILE}"))
        self.assertEqual([path.name for path in engine_dirs], sorted(f"{spec.name}-1" for spec in self.plan.engines))
        phantom_length = 1 + PACING["phantom_settle_iterations"] + PACING["phantom_iterations"]
        for engine_dir in engine_dirs:
            spec = next(spec for spec in self.plan.engines if engine_dir.name == f"{spec.name}-1")
            records = read_records(engine_dir / e1_run.RECORDS_FILE)
            self.assertEqual(records[0]["record"], "engine")
            self.assertEqual((records[0]["active_rank"], records[0]["kv_need_tokens"]),
                             (0, e1_plan.capacity_tokens(self.plan.runs[spec.name])))
            runs = [record for record in records if record["record"] == "run"]
            self.assertEqual([run["name"] for run in runs], [run.name for run in self.plan.runs[spec.name]])
            active = step_rows(engine_dir, 0)
            # Replica 1 holds no request: no chunk, no decode, IDLE forwards in lockstep.
            idle = step_rows(engine_dir, 1)
            self.assertEqual(sorted(idle), sorted(active))
            self.assertTrue(all(not row["chunks"] and row["decodes"] == 0 for row in idle.values()))
            for run in runs:
                events = [record for record in records if record["record"] in ("injection", "phantom")
                          and record["run"] == run["name"]]
                self.assertEqual(len(events), run["events"])
                self.assertEqual(run["late_events"], 0)
                self.assertEqual((run["batching"], run["chunk_tokens"], run["population"]),
                                 (spec.batching, spec.chunk_tokens, [DECODES, DECODE_CONTEXT]))
                self.assertGreaterEqual(run["base_forward_ct"] - run["settled_forward_ct"] - 1,
                                        PACING["baseline_iterations"])
                for record in events:
                    self.assertEqual(record["rank"], 0)
                    self.assertEqual(record["target_forward_ct"],
                                     run["base_forward_ct"] + record["index"] * run["period"])
                    self.assertGreater(record["target_forward_ct"], record["send_forward_ct"])
                    self.assertEqual(record["late_forwards"], 0)
                    if record["record"] == "phantom":
                        self.assertEqual(record["admission_forward_ct"], record["target_forward_ct"])
                        self.assertEqual(record["last_decode_forward_ct"],
                                         record["admission_forward_ct"] + phantom_length - 1)
                        self.assertEqual(record["meta_info"]["completion_tokens"], phantom_length)
                        self.assertTrue(all(active[forward]["decodes"] == DECODES + 1 for forward in range(
                            record["admission_forward_ct"] + 1, record["last_decode_forward_ct"] + 1)))
                        continue
                    sizes = e1_plan.chunk_split(NEW_TOKENS, spec.chunk_tokens)
                    self.assertEqual(record["chunks"], [
                        [record["target_forward_ct"] + index, record["cached_tokens"] + sum(sizes[:index]), size]
                        for index, size in enumerate(sizes)])
                    self.assertTrue(record["expected_chunks"])
                    self.assertEqual(record["cached_tokens"], run["cached_tokens"])
                    # Mixed: the decodes ride along each chunk; separate: the chunk runs alone.
                    self.assertEqual({active[forward]["decodes"] for forward, _, _ in record["chunks"]},
                                     {DECODES if spec.batching == "mixed" else 0})
        steps = e2_run.read_steps(campaign_dir)
        self.assertEqual(len(steps), 9)
        self.assertTrue(all(step["status"] == "finished" for step in steps))
        for name in ("e1.yaml", "engine.yaml", "checkout.txt", "plan.json"):
            self.assertTrue((campaign_dir / name).exists(), name)
        self.assertFalse((campaign_dir / "failures.jsonl").exists())
        # A rerun finds every run finished and starts no engine.
        starts = len(self.fake_launcher.fakes)
        self.assertEqual(self.run_campaign()["finished"], 9)
        self.assertEqual(len(self.fake_launcher.fakes), starts)

        # The summary, end to end (the fake's intervals jitter: identities only).
        summary = summarize.summarize_campaign(campaign_dir)
        self.assertEqual(summary.problems, [])
        self.assertEqual(len(summary.runs), 9)
        self.assertEqual(len(summary.injections), 8 * 2)
        self.assertEqual(len(summary.cells), 8)
        for injection in summary.injections:
            row = injection.row
            if row["batching"] == "mixed":
                self.assertAlmostEqual(row["ttft_ms"], row["n_chunks"] * row["T_dec_ms"] + row["W_ms"], places=6)
                self.assertEqual(row["tbt_n"], row["n_chunks"] + 2)   # the forward before, each chunk's, the next
                self.assertEqual(row["chunks_decodes_ride_along"], row["n_chunks"])
                self.assertAlmostEqual(row["W_gpu_ms"], 0.0)          # the fake's GPU time is 1 ms per forward
            else:
                self.assertAlmostEqual(row["ttft_ms"], row["W_ms"], places=6)
                self.assertEqual(row["tbt_n"], 2)                     # the forward before, then the whole prefill
                self.assertGreater(row["tbt_max_ms"], row["ttft_ms"])
                self.assertEqual(row["chunks_decodes_ride_along"], 0)
                self.assertAlmostEqual(row["W_gpu_ms"], row["n_chunks"] * 1.0)
            self.assertEqual(row["n_chunks"], len(e1_plan.chunk_split(NEW_TOKENS, row["c"])))
            self.assertEqual(row["sample"], summarize.SAMPLE)
        self.assertEqual(len(summary.phantoms), 2)
        self.assertTrue(all(row["n_forwards"] == PACING["phantom_iterations"] for row in summary.phantoms))
        for run, t_dec in summary.t_decs.items():
            self.assertGreaterEqual(t_dec["T_dec_baseline_n"], PACING["baseline_iterations"] - 2, run)
            self.assertGreater(t_dec["T_dec_n"], t_dec["T_dec_baseline_n"], run)
        self.assertEqual({(group, kind) for group, kind in summary.fits},
                         {(("mixed", 2, 50), "W"), (("mixed", 2, 50), "chunk"),
                          (("separate", 2, 50), "W"), (("separate", 2, 50), "chunk")})
        self.assertEqual(summary.phantom_fits[(2, 50)]["reason"], "1 K measured, 2 needed")
        self.assertEqual(len(summary.h1), 2 * 3)   # mixed only: 2 K x 3 epsilons
        self.assertEqual([row["K"] for row in summary.h1b], [None])   # no K >= 32k in the fake grid
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            summarize.main([str(campaign_dir)])
        text = output.getvalue()
        self.assertEqual(text, (campaign_dir / "summary.txt").read_text())
        for name in ("chunks.csv", "injections.csv", "cells.csv", "phantoms.csv", "fits.csv", "h1.csv"):
            self.assertTrue((campaign_dir / name).exists(), name)
        self.assertIn("9 of 9 planned measured runs summarized (8 injection, 1 phantom)", text)
        self.assertIn(f"sample: every chunk forward of every measured injection (n = "
                      f"{2 * 2 * (5 + 2) * 2} chunk forwards, 16 injections)", text)
        self.assertIn("not sampled or traced forwards", text)
        self.assertIn("separate B2 Kd50: the decodes wait for every chunk's whole forward", text)
        self.assertNotIn("failures", text)
        self.assertNotIn("not measured:", text)


# ----------------------------------------------------------------------------------------------- the summary


TRUE = {"a": 2.0, "gamma": 0.04, "delta": 2e-6, "eta": 1e-6}   # ms, ms/token, ms/token pair, ms/cached token
SEPARATE = {**TRUE, "a": 25.0}   # a separate chunk forward's whole time: the decodes do not ride along
T_DEC = 20.0
AFTER_EVENT_MS = 3.0             # the two forwards after an event: not clean, so not in T_dec
PHANTOM = {"a": 0.5, "eta": 2e-5}
GPU_SHARE = 0.9                  # the device timer's GPU time, as a share of the interval
SYNTH_CAMPAIGN = {"layouts": ["T-D2"], "batching": ["mixed", "separate"], "chunk_tokens": [64, 512, 2048],
                  "decodes": [8], "decode_context_tokens": [16384], "new_tokens": [1000, 2000],
                  "cached_tokens": [0, 32768, 65536], "phantom_cached_tokens": [16384, 65536], "injections_per_run": 2}
LATE = ("T-D2-mixed-c512-B8", "P2000-K32768-B8-Kd16384")      # its second injection runs a forward late
MISSING = ("T-D2-separate-c2048", "P2000-K65536-B8-Kd16384")  # failed, never measured
RESTARTED = "T-D2-mixed-c512-B8"                              # its first start failed


def true_delta(coefficients: dict, size: int, prefix: int) -> float:
    return (coefficients["a"] + coefficients["gamma"] * size + coefficients["delta"] * size * (prefix + size / 2)
            + coefficients["eta"] * prefix)


class SyntheticLog:
    """The active rank's step log of one engine start, forward by forward, its result times from the intervals."""

    def __init__(self):
        self.forward_ct, self.result_ns, self.lines = 0, 10 ** 12, []
        self.after_event = 0   # decode forwards left at T_DEC + AFTER_EVENT_MS
        self.clean = 0         # decode forwards at T_DEC since the last count_clean()

    def forward(self, interval_ms: float, decodes: int, chunks: list[dict] = ()) -> int:
        self.forward_ct += 1
        self.result_ns += round(interval_ms * 1e6)
        self.lines.append({"record": "step", "rank": 0, "forward_ct": self.forward_ct,
                           "launch_ns": self.result_ns - 10 ** 6, "result_ns": self.result_ns, "decodes": decodes,
                           "decode_kv_tokens": 0, "chunks": list(chunks)})
        self.lines.append({"record": "device_time", "forward_ct": self.forward_ct, "gpu_ms": GPU_SHARE * interval_ms,
                           "category": "decode"})
        return self.forward_ct

    def decode(self, decodes: int) -> int:
        if self.after_event:
            self.after_event -= 1
            return self.forward(T_DEC + AFTER_EVENT_MS, decodes)
        self.clean += 1
        return self.forward(T_DEC, decodes)


def synthetic_run(log: SyntheticLog, spec, run: e1_plan.RunSpec, warmup_scale: float = 1.0) -> tuple[list[dict], int]:
    """One run's forwards on the log and its records (run.py's), the chunk forwards' intervals from TRUE (mixed:
    T_DEC + Δ) or SEPARATE (the whole forward), a phantom's decode forwards at T_DEC + PHANTOM's Δ; returns the
    records and the run's count of clean decode-only forwards."""
    decodes, mixed = run.decodes, spec.batching == "mixed"
    first_forward_ct = log.forward_ct + 1
    log.forward(T_DEC, 0, [{"rid": f"population-{index}", "prefix_tokens": run.decode_context_tokens - 1,
                            "chunk_tokens": 1} for index in range(decodes)])
    for _ in range(run.settle_iterations):
        log.decode(decodes)
    settled = log.forward_ct
    base = settled + run.baseline_iterations + 1
    log.clean = 0
    events = []
    for index in range(run.events):
        target = base + index * run.period
        late = int((spec.name, run.name) == LATE and index == 1)
        while log.forward_ct < target - 1 + late:
            log.decode(decodes)
        rid = f"{run.name}-{index:08d}"
        record = {"run": run.name, "index": index, "rank": 0, "rid": rid, "cached_tokens": run.cached_tokens,
                  "target_forward_ct": target, "send_forward_ct": target - 6, "send_ns": 0, "response_ns": 0,
                  "late_forwards": late}
        if run.kind == "phantom":
            admission = log.forward(T_DEC + 1.0, decodes, [{"rid": rid, "prefix_tokens": run.cached_tokens - 1,
                                                             "chunk_tokens": 1}])
            for _ in range(run.phantom_max_new_tokens - 1):
                log.forward(T_DEC + PHANTOM["a"] + PHANTOM["eta"] * run.cached_tokens, decodes + 1)
            record.update(record="phantom", max_new_tokens=run.phantom_max_new_tokens,
                          meta_info={"completion_tokens": run.phantom_max_new_tokens, "num_retractions": 0},
                          admission_forward_ct=admission,
                          last_decode_forward_ct=admission + run.phantom_max_new_tokens - 1)
        else:
            chunks, prefix = [], run.cached_tokens
            for size in e1_plan.chunk_split(run.new_tokens, spec.chunk_tokens):
                chunk = {"rid": rid, "prefix_tokens": prefix, "chunk_tokens": size}
                forward = (log.forward(warmup_scale * (T_DEC + true_delta(TRUE, size, prefix)), decodes, [chunk])
                           if mixed else log.forward(warmup_scale * true_delta(SEPARATE, size, prefix), 0, [chunk]))
                chunks.append([forward, prefix, size])
                prefix += size
            record.update(record="injection", new_tokens=run.new_tokens,
                          meta_info={"completion_tokens": 1, "num_retractions": 0}, chunks=chunks,
                          expected_chunks=True)
        log.after_event = 2
        events.append(record)
    for _ in range(run.tail_iterations + 4):
        log.decode(decodes)
    run_record = {"record": "run", **asdict(run), "chunk_tokens": spec.chunk_tokens, "batching": spec.batching,
                  "active_rank": 0, "population": [decodes, run.decode_context_tokens], "base_forward_ct": base,
                  "first_forward_ct": first_forward_ct, "settled_forward_ct": settled,
                  "last_forward_ct": log.forward_ct, "step_ms_estimate": T_DEC, "send_lead_iterations": 6,
                  "late_events": sum(record["late_forwards"] > 0 for record in events), "start_ns": 0, "end_ns": 0}
    return [*events, run_record], log.clean


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record) + "\n" for record in records))


def write_synthetic_campaign(results_dir: Path) -> tuple[Path, dict[tuple[str, str], int]]:
    """A campaign "synth" as run.py writes it, every run synthetic (synthetic_run), the warm-ups' chunk forwards
    10 times too long; RESTARTED's first start failed, MISSING failed. Returns its directory and each measured
    run's count of clean decode-only forwards."""
    config = {**CONFIG, "campaigns": {"synth": SYNTH_CAMPAIGN}}
    campaign_plan = e1_plan.plan(config, "synth")
    campaign_dir = results_dir / "synth"
    campaign_dir.mkdir(parents=True)
    (campaign_dir / "e1.yaml").write_text(yaml.safe_dump(config))
    (campaign_dir / "checkout.txt").write_text("synthetic\n")
    clean, steps = {}, []
    for spec in campaign_plan.engines:
        attempt = 2 if spec.name == RESTARTED else 1
        engine_dir = campaign_dir / f"{spec.name}-{attempt}"
        log, records = SyntheticLog(), [{"record": "engine", **asdict(spec), "load_flags": spec.load_flags(),
                                         "active_rank": 0, "kv_need_tokens": 0}]
        for run in campaign_plan.runs[spec.name]:
            if (spec.name, run.name) == MISSING:
                steps.append({"engine": spec.name, "run": run.name, "status": "failed", "engine_dir": str(engine_dir)})
                continue
            run_records, clean[(spec.name, run.name)] = synthetic_run(log, spec, run, 10.0 if run.warmup else 1.0)
            records += run_records
            if not run.warmup:
                steps.append({"engine": spec.name, "run": run.name, "status": "finished",
                              "engine_dir": str(engine_dir)})
        write_jsonl(engine_dir / e1_run.RECORDS_FILE, records)
        write_jsonl(engine_dir / "plugin_logs" / "steplog" / "rank0.jsonl",
                    [{"record": "hooks", "rank": 0, "targets": []}, *log.lines])
    (campaign_dir / f"{RESTARTED}-1" / "plugin_logs").mkdir(parents=True)
    write_jsonl(campaign_dir / "steps.jsonl", steps)
    write_jsonl(campaign_dir / "failures.jsonl", [
        {"engine": RESTARTED, "attempt": 1, "engine_dir": str(campaign_dir / f"{RESTARTED}-1"),
         "status": "start_failed", "run": None, "traceback": "Traceback\nAssertionError: server exited before ready",
         "server_log": ["RuntimeError: NCCL error"], "time": 0},
        {"engine": MISSING[0], "attempt": 1, "engine_dir": str(campaign_dir / f"{MISSING[0]}-1"), "status": "failed",
         "run": MISSING[1], "traceback": "Traceback\nAssertionError: step log: no forward 812 after 600 s",
         "server_log": ["torch.OutOfMemoryError: CUDA out of memory"], "time": 0}])
    return campaign_dir, clean


def true_ttft_and_deltas(coefficients: dict, new_tokens: int, cached: int, chunk_tokens: int) -> tuple[float, list]:
    deltas, prefix = [], cached
    for size in e1_plan.chunk_split(new_tokens, chunk_tokens):
        deltas.append(true_delta(coefficients, size, prefix))
        prefix += size
    return len(deltas) * T_DEC + sum(deltas), deltas


class E1SummarizeTest(unittest.TestCase):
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

    def cell(self, engine_name: str, new_tokens: int, cached: int) -> summarize.Cell:
        return next(cell for cell in self.summary.cells
                    if (cell.row["engine"], cell.row["P"], cell.row["K"]) == (engine_name, new_tokens, cached))

    def test_t_dec_counts_the_clean_decode_only_forwards(self):
        self.assertEqual(self.summary.problems, [])
        self.assertEqual(len(self.summary.runs), 2 * 3 * 3 * 2 - 1 + 2)   # less MISSING, plus 2 phantom runs
        for run in self.summary.runs:
            t_dec = self.summary.t_decs[(run["engine_dir"], run["name"])]
            self.assertClose(t_dec["T_dec_ms"], T_DEC, 1e-9)
            self.assertClose(t_dec["T_dec_gpu_ms"], GPU_SHARE * T_DEC, 1e-9)
            self.assertEqual(t_dec["T_dec_n"], self.clean[(run["engine"], run["name"])], run["name"])
            self.assertEqual(t_dec["T_dec_baseline_n"], run["baseline_iterations"])

    def test_delta_mixed_and_separate(self):
        # The warm-ups (10 times too long, at the largest P and K) are not in any cell.
        for engine_name, coefficients, mixed in (("T-D2-mixed-c512-B8", TRUE, True),
                                                 ("T-D2-separate-c512", SEPARATE, False)):
            cell = self.cell(engine_name, 2000, 65536)
            self.assertEqual((cell.row["injections"], cell.row["chunk_forwards"]), (2, 8))
            ttft, deltas = true_ttft_and_deltas(coefficients, 2000, 65536, 512)
            if not mixed:
                ttft = sum(deltas)   # the decodes wait: Δ_j is the whole forward
            for injection in cell.injections:
                self.assertEqual([chunk["c_j"] for chunk in injection.chunks], [512, 512, 512, 464])
                for chunk, delta in zip(injection.chunks, deltas):
                    self.assertClose(chunk["delta_ms"], delta)
                    self.assertClose(chunk["delta_gpu_ms"], GPU_SHARE * delta)
                    self.assertEqual(chunk["decodes_ride_along"], mixed)
                self.assertClose(injection.row["W_ms"], sum(deltas))
                self.assertClose(injection.row["ttft_ms"], ttft)
                self.assertClose(injection.row["delta_max_ms"], max(deltas))
                # TBT: the forward before's interval; then, mixed, each chunk forward's and the next forward's;
                # separate, one gap over the whole prefill and the next forward.
                expected_gaps = [T_DEC] + ([T_DEC + delta for delta in deltas] + [T_DEC + AFTER_EVENT_MS] if mixed
                                           else [sum(deltas) + T_DEC + AFTER_EVENT_MS])
                self.assertEqual(len(injection.gaps), len(expected_gaps))
                for gap, expected in zip(injection.gaps, expected_gaps):
                    self.assertClose(gap, expected)
            self.assertClose(cell.row["W_ms"], sum(deltas))
            self.assertClose(cell.row["W_over_T_dec"], sum(deltas) / T_DEC)
            self.assertClose(cell.row["ttft_ms_p99"], ttft)
            self.assertTrue(cell.row["expected_chunks"])
        self.assertEqual(self.cell(*LATE[:1], 2000, 32768).row["late_injections"], 1)
        self.assertEqual(sum(cell.row["late_injections"] for cell in self.summary.cells), 1)

    def test_an_eager_first_chunks_launch_counts_in_its_injection(self):
        # Qwen3.5's smoke (node, 2026-12-17, K = 0): the forward before the injection waits for the launch of its
        # first chunk, which runs eagerly as the next two do; the last one replays a graph.
        t_dec, launch, chunks = 13.7, 126.6, [118.9, 120.9, 50.8, 7.0]
        result_ns, rows = 10 ** 12, {}
        for forward, interval in enumerate([t_dec, t_dec, launch, *chunks, t_dec, t_dec]):
            result_ns += round(interval * 1e6)
            rows[forward] = {"result_ns": result_ns, "decodes": 8, "graph_mode": "decode_graph"}
        for forward, mode in zip(range(3, 7), ["eager", "eager", "eager", "prefill_graph"]):
            rows[forward]["graph_mode"] = mode
        run = {"engine": "e", "name": "r", "batching": "mixed", "chunk_tokens": 512, "decodes": 8,
               "decode_context_tokens": 16384, "new_tokens": 2000, "cached_tokens": 0, "settled_forward_ct": 0,
               "last_forward_ct": 8}
        record = {"rid": "x", "index": 0, "target_forward_ct": 3, "late_forwards": 0, "expected_chunks": True,
                  "chunks": [[3, 0, 512], [4, 512, 512], [5, 1024, 512], [6, 1536, 464]]}
        injection = summarize.summarize_injection(record, run, summarize.ActiveRank(rows, {}),
                                                  {"T_dec_ms": t_dec, "T_dec_gpu_ms": None}, "d")
        self.assertClose(injection.row["delta_launch_ms"], launch - t_dec)
        self.assertClose(injection.row["W_ms"], launch + sum(chunks) - 5 * t_dec)
        self.assertClose(injection.row["ttft_ms"], launch - t_dec + sum(chunks))
        self.assertClose(injection.row["delta_max_ms"], launch - t_dec)
        self.assertClose(max(injection.gaps), launch)
        self.assertEqual(injection.row["chunk_graph_share"], 0.25)

    def test_fits_recover_the_cost_model(self):
        for group, coefficients in ((("mixed", 8, 16384), TRUE), (("separate", 8, 16384), SEPARATE)):
            for kind in ("W", "chunk"):
                fit = self.summary.fits[(group, kind)]
                self.assertIn("coefficients", fit, (group, kind, fit))
                for name in summarize.COST_TERMS:
                    self.assertClose(fit["coefficients"][name], coefficients[name], 1e-3, (group, kind, name))
                self.assertGreater(fit["R2"], 1 - 1e-9)
                self.assertLess(fit["rel_error_max"], 1e-5)
        self.assertEqual(self.summary.fits[(("mixed", 8, 16384), "W")]["points"], 3 * 2 * 3)
        self.assertEqual(self.summary.fits[(("separate", 8, 16384), "W")]["points"], 3 * 2 * 3 - 1)
        phantom = self.summary.phantom_fits[(8, 16384)]
        self.assertClose(phantom["coefficients"]["a"], PHANTOM["a"])
        self.assertClose(phantom["coefficients"]["eta"], PHANTOM["eta"])
        self.assertEqual([(row["K"], row["phantoms"], row["forwards"]) for row in self.summary.phantom_medians],
                         [(16384, 2, 2 * 6), (65536, 2, 2 * 6)])
        rows = {(row["batching"], row["fit"]): row for row in summarize.fit_rows(self.summary)}
        self.assertClose(rows[("mixed", "W")]["delta_ns_per_token_pair"], 2.0, 1e-3)
        self.assertClose(rows[("mixed", "W")]["gamma_us_per_token"], 40.0, 1e-3)
        self.assertClose(rows[("phantom", "phantom")]["eta_ns_per_cached_token"], 20.0, 1e-3)

    def test_least_squares(self):
        self.assertEqual(summarize.least_squares([[1.0, 2.0]], [3.0], ("a", "b"))["reason"], "1 points < 2 parameters")
        singular = summarize.least_squares([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]], [1.0, 2.0, 3.0], ("a", "b"))
        self.assertTrue(singular["reason"].startswith("singular"), singular)
        zero = summarize.least_squares([[1.0, 0.0], [1.0, 0.0]], [1.0, 2.0], ("a", "b"))
        self.assertEqual(zero["reason"], "singular: no point informs b")
        line = summarize.least_squares([[1.0, 1e5], [1.0, 2e5], [1.0, 4e5]], [3.0, 5.0, 9.0], ("a", "b"))
        self.assertClose(line["coefficients"]["a"], 1.0, 1e-9)
        self.assertClose(line["coefficients"]["b"], 2e-5, 1e-9)

    def test_h1(self):
        analysis = CONFIG["analysis"]
        rows = self.summary.h1
        self.assertEqual(len(rows), 2 * 3 * 3)   # mixed: P x K x ε
        verdicts, outcomes = set(), {}
        for row in rows:
            new_tokens, cached, epsilon = row["P"], row["K"], row["epsilon"]
            # Measured: the measured c whose every Δ_j <= ε T_dec, the least TTFT.
            feasible = []
            for chunk_tokens in (64, 512, 2048):
                ttft, deltas = true_ttft_and_deltas(TRUE, new_tokens, cached, chunk_tokens)
                if max(deltas) <= epsilon * T_DEC:
                    feasible.append((ttft, chunk_tokens))
            self.assertEqual(row["measured_feasible_c"], " ".join(str(c) for _, c in sorted(feasible,
                                                                                            key=lambda x: x[1])))
            if feasible:
                self.assertEqual(row["measured_least_ttft_c"], min(feasible)[1])
                self.assertClose(row["measured_least_ttft_p50_ms"], min(feasible)[0])
            else:
                self.assertIsNone(row["measured_least_ttft_c"])
            # Predicted, over the chunk sizes measured, 64 to 2000 (c = 2048 at P = 2000), in steps of 16: the fitted
            # coefficients are TRUE's.
            self.assertEqual(row["predicted_sizes"], "64..2000")
            predicted = []
            for chunk_tokens in {min(c, new_tokens) for c in (*range(64, 2001, 16), 512, 2000)}:
                ttft, deltas = true_ttft_and_deltas(TRUE, new_tokens, cached, chunk_tokens)
                if max(deltas) <= epsilon * T_DEC:
                    predicted.append((ttft, chunk_tokens))
            self.assertEqual(row["fit"], "W")
            if predicted:
                self.assertEqual(row["predicted_c"], min(predicted)[1], row)
                self.assertClose(row["predicted_least_ttft_ms"], min(predicted)[0])
            else:
                self.assertIsNone(row["predicted_c"], row)
            bound = (TRUE["delta"] * new_tokens * (cached + new_tokens / 2) + TRUE["gamma"] * new_tokens) \
                * (1 + epsilon) / epsilon
            self.assertClose(row["fit_bound_ms"], bound, 1e-3)
            s_first = 1000 * analysis["ttft_slo_base_s"] + analysis["ttft_slo_per_token_ms"] * new_tokens
            self.assertEqual(row["S_first_ms"], s_first)
            self.assertIsNone(row["predicted_negative_c"])
            # The verdict against the true model, at every c from 1: H1 fails only where one meets both bounds, and holds
            # only where none does.
            truth = any(ttft <= s_first and max(deltas) <= epsilon * T_DEC
                        for ttft, deltas in (true_ttft_and_deltas(TRUE, new_tokens, cached, c)
                                             for c in range(1, new_tokens + 1, 3)))
            least_w = min(sum(true_ttft_and_deltas(TRUE, new_tokens, cached, c)[1]) for c in (64, 512, 2048))
            self.assertClose(row["bound_ms"], least_w * (1 + epsilon) / epsilon)
            outcome = summarize.h1_outcome(row)
            if outcome == summarize.H1_FAILS:
                self.assertTrue(truth, row)
            elif outcome == summarize.H1_HOLDS:
                self.assertFalse(truth, row)
            else:
                self.assertEqual(outcome, "open: c < 64 not measured")
            outcomes[new_tokens, cached, epsilon] = outcome
            self.assertEqual(row["at_K0"], outcomes[new_tokens, 0, epsilon])
            verdicts.add(row["verdict"])
        self.assertEqual({outcome for outcome in outcomes.values()},   # the model's coefficients exercise the three
                         {summarize.H1_FAILS, summarize.H1_HOLDS, "open: c < 64 not measured"})
        tally = self.text.split("  at K > 0: ")[1].split("\n")[0]
        for verdict in verdicts:
            count = sum(row["verdict"] == verdict for row in rows if row["K"] > 0)
            self.assertTrue(not count or f"{count} {verdict}" in tally, (verdict, tally))
        # a = 2 ms > 0.1 T_dec: no c is feasible at ε = 0.1.
        self.assertTrue(all(row["predicted_c"] is None for row in rows if row["epsilon"] == 0.1))
        self.assertIn("separate B8 Kd16384: the decodes wait for every chunk's whole forward", self.text)

    def test_h1b(self):
        s_gap = 5 * T_DEC
        rows = self.summary.h1b
        self.assertEqual([row["K"] for row in rows], [32768, 65536])
        # τ* measured: the largest measured c whose K = 0 chunk forwards all meet S_gap.
        meeting = [c for c in (64, 512, 2048) if all(T_DEC + delta <= s_gap for new_tokens in (1000, 2000)
                                                     for delta in true_ttft_and_deltas(TRUE, new_tokens, 0, c)[1])]
        self.assertEqual(max(meeting), 512)
        # The GPU time is GPU_SHARE of every interval here, T_dec's too: the measured budget is the same in both clocks;
        # the predicted one adds the fit's wall time to the GPU's T_dec.
        predicted = max(c for c in range(64, 2001, 16)
                        if GPU_SHARE * T_DEC + true_delta(TRUE, c, 0) <= GPU_SHARE * s_gap)
        for row in rows:
            self.assertEqual((row["tau_measured"], row["tau_predicted"]), (512, predicted))
            self.assertEqual((row["clock"], row["predicted_sizes"]), ("GPU time", "64..2000"))
            self.assertClose(row["S_gap_ms"], GPU_SHARE * s_gap, 1e-9)
            intervals = [T_DEC + delta for new_tokens in (1000, 2000) for _ in range(2)
                         for delta in true_ttft_and_deltas(TRUE, new_tokens, row["K"], 512)[1]]
            self.assertEqual((row["violations"], row["chunk_forwards"]),
                             (sum(interval > s_gap for interval in intervals), len(intervals)))
            self.assertEqual(row["predicted_violation"],
                             GPU_SHARE * T_DEC + true_delta(TRUE, predicted, row["K"]) > GPU_SHARE * s_gap)
        self.assertEqual([(row["violations"], row["chunk_forwards"]) for row in rows], [(0, 12), (12, 12)])
        self.assertIn(f"mixed B8 Kd16384, GPU time: S_gap 90; τ* measured 512, predicted {predicted} (W fit) of 64..2000",
                      self.text)
        self.assertIn("K 65536: measured 12/12 chunk forwards of c 512 over S_gap; predicted c "
                      f"{predicted} over S_gap", self.text)

    def test_a_fit_is_not_used_outside_the_chunk_sizes_measured(self):
        # γ < 0, as a mix of eager and graph chunks gives: past the measured sizes the added time falls below 0, and the
        # TTFT with it, which would break H1.
        fit = {"a": 130.0, "gamma": -0.04, "delta": 1e-7, "eta": 0.0}
        self.assertLess(sum(summarize.prefill_deltas(fit, 4000, 0, 4000)) + T_DEC, 0)
        for sizes, best, negative in (([512, 2048], None, []),             # Δ > ε T_dec at every size measured
                                      ([512, 2048, 4000], None, [4000])):  # Δ < 0: left out, and said
            self.assertEqual(summarize.predicted_least_ttft(fit, 4000, 0, 0.5, T_DEC, sizes, 3000.0), (best, negative))
        # A negative Δ that could not break H1 either way (its least TTFT, n T_dec, past S_first) is not reported.
        self.assertEqual(summarize.predicted_least_ttft(fit, 4000, 0, 0.5, T_DEC, [4000], T_DEC / 2), (None, []))
        self.assertEqual(summarize.negative_terms({"coefficients": fit}), ["γ"])
        self.assertEqual(summarize.negative_terms({"points": 1, "reason": "x"}), [])
        # The bound keeps a negative γ, and has none when a term that it leaves out is negative.
        work = 2e-6 * 4000 * 34000 - 0.04 * 4000
        self.assertClose(summarize.h1_fit_bound({**fit, "delta": 2e-6}, 4000, 32000, 0.25), work * 5)
        self.assertEqual(summarize.h1_fit_bound(fit, 4000, 0, 0.25), 0.0)
        self.assertIsNone(summarize.h1_fit_bound({**fit, "a": -1.0}, 4000, 0, 0.25))

    def test_h1s_outcome_and_its_k0_control(self):
        fails, holds = summarize.H1_FAILS, summarize.H1_HOLDS
        row = {"S_first_ms": 2000.0, "fit": "W", "measured_c": "64 512", "bound_ms": 1000.0,
               "measured_least_ttft_p50_ms": None, "predicted_least_ttft_ms": None, "predicted_negative_c": None}
        # No measured c is feasible: the bound decides, whatever a fit predicts against the measurements.
        for values, outcome in (({}, "open: c < 64 not measured"), ({"bound_ms": 2001.0}, holds),
                                ({"fit": None, "bound_ms": 2001.0}, holds),
                                ({"predicted_least_ttft_ms": 500.0}, "open: c < 64 not measured")):
            self.assertEqual(summarize.h1_outcome({**row, **values}), outcome, values)
        # One is: in time, or late, and then the fit tells of the larger ones.
        late = {**row, "measured_least_ttft_p50_ms": 2200.0}
        for values, outcome in (({"measured_least_ttft_p50_ms": 1900.0, "fit": None}, fails), ({}, holds),
                                ({"fit": None}, "no verdict: no fit"), ({"predicted_least_ttft_ms": 2000.0}, fails),
                                ({"predicted_least_ttft_ms": 2100.0}, holds),
                                ({"predicted_negative_c": "96..160"}, "no verdict: the fit gives a negative added time"),
                                ({"predicted_negative_c": "96..160", "predicted_least_ttft_ms": 900.0}, fails)):
            self.assertEqual(summarize.h1_outcome({**late, **values}), outcome, values)

        def verdicts(base_s: float, cells: list[summarize.Cell]) -> set[str]:
            analysis = {**CONFIG["analysis"], "epsilons": [0.1], "ttft_slo_base_s": base_s, "ttft_slo_per_token_ms": 0.0}
            return {row["verdict"] for row in summarize.h1_rows(cells, self.summary.fits, analysis) if row["K"] == 65536}

        # P = 2000, ε = 0.1, where no measured c is feasible: the bounds are 11 W, W 86 ms at K = 0 and 348 ms at 64K.
        mixed = [cell for cell in self.summary.cells if cell.row["batching"] == "mixed" and cell.row["P"] == 2000]
        self.assertEqual(verdicts(0.5, mixed), {summarize.H1_WITHOUT_CONTEXT})
        self.assertEqual(verdicts(2.0, mixed), {f"{summarize.H1_FROM_CONTEXT} (K = 0 open)"})
        self.assertEqual(verdicts(0.5, [cell for cell in mixed if cell.row["K"] > 0]),
                         {"H1 holds, cause unknown (K = 0 not measured)"})
        # K = 0 feasible and in time, K = 64K past its bound: the context.
        at_zero = [summarize.Cell({**cell.row, "delta_max_ms": 1.0} if cell.row["K"] == 0 else cell.row, cell.injections)
                   for cell in mixed]
        self.assertEqual(verdicts(2.0, at_zero), {summarize.H1_FROM_CONTEXT})

    def test_h1b_counts_an_eager_chunks_own_time(self):
        # A prefill of one eager chunk: its launch falls in the interval of the forward before, so its own is short.
        def cell(chunk_tokens: int, interval_ms: float, gpu_ms: float | None) -> summarize.Cell:
            chunks = [{"interval_ms": interval_ms, "gpu_ms": gpu_ms}]
            return summarize.Cell({"batching": "mixed", "B": 8, "K_d": 0, "c": chunk_tokens, "P": 2000, "K": 0,
                                   "T_dec_ms": 14.0, "T_dec_gpu_ms": None if gpu_ms is None else 13.0,
                                   "W_gpu_ms": None if gpu_ms is None else gpu_ms - 13.0},
                                  [summarize.Injection({}, chunks, [])])

        for gpu, clock, tau, s_gap in ((True, "GPU time", 64, 65.0), (False, "wall time", 2048, 70.0)):
            cells = [cell(64, 20.0, 19.0 if gpu else None), cell(2048, 30.0, 140.0 if gpu else None)]
            row, = summarize.h1b_rows(cells, {}, {"gap_target_factor": 5})
            self.assertEqual((row["clock"], row["tau_measured"], row["S_gap_ms"]), (clock, tau, s_gap))

    def test_summary_text_and_csvs(self):
        text = self.text
        self.assertIn("E1 synth (checkout synthetic): 37 of 38 planned measured runs summarized (35 injection, "
                      "2 phantom)", text)
        # 2 batchings x 3 K x 2 injections of each (c, P)'s chunks, less MISSING's 2 injections of one chunk
        n_chunks = 2 * 3 * 2 * sum(len(e1_plan.chunk_split(new_tokens, c)) for c in (64, 512, 2048)
                                   for new_tokens in (1000, 2000)) - 2
        self.assertEqual(n_chunks, len(self.summary.chunks))
        self.assertIn(f"(n = {n_chunks} chunk forwards, 70 injections)", text)
        n_clean = sum(self.clean[(run["engine"], run["name"])] for run in self.summary.runs)
        self.assertIn(f"T_dec per run over its clean decode-only forwards (n = {n_clean} over 37 runs)", text)
        self.assertIn("phantoms over their measured decode forwards (n = 24)", text)
        self.assertIn("T_dec drift, baseline alone vs whole run: |difference| median 0.0%, max 0.0% over 37 runs", text)
        self.assertIn("not measured: T-D2-separate-c2048 P2000-K65536-B8-Kd16384", text)
        self.assertIn("failures (failures.jsonl): 2, 1 resolved since\n"
                      "  T-D2-mixed-c512-B8 attempt 1 start_failed: resolved, a later engine start measured runs\n"
                      "  T-D2-separate-c2048-1 failed at P2000-K65536-B8-Kd16384: AssertionError: step log: no "
                      "forward 812 after 600 s\n"
                      "    server.log: torch.OutOfMemoryError: CUDA out of memory\n", text)
        self.assertIn("mixed B8 Kd16384 W: 18 points, R² 1.0000", text)
        self.assertIn("B8 Kd16384: K 16384 Δ 0.828 (2 phantoms, 12 forwards); K 65536 Δ 1.81", text)
        for name, count in (("chunks.csv", n_chunks), ("injections.csv", 70), ("cells.csv", 35), ("phantoms.csv", 4),
                            ("fits.csv", 5), ("h1.csv", 18 + 2)):
            lines = (self.campaign_dir / name).read_text().splitlines()
            self.assertEqual(len(lines), count + 1, name)


if __name__ == "__main__":
    unittest.main()
