"""agentic_prefill/tcp_slo_log.py on synthetic step logs (fake_step_log.py): the plans compared across the replicas and with
the chunks that ran, the pass times compared, the cost model's refit (with SGLang's, where it imports) and its correction
of a cost model file. CPU only; from the repository root:
    python3 -m unittest tests.test_tcp_slo_log
"""
import contextlib
import copy
import importlib.util
import io
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fake_step_log import draw_passes, simple_ms, write_step_log  # noqa: E402

from agentic_prefill import tcp_slo_log  # noqa: E402

COSTS = tcp_slo_log.COSTS


def has_planner() -> bool:
    return importlib.util.find_spec("sglang") is not None \
        and importlib.util.find_spec("sglang.srt.managers.tcp_slo_planner") is not None


class PlansTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.engine_dir = Path(directory.name)
        self.passes = draw_passes(300)   # forwards 1, 4, 7, ... have chunks: 100

    def check(self, **options) -> tuple[list[str], list[str], list[str]]:
        write_step_log(self.engine_dir, self.passes, **options)
        return tcp_slo_log.plan_lines(tcp_slo_log.read_passes(self.engine_dir, 4), 4)

    def test_planned_and_run_alike(self):
        lines, failures, warnings = self.check()
        self.assertEqual((failures, warnings), ([], []))
        self.assertEqual(lines[0], "plans: 300 passes, the same on 4 replicas; 100 with chunks, 100.0% run as planned (0 "
                                   "with less, 0 with more); 0 with other decodes")
        self.assertEqual(lines[1], "decisions: none 67%, held 0%, ski_rental 33%, deadline 0%, no_wait 0%, idle 0%; "
                                   "planning p50/p99 0.10/0.10 ms, with the exchange 0.60/0.60; GPU busy 90%")
        # The first forward has none before it to be timed from.
        self.assertEqual(lines[2], "pass time, predicted/measured p50 (p10-p90): decodes only 1.00 (1.00-1.00) over 200, "
                                   "with chunks 1.00 (1.00-1.00) over 99")
        self.assertRegex(lines[3], r"^  with chunks, by the largest one's tokens: < 512 1\.00 \(1\.00-1\.00\) over \d+, "
                                   r"512-2,047 1\.00 \(1\.00-1\.00\) over \d+, >= 2,048 1\.00 \(1\.00-1\.00\) over \d+$")
        self.assertEqual(sum(int(text.split(",")[0]) for text in lines[3].split(" over ")[1:]), 99)

    def test_replicas_that_planned_differently_fail(self):
        for changed in ({"predicted_ms": 1.5}, {"reason": "deadline"}, {"allow": False}):
            with self.subTest(changed=changed):
                _, failures, _ = self.check(change=lambda forward, rank, record: {**record, **changed} if (forward, rank) in (
                    (7, 2), (9, 1)) and record["record"] == "delayer_decision" else record)
                self.assertEqual(failures, ["plans: the replicas' differ at 2 passes, first at forward 7"])

    def test_more_than_planned_fails(self):
        def run_more(forward, rank, record):
            if record["record"] == "step" and forward == 10 and rank == 0:
                record["chunks"][0]["chunk_tokens"] += 1
            if record["record"] == "step" and forward == 11 and rank == 3:      # a pass planned without a chunk
                record["chunks"] = [{"rid": "x", "prefix_tokens": 0, "chunk_tokens": 4}]
            return record

        lines, failures, _ = self.check(change=run_more)
        self.assertIn("101 with chunks, 98.0% run as planned (0 with less, 2 with more)", lines[0])
        self.assertEqual(failures, ["plans: 2 passes ran more than planned"])

    def test_less_than_planned_warns_past_two_percent(self):
        def run_less(refused: set[int]):
            def change(forward, rank, record):
                if record["record"] == "step" and rank == 0 and forward in refused:
                    if forward % 2:
                        record["chunks"] = []                                  # no KV room for it
                    else:
                        record["chunks"][0]["prefix_tokens"] += 1              # a larger hit than the plan's
                return record
            return change

        lines, failures, warnings = self.check(change=run_less({4, 7}))
        self.assertIn("98.0% run as planned (2 with less, 0 with more)", lines[0])
        self.assertEqual((failures, warnings), ([], []))
        _, failures, warnings = self.check(change=run_less({4, 7, 10}))
        self.assertEqual(failures, [])
        self.assertEqual(warnings, ["plans: 3.0% of the passes with chunks ran less than planned (KV room or cache hits "
                                    "other than the plan's)"])

    def test_other_decodes_warn(self):
        _, _, warnings = self.check(change=lambda forward, rank, record: {**record, "decodes": record["decodes"] + 1}
                                    if record["record"] == "step" and (forward, rank) == (5, 1) else record)
        self.assertEqual(warnings, ["plans: 1 passes ran other decodes than planned (retractions?)"])

    def test_the_last_plan_of_a_forward_counts(self):
        self.check()
        path = self.engine_dir / "plugin_logs" / "steplog" / "rank0.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines()]
        first = next(index for index, record in enumerate(records) if record.get("forward_ct") == 4)
        records.insert(first, {**records[first], "planned": [], "predicted_ms": 0.0, "allow": False, "reason": "delay"})
        path.write_text("".join(json.dumps(record) + "\n" for record in records) + '{"record": "step", "forw')   # cut
        lines, failures, warnings = tcp_slo_log.plan_lines(tcp_slo_log.read_passes(self.engine_dir, 4), 4)
        self.assertIn("300 passes, the same on 4 replicas", lines[0])
        self.assertEqual((failures, warnings), ([], []))

    def test_passes_a_replica_lacks_and_empty_logs(self):
        self.check(change=lambda forward, rank, record: None if forward > 290 and rank == 3 else record)
        passes = tcp_slo_log.read_passes(self.engine_dir, 4)
        self.assertEqual([one["forward_ct"] for one in passes], list(range(1, 291)))
        self.assertEqual(tcp_slo_log.plan_lines([], 4),
                         ([], ["plans: no pass with every replica's plan in the step log"], []))
        decodes = [one for one in passes if not one["chunked"]]
        self.assertEqual(tcp_slo_log.plan_lines(decodes, 4)[1], ["plans: no pass with a chunk"])

    def test_an_engine_of_another_policy(self):
        write_step_log(self.engine_dir, self.passes, predicted_ms=None)
        self.assertEqual(tcp_slo_log.read_passes(self.engine_dir, 4), [])
        passes = tcp_slo_log.read_passes(self.engine_dir, 4, planned=False)
        self.assertEqual(len(passes), 300)
        self.assertAlmostEqual(tcp_slo_log.gpu_busy(passes), 0.9)

    def test_times(self):
        # Only forwards launched back to back are timed: a pause before forward 12 leaves it out.
        def pause(forward, rank, record):
            if forward >= 12 and "launch_ns" in record:
                return {**record, "launch_ns": record["launch_ns"] + 10**9, "result_ns": record["result_ns"] + 10**9}
            return record

        lines, _, warnings = self.check(change=pause, measured_ms=lambda batches: 1.25 * simple_ms(batches))
        self.assertEqual(lines[2], "pass time, predicted/measured p50 (p10-p90): decodes only 0.80 (0.80-0.80) over 199, "
                                   "with chunks 0.80 (0.80-0.80) over 99")
        self.assertEqual(warnings, [f"costs: predicted pass times 20% off (median, {name}): refit the cost model before E3"
                                    for name in ("decodes only", "with chunks")])
        passes = tcp_slo_log.read_passes(self.engine_dir, 4)
        self.assertEqual([one["forward_ct"] for one in passes if one["measured_ms"] is None], [1, 12])
        # Under real expert routing the model is expected to be off.
        self.assertEqual(tcp_slo_log.plan_lines(passes, 4, balanced_experts=False), (lines, [], []))


class RefitTest(unittest.TestCase):
    FACTORS = {"latency": 1.3, "prefill": 0.8, "decodes": 0.9, "chunks": 1.25, "tokens": 1.15, "moe": 0.85}

    def test_scale(self):
        content = json.loads(COSTS.read_text())
        original = copy.deepcopy(content)
        scaled = tcp_slo_log.scale(content, {"tokens": 1.5, "chunks": 2.0})
        self.assertEqual(content, original)
        changed = {name: scaled["constants"][name] / value for name, value in original["constants"].items()
                   if scaled["constants"][name] != value}
        self.assertEqual(changed, {"beta_wave": 2.0, "alpha_wave": 2.0, "omega_wave": 2.0, "gamma": 1.5,
                                   "attn_tp_transfer_intercept": 1.5, "attn_tp_transfer_per_token": 1.5})
        self.assertEqual(scaled["source"]["refits"], [{"tokens": 1.5, "chunks": 2.0}])
        again = tcp_slo_log.scale(scaled, {"moe": 0.9})
        self.assertEqual(again["source"]["refits"], [{"tokens": 1.5, "chunks": 2.0}, {"moe": 0.9}])
        self.assertEqual({key: value for key, value in again["source"].items() if key != "refits"}, original["source"])
        for refused in ({"gamma": 1.1}, {"moe": 0.0}, {"moe": -0.9}):
            with self.assertRaises(AssertionError):
                tcp_slo_log.scale(content, refused)
        # Every constant that is a time is in one part, and no other.
        scaled_constants = [name for names in tcp_slo_log.COMPONENTS.values() for name in names]
        self.assertEqual(len(scaled_constants), len(set(scaled_constants)))
        unscaled = set(original["constants"]) - set(scaled_constants)
        self.assertEqual(unscaled, {"attn_scale", "beta",   # of both kinds of attention; of chunks without the wave law
                                    "moe_staircase_width", "prefill_graph_padding", "decode_graph_padding",
                                    "decode_graph_max_bs", "attn_tile_tokens", "attn_wave_slots", "attn_kv_heads",
                                    "attn_split_tiles", "attn_min_kv_chunk", "attn_tp", "ep_size"})

    @unittest.skipUnless(has_planner(), "a build of SGLang with sarathi-tcp-slo")
    def test_the_refit_corrects_the_cost_model(self):
        from sglang.srt.managers.tcp_slo_planner import PassCosts

        def pass_ms(costs, batches) -> float:
            shapes = [([(new, cached) for cached, new in chunks], decode_kv) for chunks, decode_kv in batches]
            return costs.iteration_latency(
                max(costs.pre_barrier_latency(chunks, decode_kv) for chunks, decode_kv in shapes),
                [sum(new for new, _ in chunks) + len(decode_kv) for chunks, decode_kv in shapes],
                any(chunks for chunks, _ in shapes))

        exported, rng = PassCosts.load(str(COSTS)), random.Random(0)
        # The parts add up to the model's latency.
        for batches in draw_passes(30, seed=3):
            before, prefill, moe = tcp_slo_log.parts(exported, batches)
            self.assertAlmostEqual(exported.latency + prefill + max(map(sum, before)) + moe, pass_ms(exported, batches))
        for chunk_every in (3, 20):   # as under load, and as in a short run at c = 4,096: 5% of the passes with chunks
            with self.subTest(chunk_every=chunk_every):
                self.check_refit(PassCosts, pass_ms, exported, draw_passes(3000, seed=3, chunk_every=chunk_every), rng)

    def check_refit(self, PassCosts, pass_ms, exported, passes, rng):
        with tempfile.TemporaryDirectory() as name:
            engine_dir, actual_path = Path(name), Path(name) / "actual.json"
            actual_path.write_text(json.dumps(tcp_slo_log.scale(json.loads(COSTS.read_text()), self.FACTORS)))
            actual = PassCosts.load(str(actual_path))
            # The node: the corrected model, 3% of noise, and one pass in 25 with a hiccup of 30 ms.
            write_step_log(engine_dir, passes, predicted_ms=lambda batches: pass_ms(exported, batches),
                           measured_ms=lambda batches: pass_ms(actual, batches) * rng.gauss(1, 0.03)
                           + (30 if rng.random() < 0.04 else 0))
            read = tcp_slo_log.read_passes(engine_dir, 4)
            _, _, warnings = tcp_slo_log.plan_lines(read, 4)
            self.assertTrue(any("refit the cost model before E3" in warning for warning in warnings), warnings)
            result = tcp_slo_log.refit(exported, read)
            for before, after in zip(result["error_before"], result["error_after"]):
                self.assertGreater(before, 0.05)
                self.assertLess(after, 0.03)
            # Typed back with three decimals and applied here, the model predicts the node's passes.
            line = tcp_slo_log.refit_line(read)
            self.assertRegex(line, r"^refit: latency=\d\.\d{3} prefill=\d\.\d{3} decodes=\d\.\d{3} chunks=\d\.\d{3} "
                                   r"tokens=\d\.\d{3} moe=\d\.\d{3} \(median \|error\|: decodes only \d+\.\d% -> \d\.\d% "
                                   r"over \d+, with chunks \d+\.\d% -> \d\.\d% over \d+\)$")
            typed = [word for word in line.split() if "=" in word]
            fitted_path = Path(name) / "fitted.json"
            with mock.patch.object(sys, "argv", ["tcp_slo_log", "scale", str(COSTS), str(fitted_path), *typed]):
                tcp_slo_log.main()
            fitted = PassCosts.load(str(fitted_path))
            for chunked in (False, True):
                errors = sorted(abs(pass_ms(fitted, batches) / pass_ms(actual, batches) - 1)
                                for batches in draw_passes(600, seed=9) if any(chunks for chunks, _ in batches) == chunked)
                self.assertLess(errors[len(errors) // 2], 0.02)
                self.assertLess(errors[len(errors) * 9 // 10], 0.05)
            with mock.patch.object(sys, "argv", ["tcp_slo_log", "check", str(engine_dir)]), \
                    contextlib.redirect_stdout(io.StringIO()) as printed:
                tcp_slo_log.main()
            self.assertIn(line, printed.getvalue())
            self.assertIn("WARN costs: predicted pass times", printed.getvalue())

    @unittest.skipUnless(has_planner(), "a build of SGLang with sarathi-tcp-slo")
    def test_no_refit(self):
        with tempfile.TemporaryDirectory() as name:
            write_step_log(Path(name), draw_passes(500, chunk_every=10))
            self.assertEqual(tcp_slo_log.refit_line(tcp_slo_log.read_passes(Path(name), 4)),
                             "refit: not computed (too few passes: 450 without chunks and 49 with, at least 50 of each)")
            write_step_log(Path(name), draw_passes(200))   # simple_ms's predictions, not the file's
            passes = tcp_slo_log.read_passes(Path(name), 4)
            self.assertEqual(tcp_slo_log.refit_line(passes),
                             "refit: not computed (the engine planned with another cost model than this one)")
            self.assertRegex(tcp_slo_log.refit_line(passes, Path(name) / "none.json"), "^refit: not computed .*none.json")


if __name__ == "__main__":
    unittest.main()
