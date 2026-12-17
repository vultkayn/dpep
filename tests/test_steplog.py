"""ivsg.steplog (PLAN §7.1) against fake SGLang objects: rows opened at launch and closed at their
result in the overlap scheduler's order, the decode and chunk rows of DECODE, MIXED, converted,
prefill-only and IDLE batches, each runner's graph and padding modes, GPU times paired with the
forwards in launch order, the decisions of SGLang's PrefillDelayer and of the port of ATOM's, and the plans of
sarathi-tcp-slo. CPU only, no SGLang needed; from the repository root:
    PYTHONPATH=~/thunderagent-replay python3 -m unittest discover -s tests
The hook targets and parameters are checked against the real SGLang where it imports (the pod).
"""
import enum
import importlib
import importlib.util
import inspect
import json
import os
import pkgutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Callable
from unittest import mock

import numpy


class FakeForwardMode(enum.Enum):
    EXTEND = enum.auto()
    MIXED = enum.auto()
    DECODE = enum.auto()
    IDLE = enum.auto()

    def is_decode(self) -> bool:
        return self is FakeForwardMode.DECODE

    def is_idle(self) -> bool:
        return self is FakeForwardMode.IDLE


class FakeDpPaddingMode(enum.IntEnum):
    MAX_LEN = enum.auto()
    SUM_LEN = enum.auto()

    @classmethod
    def get_default_mode_in_cuda_graph(cls) -> "FakeDpPaddingMode":
        return cls.MAX_LEN


class FakeDeviceTimer:
    def __init__(self):
        self.reporters = []

    def add_reporter(self, reporter: Callable) -> None:
        self.reporters.append(reporter)

    def report(self, gpu_s: float, category: str) -> None:
        """As DeviceTimer._report for the oldest completed interval."""
        for reporter in self.reporters:
            reporter(t=gpu_s, category=category)


def fake_module(name: str, **attributes) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    return module


FAKE_SGLANG = {name: fake_module(name) for name in ("sglang", "sglang.srt", "sglang.srt.layers")}
FAKE_SGLANG |= {
    "sglang.srt.layers.dp_attention": fake_module("dp_attention", DpPaddingMode=FakeDpPaddingMode),
    "sglang.srt.runtime_context": fake_module("runtime_context",
                                              get_parallel=lambda: SimpleNamespace(attn_dp_rank=1, attn_tp_rank=0)),
}
TCP_SLO_DECISIONS = {5: "idle", 7: "none", 8: "held", 10: "no_wait", 11: "ski_rental", 12: "deadline"}
FAKE_TCP_SLO = {"sglang.srt.managers": fake_module("managers"),
                "sglang.srt.managers.tcp_slo_planner": fake_module("tcp_slo_planner", DECISIONS=TCP_SLO_DECISIONS)}
with mock.patch.dict(sys.modules, FAKE_SGLANG):
    for module_name in ("ivsg.rank_log", "ivsg.forward_gate", "ivsg.steplog"):
        sys.modules.pop(module_name, None)
    steplog = importlib.import_module("ivsg.steplog")
    rank_log = sys.modules["ivsg.rank_log"]   # this file's instance, bound to the fakes above


def reset_steplog() -> None:
    """Forget open rows and pending device times, close the logs: a fresh scheduler process."""
    steplog._open_steps.clear()
    steplog._launching_step = None
    steplog._forward_cts_awaiting_device_time.clear()
    steplog._device_timer_reporter_added = False
    steplog._tcp_slo_planning, steplog._tcp_slo_idle = None, False
    steplog.forward_gate.note_launch(0)
    for log_file in rank_log._log_files.values():
        log_file.close()
    rank_log._log_files.clear()
    rank_log._writes_rank_logs = None


def fake_requests(*rids: str) -> list[SimpleNamespace]:
    return [SimpleNamespace(rid=rid) for rid in rids]


def decode_graph(padded_batch_size: int, dp_synchronised: bool = True) -> Callable[[], None]:
    """A forward replaying the decode graph, as the model runner calls the hooked execute."""
    runner = SimpleNamespace(bs=padded_batch_size, captured_req_width=1)
    forward_batch = SimpleNamespace(global_num_tokens_cpu=[0] * 4 if dp_synchronised else None)
    return lambda: steplog.after_decode_graph_execute("logits", runner, forward_batch, pp_proxy_tensors=None)


def prefill_graph(dp_padded_tokens: int, capture_num_tokens: list[int]) -> Callable[[], None]:
    runner = SimpleNamespace(raw_num_tokens=dp_padded_tokens, capture_num_tokens=capture_num_tokens,
                             _pad_to_bucket=lambda raw_size, buckets: min(b for b in buckets if b >= raw_size))
    forward_batch = SimpleNamespace(dp_padding_mode=FakeDpPaddingMode.MAX_LEN)
    return lambda: steplog.after_prefill_graph_execute("logits", runner, forward_batch)


def eager(padding_mode: FakeDpPaddingMode | None, dp_padded_tokens: int) -> Callable[[], None]:
    forward_batch = SimpleNamespace(dp_padding_mode=padding_mode, input_ids=[0] * dp_padded_tokens)
    return lambda: steplog.after_eager_execute("logits", SimpleNamespace(), forward_batch, pp_proxy_tensors=None)


class StepLogTest(unittest.TestCase):
    def setUp(self):
        self.log_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.log_dir.cleanup)
        environment = mock.patch.dict(os.environ, {"IVSG_LOG_DIR": self.log_dir.name})
        environment.start()
        self.addCleanup(environment.stop)
        reset_steplog()
        self.addCleanup(reset_steplog)
        self.device_timer = FakeDeviceTimer()
        self.kv_tokens_in_use = 0
        self.scheduler = SimpleNamespace(
            forward_ct=0, waiting_queue=[],
            metrics_reporter=SimpleNamespace(forward_pass_device_timer=self.device_timer),
            pool_stats_observer=SimpleNamespace(
                get_pool_stats=lambda: SimpleNamespace(full_num_used=self.kv_tokens_in_use)))

    def launch(self, batch: SimpleNamespace, run_forward: Callable[[], None]) -> None:
        """Scheduler.run_batch through the hook: it assigns forward_ct as SGLang does
        (scheduler.py:4497-4498), then runs the forward, which calls one runner's hook."""
        def run_batch(scheduler, batch, pp_proxy_tensors):
            scheduler.forward_ct += 1
            batch.forward_iter = scheduler.forward_ct
            run_forward()
            return "batch result"
        self.assertEqual(steplog.around_run_batch(run_batch, self.scheduler, batch), "batch result")

    def process_result(self, batch: SimpleNamespace) -> None:
        batch_copy = SimpleNamespace(forward_iter=batch.forward_iter)   # all the hook reads of batch.copy()
        steplog.after_process_batch_result(None, self.scheduler, batch_copy, "batch result")

    def records(self) -> list[dict]:
        """The records after the hooks record; launch and result times dropped once checked."""
        hooks, *records = map(json.loads, (Path(self.log_dir.name) / "steplog" / "rank1.jsonl").read_text().splitlines())
        self.assertEqual(hooks, {"record": "hooks", "rank": 1, "targets": steplog.HOOK_TARGETS})
        for record in records:
            if record["record"] == "step":
                self.assertLessEqual(record.pop("launch_ns"), record.pop("result_ns"))
        return records

    def test_overlapped_steps_and_their_device_times(self):
        decode = SimpleNamespace(forward_mode=FakeForwardMode.DECODE, reqs=fake_requests("d0", "d1", "d2"),
                                 seq_lens_cpu=numpy.array([101, 201, 301]), decoding_reqs=None,
                                 global_num_tokens=[3, 3, 2, 3])
        running = fake_requests("d0", "d1")
        mixed = SimpleNamespace(forward_mode=FakeForwardMode.MIXED, reqs=fake_requests("p0", "p1") + running,
                                prefix_lens=[4096, 0, 101, 201], extend_lens=[300, 200, 1, 1], decoding_reqs=running,
                                global_num_tokens=[502, 400, 512, 3])
        self.launch(decode, decode_graph(padded_batch_size=4))
        self.launch(mixed, prefill_graph(dp_padded_tokens=512, capture_num_tokens=[384, 640]))  # before result 1
        self.device_timer.report(0.012, "decode")
        self.process_result(decode)
        self.scheduler.waiting_queue = [SimpleNamespace(seqlen=7000), SimpleNamespace(seqlen=900)]
        self.kv_tokens_in_use = 5000
        self.device_timer.report(0.030, "extend")
        self.process_result(mixed)
        common = {"record": "step", "rank": 1}
        self.assertEqual(self.records(), [
            {"record": "device_time", "forward_ct": 1, "gpu_ms": 12.0, "category": "decode"},
            common | {"forward_ct": 1, "forward_mode": "DECODE", "local_tokens": 3,
                      "tokens_per_rank": [3, 3, 2, 3], "decodes": 3, "decode_kv_tokens": 600, "chunks": [],
                      "graph_mode": "decode_graph", "padding_mode": "MAX_LEN", "padded_tokens": 4,
                      "waiting_requests": 0, "waiting_tokens": 0, "kv_tokens_in_use": 0},
            {"record": "device_time", "forward_ct": 2, "gpu_ms": 30.0, "category": "extend"},
            common | {"forward_ct": 2, "forward_mode": "MIXED", "local_tokens": 502,
                      "tokens_per_rank": [502, 400, 512, 3], "decodes": 2, "decode_kv_tokens": 302,
                      "chunks": [{"rid": "p0", "prefix_tokens": 4096, "chunk_tokens": 300},
                                 {"rid": "p1", "prefix_tokens": 0, "chunk_tokens": 200}],
                      "graph_mode": "prefill_graph", "padding_mode": "MAX_LEN", "padded_tokens": 640,
                      "waiting_requests": 2, "waiting_tokens": 7900, "kv_tokens_in_use": 5000}])

    def test_each_launch_tells_the_forward_gate(self):
        # ivsg.forward_gate: the pass after forward N's launch builds forward N + 1.
        decode = SimpleNamespace(forward_mode=FakeForwardMode.DECODE, reqs=fake_requests("d0"),
                                 seq_lens_cpu=numpy.array([101]), decoding_reqs=None, global_num_tokens=[1, 1, 1, 1])
        self.assertEqual(steplog.forward_gate.building_forward_ct(), 1)
        self.scheduler.forward_ct = 41   # forwards the plugin saw before, the server's warm-up
        self.launch(decode, decode_graph(padded_batch_size=1))
        self.assertEqual(steplog.forward_gate.building_forward_ct(), 43)

    def test_only_the_first_attention_tp_rank_writes(self):
        # At attention TP 2, rank 1 of the group runs the same hooks (its forward gate counts its launches) and
        # writes nothing: its rows would repeat rank 0's in the same file.
        decode = SimpleNamespace(forward_mode=FakeForwardMode.DECODE, reqs=fake_requests("d0"),
                                 seq_lens_cpu=numpy.array([101]), decoding_reqs=None, global_num_tokens=[1, 1, 1, 1])
        with mock.patch.object(rank_log, "get_parallel", lambda: SimpleNamespace(attn_dp_rank=1, attn_tp_rank=1)):
            self.launch(decode, decode_graph(padded_batch_size=1))
            self.device_timer.report(0.012, "decode")
            self.process_result(decode)
        self.assertEqual(steplog.forward_gate.building_forward_ct(), 2)
        self.assertFalse((Path(self.log_dir.name) / "steplog").exists())

    def test_converted_decodes_prefill_only_and_idle_batches(self):
        reqs = fake_requests("d0", "d1", "d2")
        converted = SimpleNamespace(forward_mode=FakeForwardMode.EXTEND, reqs=reqs, prefix_lens=[100, 200, 300],
                                    extend_lens=[1, 1, 1], decoding_reqs=reqs, global_num_tokens=[3, 512, 3, 3])
        prefill_only = SimpleNamespace(forward_mode=FakeForwardMode.EXTEND, reqs=fake_requests("p0", "p1"),
                                       prefix_lens=[0, 600], extend_lens=[400, 112], decoding_reqs=None,
                                       global_num_tokens=[512, 0, 0, 0])
        idle = SimpleNamespace(forward_mode=FakeForwardMode.IDLE, reqs=[], global_num_tokens=[0, 0, 0, 1])
        for batch, run_forward in ((converted, eager(FakeDpPaddingMode.SUM_LEN, 3)),
                                   (prefill_only, eager(FakeDpPaddingMode.SUM_LEN, 512)),
                                   (idle, decode_graph(padded_batch_size=1))):
            self.launch(batch, run_forward)
            self.process_result(batch)
        steps = [{key: record[key] for key in ("forward_mode", "local_tokens", "decodes", "decode_kv_tokens",
                                               "chunks", "graph_mode", "padding_mode", "padded_tokens")}
                 for record in self.records()]
        self.assertEqual(steps, [
            {"forward_mode": "EXTEND", "local_tokens": 3, "decodes": 3, "decode_kv_tokens": 600, "chunks": [],
             "graph_mode": "eager", "padding_mode": "SUM_LEN", "padded_tokens": 3},
            {"forward_mode": "EXTEND", "local_tokens": 512, "decodes": 0, "decode_kv_tokens": 0,
             "chunks": [{"rid": "p0", "prefix_tokens": 0, "chunk_tokens": 400},
                        {"rid": "p1", "prefix_tokens": 600, "chunk_tokens": 112}],
             "graph_mode": "eager", "padding_mode": "SUM_LEN", "padded_tokens": 512},
            {"forward_mode": "IDLE", "local_tokens": 0, "decodes": 0, "decode_kv_tokens": 0, "chunks": [],
             "graph_mode": "decode_graph", "padding_mode": "MAX_LEN", "padded_tokens": 1}])

    def test_without_dp_attention_no_rank_counts_nor_padding_mode(self):
        decode = SimpleNamespace(forward_mode=FakeForwardMode.DECODE, reqs=fake_requests("d0"),
                                 seq_lens_cpu=numpy.array([11]), decoding_reqs=None, global_num_tokens=None)
        self.launch(decode, decode_graph(padded_batch_size=1, dp_synchronised=False))
        self.process_result(decode)
        [step] = self.records()
        self.assertEqual((step["tokens_per_rank"], step["padding_mode"], step["padded_tokens"]), (None, None, 1))

    def test_unpaired_forwards_and_device_times_fail(self):
        idle = SimpleNamespace(forward_mode=FakeForwardMode.IDLE, reqs=[], global_num_tokens=[0, 0, 0, 1])
        with self.assertRaises(IndexError):                    # a GPU time with no forward waiting for one
            steplog.report_device_time(t=0.001, category="idle")
        with self.assertRaises(AssertionError):                # a model runner outside run_batch
            eager(FakeDpPaddingMode.SUM_LEN, 0)()
        with self.assertRaises(AssertionError):                # a forward without a model runner
            self.launch(idle, lambda: None)
        reset_steplog()
        def two_runners():
            eager(FakeDpPaddingMode.SUM_LEN, 0)()
            decode_graph(padded_batch_size=1)()
        with self.assertRaises(AssertionError):
            self.launch(idle, two_runners)

    def test_the_device_timer_is_required(self):
        self.scheduler.metrics_reporter.forward_pass_device_timer = None
        with self.assertRaises(AssertionError):
            self.launch(SimpleNamespace(forward_mode=FakeForwardMode.IDLE, reqs=[], global_num_tokens=None),
                        eager(None, 0))

    def test_delayer_decision(self):
        decision = SimpleNamespace(output_allow=False, output_reason="delay", input_estimation="mixed")
        steplog.after_negotiate_prefill(decision, SimpleNamespace(), local_prefillable=True, token_usage=0.4)
        [record] = self.records()
        self.assertIsInstance(record.pop("time_ns"), int)
        self.assertEqual(record, {"record": "delayer_decision", "allow": False, "reason": "delay",
                                  "prefillable": "mixed"})

    def test_atom_delayer_decisions(self):
        delayer = SimpleNamespace(dp_size=4, _stat_hold_decode_interval=0)

        def decide(allow: bool, ready: int, fired: str | None = None) -> None:
            if fired is not None:                              # _decide calls _fire inside should_allow_prefill
                steplog.after_atom_fire(True, delayer, fired, 2000)
            steplog.after_atom_should_allow_prefill(SimpleNamespace(allow=allow, prefillable_ranks=ready), delayer,
                                                    prefillable=True, pending_tokens=500, prefill_budget=512)

        decide(True, 1)                  # the first call, which no _fire precedes
        decide(False, 2)
        decide(True, 4, fired="fill")
        decide(False, 1)                 # the fill release does not leak into the next decisions
        decide(True, 0)
        decide(True, 3, fired="ttft")
        delayer._stat_hold_decode_interval += 1                # a pass held by the decode interval, then one that is not
        decide(False, 2)
        decide(False, 2)
        self.assertEqual([(record["record"], record["allow"], record["reason"], record["prefillable"])
                          for record in self.records()],
                         [("delayer_decision", True, "first", "mixed"), ("delayer_decision", False, "delay", "mixed"),
                          ("delayer_decision", True, "fill", "all"), ("delayer_decision", False, "delay", "mixed"),
                          ("delayer_decision", True, "", "none"), ("delayer_decision", True, "ttft", "mixed"),
                          ("delayer_decision", False, "interval", "mixed"), ("delayer_decision", False, "delay", "mixed")])

    def test_tcp_slo_plans(self):
        policy = SimpleNamespace(dp_rank=1)
        planner = SimpleNamespace()

        def schedule(decision: int, ranks: list, chunks: list, latency: float) -> None:
            """One scheduling pass: begin_pass plans on every rank's state, as TCPSLOPrefill's does."""
            states = [SimpleNamespace(prefills=prefills, decode_kv=decode_kv) for prefills, decode_kv in ranks]
            plan = SimpleNamespace(decision=decision, latency=latency,
                                   chunks=[[SimpleNamespace(tokens=new, prefix=cached) for cached, new in rank]
                                           for rank in chunks])

            def original_plan(self, clock, ranks, in_flight):
                self_test.assertEqual((self, clock, ranks, in_flight), (planner, 12.5, states, True))
                return plan

            def begin_pass(self, running_batch):
                self_test.assertEqual((self, running_batch), (policy, "batch"))
                return steplog.around_tcp_slo_plan(original_plan, planner, 12.5, states, True)

            self.assertIs(steplog.around_tcp_slo_begin_pass(begin_pass, policy, "batch"), plan)

        self_test = self
        steplog.forward_gate.note_launch(41)                                  # the pass builds forward 42
        with mock.patch.dict(sys.modules, FAKE_SGLANG | FAKE_TCP_SLO):
            schedule(8, [(["p"], []), ([], [900, 70])], [[], []], 31.25)      # held: the next chunks wait
            schedule(11, [(["p"], []), (["q"], [901, 71])], [[(0, 512)], [(4096, 300), (0, 212)]], 63.5)
            schedule(7, [([], [513]), ([], [902, 72])], [[], []], 31.5)       # decodes only
            for _ in range(3):                                                # nothing left: only the first is logged
                schedule(7, [([], []), ([], [])], [[], []], 0.0)
            schedule(5, [(["r"], []), (["s"], [])], [[(0, 512)], [(0, 512)]], 47.0)
        records = self.records()
        for record in records:
            self.assertGreater(record.pop("time_ns"), 0)
            self.assertLessEqual(0, record.pop("plan_ms"))
            self.assertLess(record.pop("pass_ms"), 1000)
            self.assertEqual((record.pop("record"), record.pop("forward_ct")), ("delayer_decision", 42))
        keys = ("allow", "reason", "prefillable", "planned", "decode_kv", "predicted_ms")
        self.assertEqual([tuple(record[key] for key in keys) for record in records], [
            (False, "delay", "mixed", [], [900, 70], 31.25),
            (True, "ski_rental", "all", [[4096, 300], [0, 212]], [901, 71], 63.5),
            (True, "", "none", [], [902, 72], 31.5),
            (True, "", "none", [], [], 0.0),
            (True, "idle", "all", [[0, 512]], [], 47.0)])


@unittest.skipUnless(importlib.util.find_spec("sglang"), "SGLang does not import here; runs on the pod")
class HookTargetTest(unittest.TestCase):
    def test_targets_resolve_and_hooks_take_their_arguments(self):
        """Each hook binds the arguments SGLang passes its target: a leading one (the original for
        AROUND, the return value for AFTER), self and the required ones by position, the optional
        ones by name."""
        has_atom_delayer = importlib.util.find_spec(steplog.ATOM_DELAYER_MODULE) is not None
        has_tcp_slo = importlib.util.find_spec(steplog.TCP_SLO_MODULE) is not None
        for target, hook in (steplog.AROUND_HOOKS | steplog.AFTER_HOOKS
                             | (steplog.ATOM_AFTER_HOOKS if has_atom_delayer else {})
                             | (steplog.TCP_SLO_AROUND_HOOKS if has_tcp_slo else {})).items():
            with self.subTest(target=target):
                parameters = list(inspect.signature(pkgutil.resolve_name(target)).parameters.values())
                required = [p for p in parameters if p.kind is p.POSITIONAL_OR_KEYWORD and p.default is p.empty]
                optional = {p.name: None for p in parameters if p.default is not p.empty}
                inspect.signature(hook).bind(None, *[None] * len(required), **optional)


if __name__ == "__main__":
    unittest.main()
