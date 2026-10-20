"""ivsg.dispatch_log (PLAN §7.4) against a fake DP controller that routes as SGLang v0.5.22's does: each
unpinned pick logged with the loads it saw, ties to fewer requests, pinned requests not logged, the log
the controller's own. CPU only, no SGLang needed; from the repository root:
    PYTHONPATH=~/thunderagent-replay python3 -m unittest discover -s tests
The hook's target and parameters are checked against the real SGLang where it imports (the pod).
"""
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
from unittest import mock


def fake_module(name: str, **attributes) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    return module


def no_rank():
    raise AssertionError("the DP controller has no attention-DP rank")


FAKE_SGLANG = {name: fake_module(name) for name in ("sglang", "sglang.srt")}
FAKE_SGLANG["sglang.srt.runtime_context"] = fake_module("runtime_context", get_parallel=no_rank)
with mock.patch.dict(sys.modules, FAKE_SGLANG):
    for module_name in ("ivsg.rank_log", "ivsg.dispatch_log"):
        sys.modules.pop(module_name, None)
    dispatch_log = importlib.import_module("ivsg.dispatch_log")
    rank_log = sys.modules["ivsg.rank_log"]   # this file's instance, bound to the fakes above


class FakeDPBudget:
    """DPBudget's counts and its total_tokens dispatch (data_parallel_controller.py:107-140)."""

    def __init__(self, total_tokens: list[int], total_requests: list[int]):
        self.total_tokens, self.total_requests = total_tokens, total_requests

    def dispatch(self, estimated_tokens: int) -> int:
        target_rank = min(range(len(self.total_tokens)), key=lambda i: (self.total_tokens[i], self.total_requests[i]))
        self.total_requests[target_rank] += 1
        self.total_tokens[target_rank] += estimated_tokens
        return target_rank


def total_tokens_scheduler(controller: SimpleNamespace, req: SimpleNamespace) -> None:
    """DataParallelController.total_tokens_scheduler (:840-847), with the pinned path of
    maybe_external_dp_rank_routing (:787-800)."""
    if req.routed_dp_rank is not None:
        controller.sent.append((req.rid, req.routed_dp_rank))
        return
    controller.sent.append((req.rid, controller.dp_budget.dispatch(len(req.input_ids))))


class AroundTotalTokensSchedulerTest(unittest.TestCase):
    def setUp(self):
        self.log_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.log_dir.cleanup)
        environment = mock.patch.dict(os.environ, {"IVSG_LOG_DIR": self.log_dir.name})
        environment.start()
        self.addCleanup(environment.stop)
        self.addCleanup(self.close_logs)
        self.controller = SimpleNamespace(dp_budget=FakeDPBudget([300, 100, 100, 500], [2, 3, 1, 1]), sent=[])

    @staticmethod
    def close_logs() -> None:
        for log_file in rank_log._log_files.values():
            log_file.close()
        rank_log._log_files.clear()

    def route(self, rid: str, n_input_tokens: int, routed_dp_rank: int | None = None) -> None:
        req = SimpleNamespace(rid=rid, input_ids=[0] * n_input_tokens, routed_dp_rank=routed_dp_rank)
        dispatch_log.around_total_tokens_scheduler(total_tokens_scheduler, self.controller, req)

    def test_picks_with_the_loads_they_saw(self):
        self.route("a", 250)            # ranks 1 and 2 tie on tokens: rank 2, fewer requests
        self.route("pinned", 70, 0)     # pinned: no pick
        self.route("b", 40)             # rank 1 now has the fewest tokens
        self.assertEqual(self.controller.sent, [("a", 2), ("pinned", 0), ("b", 1)])
        hooks, *picks = map(json.loads, (Path(self.log_dir.name) / "dispatch.jsonl").read_text().splitlines())
        self.assertEqual(hooks, {"record": "hooks", "targets": [dispatch_log.TOTAL_TOKENS_SCHEDULER_TARGET]})
        for pick in picks:
            self.assertIsInstance(pick.pop("time_ns"), int)
        self.assertEqual(picks, [
            {"record": "pick", "rid": "a", "tokens_per_rank": [300, 100, 100, 500], "requests_per_rank": [2, 3, 1, 1],
             "estimated_tokens": 250, "winner": 2},
            {"record": "pick", "rid": "b", "tokens_per_rank": [300, 100, 350, 500], "requests_per_rank": [2, 3, 2, 1],
             "estimated_tokens": 40, "winner": 1}])


@unittest.skipUnless(importlib.util.find_spec("sglang"), "SGLang does not import here; runs on the pod")
class HookTargetTest(unittest.TestCase):
    def test_target_resolves_with_the_hooks_parameters(self):
        target = pkgutil.resolve_name(dispatch_log.TOTAL_TOKENS_SCHEDULER_TARGET)
        target_parameters = list(inspect.signature(target).parameters)
        hook_parameters = list(inspect.signature(dispatch_log.around_total_tokens_scheduler).parameters)
        self.assertEqual(target_parameters[1:], hook_parameters[2:])   # after (self) and (original, self)


if __name__ == "__main__":
    unittest.main()
