"""ivsg.pd_log against fake SGLang objects: an arrival record per request a prefill server queues, a done record per request
whose transfer ended, with its stage stamps, cache hit and bytes; nothing from a colocated or a decode server. CPU only, no
SGLang needed; from the repository root:
    python3 -m unittest tests.test_pd_log
"""
import importlib
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

FAKE_SGLANG = {name: types.ModuleType(name) for name in ("sglang", "sglang.srt", "sglang.srt.runtime_context")}
FAKE_SGLANG["sglang.srt.runtime_context"].get_parallel = lambda: SimpleNamespace(attn_dp_rank=0, attn_tp_rank=0,
                                                                                attn_tp_size=2)
with mock.patch.dict(sys.modules, FAKE_SGLANG):
    for module_name in ("ivsg.rank_log", "ivsg.pd_log"):
        sys.modules.pop(module_name, None)
    pd_log = importlib.import_module("ivsg.pd_log")
    rank_log = sys.modules["ivsg.rank_log"]   # this file's instance, bound to the fakes above
for module_name in ("ivsg.rank_log", "ivsg.pd_log"):   # the other test files bind their own
    sys.modules.pop(module_name, None)


class FINISH_ABORT:  # noqa: N801: SGLang's name, which the plugin compares
    pass


class FINISH_LENGTH:  # noqa: N801
    pass


def scheduler(mode: str) -> SimpleNamespace:
    return SimpleNamespace(disaggregation_mode=SimpleNamespace(value=mode))


def request(rid: str, finished_reason, **stamps) -> SimpleNamespace:
    stats = dict.fromkeys(pd_log.STAGE_STAMPS.values(), 0.0) | {"transfer_total_mb": 1536.0, "transfer_speed_gb_s": 40.0}
    return SimpleNamespace(rid=rid, origin_input_ids=[0] * 100, cached_tokens=60, disagg_decode_prefix_len=0,
                           finished_reason=finished_reason, time_stats=SimpleNamespace(**(stats | stamps)))


class PdLogTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.log = Path(directory.name) / "pd_log" / "rank0.jsonl"
        environment = mock.patch.dict(os.environ, {"IVSG_LOG_DIR": directory.name})
        environment.start()
        self.addCleanup(environment.stop)
        self.addCleanup(self.reset)

    def reset(self):
        for log_file in rank_log._log_files.values():
            log_file.close()
        rank_log._log_files.clear()
        rank_log._writes_rank_logs = None

    def records(self) -> list[dict]:
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def test_a_prefill_server_logs_arrivals_and_transfers(self):
        sent = request("a", FINISH_LENGTH(), scheduler_recv_time=1.0, prefill_finished_time=1.25,
                       prefill_kv_transfer_finish_time=1.5)
        pd_log.after_add_request_to_queue(None, scheduler("prefill"), sent)
        pd_log.after_add_request_to_queue(None, scheduler("prefill"), sent, is_retracted=True)   # no second arrival
        self.assertIsNone(pd_log.after_process_transfer_queue([], scheduler("prefill")))   # the hook keeps the return value
        pd_log.after_process_transfer_queue([sent, request("b", FINISH_ABORT())], scheduler("prefill"))
        hooks, arrival, done, aborted = self.records()
        self.assertEqual(hooks, {"record": "hooks", "rank": 0, "targets": pd_log.HOOK_TARGETS})
        self.assertEqual((arrival["record"], arrival["rid"], arrival["prompt_tokens"]), ("arrival", "a", 100))
        self.assertEqual((done["status"], done["received_ns"], done["prefill_finished_ns"], done["transfer_finished_ns"]),
                         ("sent", 1_000_000_000, 1_250_000_000, 1_500_000_000))
        self.assertIsNone(done["forward_entry_ns"])   # a stamp never set
        self.assertEqual((done["cached_tokens"], done["transfer_mb_rank"], done["attn_tp_size"]), (60, 1536.0, 2))
        self.assertEqual((aborted["rid"], aborted["status"]), ("b", "aborted"))

    def test_other_servers_log_nothing(self):
        for mode in ("null", "decode"):
            pd_log.after_add_request_to_queue(None, scheduler(mode), request("a", None))
        self.assertFalse(self.log.exists())


if __name__ == "__main__":
    unittest.main()
