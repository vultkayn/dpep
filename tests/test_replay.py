"""client/replay.py (PLAN §6.3) against tests/fake_engine.py: the open loop's send times, records and
stop, and the closed loop's requests in system. CPU only; needs aiohttp (in the SGLang image), skipped
without it; from the repository root:
    PYTHONPATH=~/thunderagent-replay python3 -m unittest discover -s tests
"""
import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path

import yaml

try:
    import aiohttp  # noqa: F401
except ModuleNotFoundError:
    raise unittest.SkipTest("aiohttp is not installed; it is in the SGLang image")

from client import replay
from fake_engine import FakeEngine

ENGINE = yaml.safe_load((Path(__file__).resolve().parent.parent / "configs" / "engine.yaml").read_text())
TOKEN_ID_RANGE = tuple(ENGINE["random_token_id_range"])
ITERATION_S = 0.005
SEND_TOLERANCE_MS = 50   # asyncio timers on a loaded test machine


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.output_path = Path(self.directory.name) / "replays" / "run.jsonl"
        self.fake_engine = FakeEngine(Path(self.directory.name) / "plugin_logs", 4, ITERATION_S,
                                      Path(self.directory.name) / "gates")
        self.server_url = self.fake_engine.start()

    def tearDown(self):
        self.fake_engine.stop()
        self.directory.cleanup()

    async def replay_open_loop(self, request_list: list[dict], measured: range) -> None:
        """replay.replay_open_loop of request_list on the fake engine, its start published to a future."""
        await replay.replay_open_loop(self.server_url, request_list, measured, "replay-test", TOKEN_ID_RANGE, 42,
                                      self.output_path, asyncio.get_running_loop().create_future())

    def read_run(self) -> tuple[dict, list[dict]]:
        header, *records = (json.loads(line) for line in self.output_path.read_text().splitlines())
        return header, records

    def test_open_loop_sends_at_arrival_and_stops_after_the_measured_requests(self):
        request_list = [{"arrival_time": 30.0 * index, "prefix": 40, "n_prefill": 8, "n_decode": 4 + index}
                        for index in range(8)]
        request_list.append({"arrival_time": 60_000.0, "prefix": 40, "n_prefill": 8, "n_decode": 4})
        measured = range(2, 7)
        asyncio.run(self.replay_open_loop(request_list, measured))
        header, records = self.read_run()
        self.assertEqual((header["record"], header["measured_indices"]), ("replay", [2, 7]))
        self.assertEqual([record["index"] for record in records], list(range(9)))
        for record in records[:8]:
            send_ms = (record["send_ns"] - header["start_ns"]) / 1e6
            self.assertAlmostEqual(send_ms, record["arrival_time"], delta=SEND_TOLERANCE_MS)
        for record in (records[index] for index in measured):
            self.assertEqual(len(record["token_ns"]), record["n_decode"])
            self.assertEqual(record["token_ns"], sorted(record["token_ns"]))
            self.assertLessEqual(record["send_ns"], record["token_ns"][0])
            self.assertLessEqual(record["token_ns"][-1], record["end_ns"])
            self.assertEqual(record["meta_info"]["finish_reason"]["type"], "length")
        self.assertIsNone(records[8]["send_ns"])   # its arrival came after the run had stopped
        self.assertEqual((self.fake_engine.requests, self.fake_engine.abort_count), ([], 1))
        for body in self.fake_engine.received_bodies:   # unpinned, streamed, prefix as a mock prefix
            self.assertEqual((body["routed_dp_rank"], body["stream"], len(body["input_ids"]),
                              body["kv_hints"]["actions"][0]["payload"]["prefix_tokens"]), (None, True, 48, 40))

    def test_probe_keeps_its_requests_in_system(self):
        request_list = [{"arrival_time": 0.0, "prefix": 16, "n_prefill": 4, "n_decode": 3}] * 400
        start_s = time.monotonic()
        asyncio.run(replay.probe_ceiling(self.server_url, request_list, 3, 0.5, "probe-test", TOKEN_ID_RANGE, 43,
                                         self.output_path))
        self.assertLess(time.monotonic() - start_s, 1.5)
        header, records = self.read_run()
        self.assertEqual((header["record"], header["requests_in_system"]), ("ceiling_probe", 3))
        self.assertEqual([record["index"] for record in records], list(range(len(records))))
        completed = [record for record in records if record["end_ns"] is not None]
        self.assertGreater(len(completed), 10)
        self.assertTrue(all(len(record["token_ns"]) == 3 for record in completed))
        self.assertEqual(self.fake_engine.max_requests_in_system, 3)
        self.assertEqual(self.fake_engine.requests, [])

    def test_probe_fails_when_its_request_list_runs_out(self):
        request_list = [{"arrival_time": 0.0, "prefix": 16, "n_prefill": 4, "n_decode": 3}] * 5
        with self.assertRaisesRegex(AssertionError, "ran out"):
            asyncio.run(replay.probe_ceiling(self.server_url, request_list, 2, 30.0, "probe-test", TOKEN_ID_RANGE,
                                             43, self.output_path))


if __name__ == "__main__":
    unittest.main()
