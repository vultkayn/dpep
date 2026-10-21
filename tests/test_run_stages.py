"""client/run_stages.py (PLAN §6.1, §6.4): the resume after a failed step, and the replay's chunk-triggered
profile windows (D17) against tests/fake_engine.py, on a busy and on an idle engine, a window still
pending or open when the replay stops included. CPU only; needs aiohttp (in the SGLang image), skipped without it; from the repository root:
    PYTHONPATH=~/thunderagent-replay python3 -m unittest discover -s tests
"""
import asyncio
import json
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import yaml

try:
    import aiohttp  # noqa: F401
except ModuleNotFoundError:
    raise unittest.SkipTest("aiohttp is not installed; it is in the SGLang image")

from client import engine, inject, run_stages
from client import requests as client_requests
from fake_engine import FakeEngine

CONFIGS = Path(__file__).resolve().parent.parent / "configs"
N_RANKS = 4
ITERATION_S = 0.005
SAMPLING = {"interval_s": 0.1, "iterations": 8, "pre_arrival_iterations": 2, "start_delivery_s": 0.02,
            "lead_margin_iterations": 2, "step_estimate_iterations": 8, "idle_request_lead_s": 0.06,
            "chunk_delay_iterations": {"sarathi": 0}, "step_log_read_s": 0.01}   # replay.yaml's, scaled to the fake
SEND_TOLERANCE_MS = 30


class ResumeTest(unittest.TestCase):
    def test_a_rerun_skips_finished_steps_in_a_new_run_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            configs_dir = Path(directory) / "configs"
            shutil.copytree(CONFIGS, configs_dir)
            (configs_dir / "stages_test.yaml").write_text(yaml.safe_dump([{"load": None, "steps": ["first", "second"]}]))
            platform = yaml.safe_load((configs_dir / "platform_rtx6000.yaml").read_text())
            (configs_dir / "platform_test.yaml").write_text(yaml.safe_dump(dict(platform, stages_file="stages_test.yaml")))
            calls = []

            def step(name: str, fails: bool):
                def run(run, stage_index, stage, run_dir):
                    calls.append((name, run_dir.name))
                    assert not fails, f"{name} failed"
                return run

            results_dir = Path(directory) / "results"
            with mock.patch.dict(run_stages.STEPS, {"first": step("first", False), "second": step("second", True)}):
                with self.assertRaisesRegex(AssertionError, "second failed"):
                    run_stages.run_platform(configs_dir, "test", results_dir)
            with mock.patch.dict(run_stages.STEPS, {"first": step("first", False), "second": step("second", False)}):
                run_stages.run_platform(configs_dir, "test", results_dir)
                run_stages.run_platform(configs_dir, "test", results_dir)   # all finished: nothing runs
            self.assertEqual(calls, [("first", "0-no_engine-1"), ("second", "0-no_engine-1"), ("second", "0-no_engine-2")])
            finished = [json.loads(line) for line in (results_dir / "test" / "steps.jsonl").read_text().splitlines()]
            self.assertEqual([(record["step"], Path(record["run_dir"]).name) for record in finished],
                             [("first", "0-no_engine-1"), ("second", "0-no_engine-2")])
            self.assertTrue((results_dir / "test" / "0-no_engine-2" / "configs" / "cells.yaml").exists())


class SampledWindowsTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.run_dir = Path(self.directory.name) / "run"
        gate_dir = Path(self.directory.name) / "gates"
        self.fake_engine = FakeEngine(self.run_dir / engine.PLUGIN_LOGS_SUBDIR, N_RANKS, ITERATION_S, gate_dir)
        read_config = lambda name: yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())
        configs = {"engine": dict(read_config("engine"), server_url=self.fake_engine.start(),
                                  admission_gate_dir=str(gate_dir)),
                   "replay": dict(read_config("replay"), sampled_windows=SAMPLING),
                   "cells": dict(read_config("cells"), step_log_poll_s=0.001, engine_wait_timeout_s=10)}
        self.run = run_stages.PlatformRun(configs, CONFIGS, "test", Path(self.directory.name), {})
        self.follower = inject.StepLogFollower(self.run_dir / engine.PLUGIN_LOGS_SUBDIR / "steplog", N_RANKS, 0.001, 10)

    def tearDown(self):
        self.fake_engine.stop()
        self.directory.cleanup()

    def replay(self, request_list: list[dict]) -> tuple[list[dict], dict, list[dict]]:
        """The replay of request_list with sampled windows on the fake engine: its windows, and its records'
        header and requests."""
        records_path = self.run_dir / "replays" / "run.jsonl"
        windows = asyncio.run(run_stages.replay_with_sampled_windows(self.run, self.run_dir, request_list, "run",
                                                                     records_path, "sarathi"))
        header, *records = (json.loads(line) for line in records_path.read_text().splitlines())
        return windows, header, records

    def assert_windows_catch_their_requests(self, windows: list[dict], header: dict, records: list[dict]) -> None:
        """The windows are those the engine traced (one still pending at the stop cleared by an empty one,
        and dropped), nothing is left pending for the next replay, each was requested at least interval_s
        after the previous one, each sampled request that ran had its first chunk in its window, and every
        request was sent at its arrival, whatever the sampling did."""
        self.assertEqual([(window["profile_id"], window["first_forward_ct"], window["last_forward_ct"]) for window in windows],
                         [traced for traced in self.fake_engine.profile_windows if traced[2] >= traced[1]])
        self.assertIsNone(self.fake_engine.profile)
        gaps_ns = [later["requested_ns"] - earlier["requested_ns"] for earlier, later in zip(windows, windows[1:])]
        self.assertTrue(all(gap_ns >= SAMPLING["interval_s"] * 1e9 for gap_ns in gaps_ns), gaps_ns)
        self.follower.read_new_rows()
        for window in windows:
            chunk_forward_cts = [chunk["forward_ct"] for chunk in self.follower.chunks.get(window["sampled_rid"], ())]
            if chunk_forward_cts:   # the sampled request was sent and ran
                self.assertTrue(window["first_forward_ct"] <= min(chunk_forward_cts) <= window["last_forward_ct"], window)
                self.assertTrue(window["caught_sampled_chunk"] and window["chunk_forwards"] >= 1, window)
        self.assertTrue(any(window["caught_sampled_chunk"] for window in windows), windows)
        for record in (record for record in records if record["send_ns"] is not None):
            self.assertAlmostEqual((record["send_ns"] - header["start_ns"]) / 1e6, record["arrival_time"],
                                   delta=SEND_TOLERANCE_MS)

    def test_windows_on_a_busy_engine_open_ahead_of_their_requests(self):
        request_list = [{"arrival_time": 40.0 * index, "prefix": 16, "n_prefill": 8, "n_decode": 60} for index in range(20)]
        windows, header, records = self.replay(request_list)
        self.assertGreaterEqual(len(windows), 2)
        self.assertFalse(any(window["engine_idle"] for window in windows))
        self.assert_windows_catch_their_requests(windows, header, records)
        self.assertTrue(all(Path(window["trace_dir"]).is_dir() for window in windows))

    def test_windows_on_an_idle_engine_open_at_their_requests_chunk(self):
        request_list = [{"arrival_time": 150.0 * index, "prefix": 16, "n_prefill": 8, "n_decode": 3} for index in range(8)]
        windows, header, records = self.replay(request_list)
        self.assertGreaterEqual(len(windows), 2)
        self.assertTrue(all(window["engine_idle"] for window in windows))
        self.assert_windows_catch_their_requests(windows, header, records)
        for window in (window for window in windows if window["caught_sampled_chunk"]):
            self.assertEqual(window["sampled_first_chunk_forward_ct"], window["first_forward_ct"])

    def window(self, profile_id: str, first_forward_ct: int, num_steps: int) -> dict:
        trace_dir = self.run_dir / engine.TRACES_SUBDIR / profile_id
        engine.start_profile(self.run.configs["engine"]["server_url"], trace_dir, first_forward_ct, num_steps, ["GPU"], profile_id)
        return {"record": "profile_window", "profile_id": profile_id, "trace_dir": str(trace_dir),
                "num_steps": num_steps, "first_forward_ct": first_forward_ct, "last_forward_ct": None,
                "sampled_rid": "r"}

    def test_a_window_open_when_the_replay_stops_is_ended(self):
        engine_config = self.run.configs["engine"]
        body = client_requests.generate_request_body("r", [1, 2], 0, 10_000, stream=False, routed_dp_rank=0)

        async def decode_then_abort() -> list[dict]:
            async with aiohttp.ClientSession(engine_config["server_url"]) as session:
                request = asyncio.create_task(session.post("/generate", data=body))
                await asyncio.sleep(0.05)
                windows = [self.window("open", self.fake_engine.forward_ct + 2, 1000)]
                await asyncio.sleep(0.05)
                engine.abort_all_requests(engine_config["server_url"])
                (await request).close()
                return windows

        windows = asyncio.run(decode_then_abort())
        time.sleep(0.05)
        run_stages.end_profile_windows(self.follower, engine_config, windows)
        self.assertEqual(windows[0]["last_forward_ct"], self.fake_engine.profile_windows[0][2])
        self.assertIsNone(self.fake_engine.profile)

    def test_a_window_pending_when_the_replay_stops_is_dropped(self):
        engine_config = self.run.configs["engine"]
        windows = [self.window("pending", 1000, 6)]
        run_stages.end_profile_windows(self.follower, engine_config, windows)
        self.assertEqual(windows, [])
        self.assertIsNone(self.fake_engine.profile)
        self.assertFalse((self.run_dir / engine.TRACES_SUBDIR / "pending").exists())


if __name__ == "__main__":
    unittest.main()
