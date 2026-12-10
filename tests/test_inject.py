"""client/inject.py (PLAN §6.2) against tests/fake_engine.py: a small cells file run on one load, the
pacing on the step log, profile windows, the records, and the checks that fail loudly. CPU only; needs
aiohttp (in the SGLang image), skipped without it; from the repository root:
    PYTHONPATH=~/thunderagent-replay python3 -m unittest discover -s tests
"""
import asyncio
import json
import tempfile
import unittest
from pathlib import Path

import yaml

try:
    import aiohttp  # noqa: F401
except ModuleNotFoundError:
    raise unittest.SkipTest("aiohttp is not installed; it is in the SGLang image")

from client import engine, inject
from fake_engine import FakeEngine

ENGINE = yaml.safe_load((Path(__file__).resolve().parent.parent / "configs" / "engine.yaml").read_text())
N_RANKS = ENGINE["server_flags"]["attn_dp_size"]
ITERATION_S = 0.005   # long enough for a control call to return within one forward

# cells.yaml's keys with small values: the same sequence in ~1 s.
CELLS = {
    "decode_steps_between_injections": 3, "population_settle_steps": 2, "profiled_window_iterations": 10,
    "population_max_new_tokens": 1000, "token_id_seed": 0, "profile_lead_iterations": 4,
    "step_log_poll_s": 0.001, "engine_wait_timeout_s": 10, "injection_attempts": 5,
    "cells": [
        {"name": "D", "load": "sarathi", "plain_steps": 5, "profiled_steps": 4,
         "configs": [{"population": {"all": [2, 64]}}]},
        {"name": "L", "load": "large_chunk", "plain_repeats": 1, "profiled_repeats": 1,   # another load: skipped
         "configs": [{"population": {"all": [2, 64]}, "injections": [[0, 0, 40]]}]},
        {"name": "I", "load": "sarathi", "plain_repeats": 2, "profiled_repeats": 1,
         "configs": [{"population": {"all": [2, 64]}, "injections": [[0, 32, 8]]},
                     {"population": {1: [1, 32], 2: [1, 32]}, "injections": [[0, 0, 8]]}]},
        {"name": "S", "load": "sarathi", "plain_repeats": 1, "profiled_repeats": 1,
         "configs": [{"population": {"all": [1, 32]}, "injections": [[rank, 16, 8] for rank in range(N_RANKS)]}]},
        {"name": "I-alone", "load": "sarathi", "plain_repeats": 2, "profiled_repeats": 2,
         "configs": [{"population": {}, "injections": [[0, 16, 8]]}]},
    ]}


class RunCellsTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.run_dir = Path(self.directory.name) / "sarathi"
        self.gate_dir = Path(self.directory.name) / "gates"
        self.fake_engine = FakeEngine(self.run_dir / engine.PLUGIN_LOGS_SUBDIR, N_RANKS, ITERATION_S, self.gate_dir)
        self.engine_config = dict(ENGINE, server_url=self.fake_engine.start(), admission_gate_dir=str(self.gate_dir))

    def tearDown(self):
        self.fake_engine.stop()
        self.directory.cleanup()

    def run_cells(self, cells_config: dict) -> list[dict]:
        cells = [cell for cell in cells_config["cells"] if cell["load"] == "sarathi"]
        records_path = self.run_dir / "cells.jsonl"
        asyncio.run(inject.run_cells(self.engine_config, cells_config, cells, self.run_dir, records_path))
        return [json.loads(line) for line in records_path.read_text().splitlines()]

    def test_runs_every_configuration_of_the_load(self):
        records = self.run_cells(CELLS)
        configs = [record for record in records if record["record"] == "config"]
        injections = [record for record in records if record["record"] == "injection"]
        windows = [record for record in records if record["record"] == "profile_window"]
        self.assertEqual([(config["cell"], config["config_index"]) for config in configs],
                         [("D", 0), ("I", 0), ("I", 1), ("S", 0), ("I-alone", 0)])
        # Every repeat ran, the last attempt of each with its injections in one iteration.
        repeats = {}
        for injection in injections:
            repeats.setdefault((injection["cell"], injection["config_index"], injection["repeat"]), {}).setdefault(
                injection["attempt"], []).append(injection["forward_ct"])
        self.assertEqual(len(repeats), 3 + 3 + 2 + 4)
        for attempts in repeats.values():
            self.assertEqual(len(set(attempts[max(attempts)])), 1, attempts)

        # The windows are the engine's, every rank started them on time, and their traces are written.
        self.assertEqual([(window["profile_id"], window["first_forward_ct"], window["last_forward_ct"])
                          for window in windows], self.fake_engine.profile_windows)
        for window in windows:
            traced = window["last_forward_ct"] - window["first_forward_ct"] + 1
            self.assertEqual(traced, 1 if window["cell"] == "I-alone" else window["num_steps"])
            self.assertEqual(len(list(Path(window["trace_dir"]).glob("*.trace.json.gz"))), N_RANKS)
        self.assertEqual({window["num_steps"] for window in windows if window["cell"] != "D"}, {10, None})

        # A profiled injection is in its window; injections are separated by pure decode steps.
        windows_by_id = {window["profile_id"]: window for window in windows}
        for injection in injections:
            if injection["profile_id"] is not None:
                window = windows_by_id[injection["profile_id"]]
                self.assertLessEqual(window["first_forward_ct"], injection["forward_ct"])
                self.assertLessEqual(injection["forward_ct"], window["last_forward_ct"])
        i_forward_cts = [injection["forward_ct"] for injection in injections if injection["cell"] == "I"
                         and injection["config_index"] == 0]
        gaps = [later - earlier for earlier, later in zip(i_forward_cts, i_forward_cts[1:])]
        self.assertTrue(all(gap > CELLS["decode_steps_between_injections"] for gap in gaps), gaps)
        for config in configs:
            if config["cell"] != "I-alone":
                self.assertGreaterEqual(config["settled_forward_ct"],
                                        config["first_forward_ct"] + CELLS["population_settle_steps"])

        # What was sent: pinned populations and injections, no two sharing a radix-tree prefix (D10).
        bodies = self.fake_engine.received_bodies
        self.assertEqual(len({body["rid"] for body in bodies}), len(bodies))
        self.assertEqual(len({tuple(body["input_ids"][:2]) for body in bodies}), len(bodies))
        by_rid = {body["rid"]: body for body in bodies}
        for injection in injections:
            body = by_rid[injection["rid"]]
            self.assertEqual((body["routed_dp_rank"], len(body["input_ids"]),
                              body["sampling_params"]["max_new_tokens"]),
                             (injection["rank"], injection["history_tokens"] + injection["chunk_tokens"], 1))
            self.assertEqual(injection["meta_info"]["cached_tokens"], injection["history_tokens"])
        population_bodies = [body for body in bodies if body["rid"].startswith("I-c1-")
                             and body["sampling_params"]["max_new_tokens"] > 1]
        self.assertEqual([(body["routed_dp_rank"], len(body["input_ids"]),
                           body["kv_hints"]["actions"][0]["payload"]["prefix_tokens"])
                          for body in population_bodies], [(1, 32, 31), (2, 32, 31)])

        # Every population was aborted, and the cache flushed once, before the first configuration.
        self.assertEqual((self.fake_engine.requests, self.fake_engine.abort_count, self.fake_engine.flush_count),
                         ([], len(configs), 1))

    def test_fails_when_the_population_ends_before_its_abort(self):
        cells_config = dict(CELLS, population_max_new_tokens=4, cells=CELLS["cells"][:1])
        with self.assertRaisesRegex(AssertionError, "population request ended"):
            self.run_cells(cells_config)

    def s_cell_records(self) -> list[dict]:
        cells_config = dict(CELLS, cells=[cell for cell in CELLS["cells"] if cell["name"] == "S"])
        return [record for record in self.run_cells(cells_config) if record["record"] == "injection"]

    def test_admits_injections_together_however_late_one_reaches_its_rank(self):
        self.fake_engine.late_arrivals, self.fake_engine.late_arrival_forwards = 1, 3   # the first attempt's last rank
        injections = self.s_cell_records()
        self.assertEqual({injection["attempt"] for injection in injections}, {0})
        first_attempt = [injection["forward_ct"] for injection in injections if injection["repeat"] == 0]
        self.assertEqual(len(first_attempt), N_RANKS)
        self.assertEqual(len(set(first_attempt)), 1)
        self.assertEqual(list(self.gate_dir.iterdir()), [])   # every gate's files removed

    def test_attempts_a_repeat_again_until_its_injections_run_in_one_iteration(self):
        self.fake_engine.late_releases = 1   # the first attempt's last rank runs one forward late
        injections = self.s_cell_records()
        first_attempt = [injection["forward_ct"] for injection in injections
                         if (injection["repeat"], injection["attempt"]) == (0, 0)]
        self.assertEqual(len(set(first_attempt)), 2)
        self.assertGreaterEqual(max(injection["attempt"] for injection in injections if injection["repeat"] == 0), 1)

    def test_fails_when_injections_never_run_in_one_iteration(self):
        self.fake_engine.late_releases = 10 ** 6
        with self.assertRaisesRegex(AssertionError, "never ran in one iteration"):
            self.s_cell_records()

    def test_fails_when_an_injection_is_never_scheduled(self):
        self.fake_engine.late_releases, self.fake_engine.late_release_forwards = 1, 10 ** 9
        cells_config = dict(CELLS, engine_wait_timeout_s=0.5,
                            cells=[cell for cell in CELLS["cells"] if cell["name"] == "S"])
        with self.assertRaisesRegex(AssertionError, "no chunk of"):
            self.run_cells(cells_config)

    def test_fails_when_an_injection_never_reaches_its_rank(self):
        self.fake_engine.late_arrivals, self.fake_engine.late_arrival_forwards = 1, 10 ** 9
        cells_config = dict(CELLS, engine_wait_timeout_s=0.5,
                            cells=[cell for cell in CELLS["cells"] if cell["name"] == "S"])
        with self.assertRaisesRegex(AssertionError, "no hold of"):
            self.run_cells(cells_config)

    def test_fails_when_a_population_request_is_retracted(self):
        self.fake_engine.retract_at_forward_ct = 5   # during the D cell's plain steps
        with self.assertRaisesRegex(AssertionError, "population request retracted"):
            self.run_cells(dict(CELLS, cells=CELLS["cells"][:1]))

    def test_refuses_a_run_directory_that_already_holds_cells(self):
        cells_config = dict(CELLS, cells=CELLS["cells"][:1])
        self.run_cells(cells_config)
        with self.assertRaisesRegex(AssertionError, "cells already run"):
            self.run_cells(cells_config)

    def test_fails_when_the_first_cell_has_no_population(self):
        cells_config = dict(CELLS, cells=CELLS["cells"][-1:])
        with self.assertRaisesRegex(AssertionError, "needs a population"):
            self.run_cells(cells_config)


class RankPopulationsTest(unittest.TestCase):
    def test_all_listed_and_empty_ranks(self):
        self.assertEqual(inject.rank_populations({"all": [8, 16384]}, 4), [(8, 16384)] * 4)
        self.assertEqual(inject.rank_populations({0: [8, 49152], 2: [8, 16384]}, 4),
                         [(8, 49152), (0, 0), (8, 16384), (0, 0)])
        self.assertEqual(inject.rank_populations({}, 4), [(0, 0)] * 4)
        with self.assertRaises(AssertionError):
            inject.rank_populations({4: [8, 16384]}, 4)


if __name__ == "__main__":
    unittest.main()
