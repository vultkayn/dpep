"""analysis/join.py (PLAN §7.1) on a synthetic step log: overlapped forwards and one after an idle gap,
an IDLE rank, a forward missing on one rank, GPU times, mock-prefix and delayer records going to the
next launch. CPU only; from the repository root:
    PYTHONPATH=~/thunderagent-replay python3 -m unittest discover -s tests
"""
import json
import tempfile
import unittest
from pathlib import Path

from analysis import join
from client import engine

MS = 1_000_000  # ns


def step_row(rank: int, forward_ct: int, launch_ms: float, result_ms: float, forward_mode: str = "DECODE") -> dict:
    return {"record": "step", "rank": rank, "forward_ct": forward_ct, "launch_ns": int(launch_ms * MS),
            "result_ns": int(result_ms * MS), "forward_mode": forward_mode, "graph_mode": "decode_graph",
            "padding_mode": "MAX_LEN", "local_tokens": 0 if forward_mode == "IDLE" else 8, "tokens_per_rank": [8, 8],
            "padded_tokens": 8, "decodes": 0 if forward_mode == "IDLE" else 8, "decode_kv_tokens": 0, "chunks": [],
            "waiting_requests": 0, "waiting_tokens": 0, "kv_tokens_in_use": 0}


def synthetic_step_log() -> tuple[list[dict], list[dict]]:
    """Forwards 1-3 overlapped (each launched before the previous result), 4 after an idle gap, 5 logged on
    rank 0 only. Rank 1 is IDLE in forward 3."""
    timings = {1: (0, 13), 2: (10, 23), 3: (20, 33), 4: (100, 112), 5: (110, 122)}   # launch, result (ms)
    steps = [step_row(rank, forward_ct, launch + rank * 0.1, result + rank * 0.2,
                      "IDLE" if (rank, forward_ct) == (1, 3) else "DECODE")
             for forward_ct, (launch, result) in timings.items() for rank in (0, 1) if (rank, forward_ct) != (1, 5)]
    device_times = [{"record": "device_time", "rank": rank, "forward_ct": forward_ct, "gpu_ms": 9.5,
                     "category": "decode"}
                    for forward_ct in (1, 2, 3) for rank in (0, 1)]
    decisions = [{"record": "delayer_decision", "rank": 0, "time_ns": int(t * MS), "allow": allow, "reason": reason,
                  "prefillable": "mixed"} for t, allow, reason in ((5, False, "delay"), (8, True, "wait_timeout"))]
    mock_prefixes = [{"record": "mock_prefix", "rank": 0, "rid": "r", "prefix_tokens": 4096, "start_ns": 15 * MS,
                      "end_ns": int(15.5 * MS), "outcome": "instantiated"}]
    return steps + device_times + decisions, mock_prefixes


class IterationTableTest(unittest.TestCase):
    def setUp(self):
        step_log, mock_prefixes = synthetic_step_log()
        self.iterations = join.iteration_table(step_log, mock_prefixes, [(2, 3)])

    def test_complete_forwards_only_and_their_step_times(self):
        self.assertEqual([iteration["forward_ct"] for iteration in self.iterations], [1, 2, 3, 4])
        # Overlapped: from the previous result to its own; after the idle gap, from its own launch.
        self.assertEqual([round(iteration["step_ms"], 3) for iteration in self.iterations], [13.1, 10, 10, 12.1])
        self.assertEqual(self.iterations[3]["start_ns"], int(100.1 * MS))

    def test_rank_columns(self):
        idle_rank = self.iterations[2]["ranks"][1]
        self.assertEqual((idle_rank["rank"], idle_rank["forward_mode"], idle_rank["local_tokens"]), (1, "IDLE", 0))
        self.assertEqual([iteration["ranks"][0]["gpu_ms"] for iteration in self.iterations], [9.5, 9.5, 9.5, None])
        self.assertEqual([iteration["profiled"] for iteration in self.iterations], [False, True, True, False])
        # The forwards on either side of the window can hold the profiler's start, or its stop and export.
        self.assertEqual([iteration["profiler_overhead"] for iteration in self.iterations], [True, False, False, True])

    def test_host_records_go_to_the_next_launch(self):
        self.assertEqual([iteration["ranks"][0]["mock_prefix_ms"] for iteration in self.iterations], [0, 0, 0.5, 0])
        self.assertEqual(self.iterations[1]["ranks"][0]["delayer_decision"],
                         {"allow": True, "reason": "wait_timeout", "prefillable": "mixed"})
        self.assertIsNone(self.iterations[1]["ranks"][1]["delayer_decision"])

    def test_reads_every_ranks_log(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            for rank in (0, 1):
                log_path = run_dir / engine.PLUGIN_LOGS_SUBDIR / "steplog" / f"rank{rank}.jsonl"
                log_path.parent.mkdir(parents=True, exist_ok=True)
                records = [{"record": "hooks", "rank": rank, "targets": []},
                           {"record": "device_time", "forward_ct": 1, "gpu_ms": 1.0, "category": "decode"}]
                log_path.write_text("".join(json.dumps(record) + "\n" for record in records))
            self.assertEqual([record["rank"] for record in join.read_plugin_log(run_dir, "steplog")], [0, 1])
            self.assertEqual(join.read_plugin_log(run_dir, "mock_prefix"), [])


if __name__ == "__main__":
    unittest.main()
