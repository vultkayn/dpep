"""analysis/to_sim_trace.py (PLAN §7.4) on a synthetic replay of three requests on two ranks, with its step
log, trace costs, dispatch log and PrefillDelayer decisions: the trace's modelled and measured fields,
and its loading in visualize.Trace (needs matplotlib; that part skips without it). CPU only; from the
repository root:
    PYTHONPATH=~/thunderagent-replay python3 -m unittest discover -s tests
"""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import simulator
import yaml

from analysis import compare, to_sim_trace, traces
from client import engine
from client import requests as client_requests

CONFIGS = Path(__file__).resolve().parent.parent / "configs"
REPLAY = yaml.safe_load((CONFIGS / "replay.yaml").read_text())
COSTS = {"latency": 5.0, "latency_prefill": 10.0, "alpha": 0.0, "beta": 1e-6, "beta_decode": 1e-5, "gamma": 0.01}
START_NS, MS = 10**9, 10**6


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record) + "\n" for record in records))


def step(rank: int, forward_ct: int, launch_ms: float, result_ms: float, decodes: list[int],
         chunks: list[tuple[str, int, int]]) -> dict:
    """A step row: decodes, the KV of each; chunks, (rid, prefix_tokens, chunk_tokens) each."""
    local_tokens = len(decodes) + sum(chunk_tokens for _, _, chunk_tokens in chunks)
    return {"record": "step", "rank": rank, "forward_ct": forward_ct, "launch_ns": START_NS + launch_ms * MS,
            "result_ns": START_NS + result_ms * MS, "forward_mode": "MIXED" if local_tokens else "IDLE",
            "graph_mode": "eager", "padding_mode": "SUM_LEN", "local_tokens": local_tokens,
            "padded_tokens": local_tokens,
            "tokens_per_rank": None, "decodes": len(decodes), "decode_kv_tokens": sum(decodes),
            "chunks": [{"rid": rid, "prefix_tokens": prefix, "chunk_tokens": tokens} for rid, prefix, tokens in chunks],
            "waiting_requests": forward_ct, "waiting_tokens": 100 * forward_ct, "kv_tokens_in_use": 1000 * forward_ct}


class BuildTraceTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        directory = Path(self.directory.name)
        self.request_list = client_requests.generate_request_list(REPLAY["workload"], 3, 5e-4, REPLAY["seed"])
        self.simulator_args = (REPLAY["policies"]["prefill_delayer"]["simulator_args"]
                               + client_requests.simulator_workload_args(REPLAY["workload"], 3, 5e-4, REPLAY["seed"])
                               + compare.simulator_system_args({"server_flags": {"attn_dp_size": 2}},
                                                               {"kv_pool_tokens": 688128}, REPLAY,
                                                               REPLAY["simulator_load_balancer"]))
        self.cost_file = directory / "costs.yaml"
        self.cost_file.write_text(yaml.safe_dump(COSTS))
        self.run_dir = directory / "load"
        rids = [client_requests.request_id("nominal-prefill_delayer", index) for index in range(3)]
        lengths = [(request["prefix"], request["n_prefill"]) for request in self.request_list]
        logs = self.run_dir / engine.PLUGIN_LOGS_SUBDIR
        # Request 0 on rank 0 at forward 1; request 1 on rank 1 at 2; request 2 on rank 0 at 3, next to 0's decode.
        # Forward 0, before the replay, closes when forward 1 starts.
        context = [prefix + n_prefill for prefix, n_prefill in lengths]
        steps = [[step(0, 0, -20, -10, [], []), step(0, 1, 0, 30, [], [(rids[0], *lengths[0])]),
                  step(0, 2, 20, 50, [context[0]], []), step(0, 3, 40, 80, [context[0] + 1], [(rids[2], *lengths[2])])],
                 [step(1, 0, -20, -10, [], []), step(1, 1, 0, 30, [], []),
                  step(1, 2, 20, 50, [], [(rids[1], *lengths[1])]), step(1, 3, 40, 80, [context[1]], [])]]
        decisions = [{"record": "delayer_decision", "time_ns": START_NS + t * MS, "allow": True, "reason": reason,
                      "prefillable": "mixed"} for t, reason in ((-1, "wait_timeout"), (19, "no_wait"), (39, "no_wait"))]
        for rank in (0, 1):
            write_jsonl(logs / "steplog" / f"rank{rank}.jsonl",
                        [{"record": "hooks", "rank": rank, "targets": []}, *decisions, *steps[rank]])
        write_jsonl(self.run_dir / traces.TRACE_COSTS_FILE, [
            {"forward_ct": forward_ct, "profile_id": "replay", "transfer_ms": 2.0, "moe_ms": 3.0, "layer_barrier_ms": 0,
             "ranks": [{"worker_cost_ms": cost} for cost in worker_costs]}
            for forward_ct, worker_costs in ((1, (25.0, 4.0)), (2, (8.0, 20.0)), (3, (30.0, 18.0)))])
        write_jsonl(logs / to_sim_trace.DISPATCH_LOG, [{"record": "hooks", "targets": []}] + [
            {"record": "pick", "rid": rid, "time_ns": START_NS + request["arrival_time"] * MS,
             "tokens_per_rank": [index, 0], "requests_per_rank": [index, 0], "estimated_tokens": 0,
             "winner": [0, 1, 0][index]}
            for index, (rid, request) in enumerate(zip(rids, self.request_list))])
        self.windows_path = directory / "nominal-prefill_delayer.windows.jsonl"
        write_jsonl(self.windows_path, [{"record": "profile_window", "profile_id": "w0", "first_forward_ct": 1,
                                         "last_forward_ct": 3}])
        token_ms = [[30, 50, 80], [50, 80], [80]]
        self.replay_records_path = directory / "nominal-prefill_delayer.jsonl"
        write_jsonl(self.replay_records_path, [{"record": "replay", "start_ns": START_NS}] + [
            {"record": "request", "index": index, "rid": rid, **request, "send_ns": START_NS,
             "token_ns": [START_NS + t * MS for t in token_ms[index]], "end_ns": START_NS + 90 * MS,
             "meta_info": {"num_retractions": index // 2}}
            for index, (rid, request) in enumerate(zip(rids, self.request_list))])

    def tearDown(self):
        self.directory.cleanup()

    def test_fields(self):
        trace = to_sim_trace.build_trace(self.run_dir, self.replay_records_path, self.windows_path, self.simulator_args, self.cost_file)
        latency_ms = COSTS["latency"] + COSTS["latency_prefill"]
        self.assertEqual(trace["steps"]["start"], [0, 30, 50])
        self.assertEqual(trace["steps"]["latency"], [latency_ms] * 3)
        self.assertEqual(trace["workers"]["cost"], [[10, 0], [0, 5], [15, 3]])   # A_w - latency, at least 0
        self.assertEqual(trace["steps"]["attn_max"], [10, 5, 15])
        self.assertEqual(trace["steps"]["host"], [30 - latency_ms - 10 - 5, 20 - latency_ms - 5 - 5,
                                                  30 - latency_ms - 15 - 5])
        self.assertEqual(trace["workers"]["decision"], [[2, None], [None, 1], [1, None]])
        chunk = lambda index: [[self.request_list[index]["n_prefill"], self.request_list[index]["prefix"],
                                self.request_list[index]["prefix"] + self.request_list[index]["n_prefill"]]]
        self.assertEqual(trace["workers"]["chunks"], [[chunk(0), []], [[], chunk(1)], [chunk(2), []]])
        self.assertEqual(trace["requests"]["admit"], [0, 30, 50])
        self.assertEqual(trace["requests"]["worker"], [0, 1, 0])
        self.assertEqual(trace["requests"]["first_token"], [30, 50, 80])
        self.assertEqual(trace["requests"]["lb_winner"], [0, 1, 0])
        self.assertEqual(trace["preemptions"], [1, 0])
        self.assertEqual(trace["options"]["workers"], 2)

    def test_iterations_outside_the_sampled_windows(self):
        # Forward 2 untraced (D17): no measured cost, its step past the latency in host.
        costs_path = self.run_dir / traces.TRACE_COSTS_FILE
        costs_path.write_text("".join(line + "\n" for line in costs_path.read_text().splitlines()
                                      if json.loads(line)["forward_ct"] != 2))
        write_jsonl(self.windows_path, [{"record": "profile_window", "profile_id": "w0", "first_forward_ct": 1,
                                         "last_forward_ct": 1}, {"record": "profile_window", "profile_id": "w1",
                                                                 "first_forward_ct": 3, "last_forward_ct": 3}])
        trace = to_sim_trace.build_trace(self.run_dir, self.replay_records_path, self.windows_path, self.simulator_args,
                                         self.cost_file)
        latency_ms = COSTS["latency"] + COSTS["latency_prefill"]
        self.assertEqual(trace["steps"]["traced"], [True, False, True])
        self.assertEqual([trace["steps"][part][1] for part in ("attn_max", "attn_mean", "moe", "ep_transfer")], [None] * 4)
        self.assertEqual(trace["steps"]["host"][1], 20 - latency_ms)
        self.assertEqual(trace["workers"]["cost"][1], [None, None])
        self.assertEqual(trace["steps"]["attn_max"], [10, None, 15])

    def test_queue_and_kv_from_the_previous_forwards_close(self):
        # Under the overlap loop forward k - 1's row closes after forward k's admission: k's start.
        trace = to_sim_trace.build_trace(self.run_dir, self.replay_records_path, self.windows_path, self.simulator_args, self.cost_file)
        self.assertEqual(trace["workers"]["kv"], [[0, 0], [1000, 1000], [2000, 2000]])
        self.assertEqual(trace["workers"]["waiting"], [[0, 0], [1, 1], [2, 2]])
        self.assertEqual(trace["workers"]["usage"], [[0, 0], [1100, 1100], [2200, 2200]])
        steplog_path = self.run_dir / engine.PLUGIN_LOGS_SUBDIR / "steplog" / "rank1.jsonl"
        steplog_path.write_text("".join(line + "\n" for line in steplog_path.read_text().splitlines()
                                        if json.loads(line).get("forward_ct") != 0))
        with self.assertRaises(AssertionError):
            to_sim_trace.build_trace(self.run_dir, self.replay_records_path, self.windows_path, self.simulator_args, self.cost_file)

    def test_prefill_share_is_the_simulators_under_the_wave_model(self):
        # Forward 3 on rank 0: request 2's chunk beside request 0's decode. The chunks alone as a batch over the
        # whole batch, simulator.Trace.iteration's rule, whatever the attention model.
        wave = {**COSTS, "attn_tile_tokens": 16, "attn_kv_heads": 4, "attn_wave_slots": 108, "beta_wave": 3e-5,
                "alpha_wave": 2e-5, "omega_wave": 0.01}
        self.cost_file.write_text(yaml.safe_dump(wave))
        trace = to_sim_trace.build_trace(self.run_dir, self.replay_records_path, self.windows_path, self.simulator_args,
                                         self.cost_file)
        prefix, n_prefill = self.request_list[2]["prefix"], self.request_list[2]["n_prefill"]
        chunk = (simulator.Request(0.0, n_prefill, 1, prefix), n_prefill)
        decode = (simulator.Request(0.0, 0, 1, sum(self.request_list[0][key] for key in ("prefix", "n_prefill")) + 1), 1)
        costs = simulator.CostModel(**wave)
        self.assertEqual(trace["workers"]["prefill_share"][2][0],
                         round(simulator.Batch([chunk]).cost(costs) / simulator.Batch([chunk, decode]).cost(costs), 4))

    def test_request_without_a_pick(self):
        # A cooldown request the replay cancelled before the controller dispatched it: None, as the
        # simulator's Trace.write for a request never assigned.
        dispatch_path = self.run_dir / engine.PLUGIN_LOGS_SUBDIR / to_sim_trace.DISPATCH_LOG
        dispatch_path.write_text("".join(line + "\n" for line in dispatch_path.read_text().splitlines()[:-1]))
        requests = to_sim_trace.build_trace(self.run_dir, self.replay_records_path, self.windows_path, self.simulator_args,
                                            self.cost_file)["requests"]
        self.assertEqual([requests[name][2] for name in ("lb_time", "lb_candidates", "lb_usage", "lb_winner")],
                         [None] * 4)
        self.assertEqual(requests["lb_winner"][:2], [0, 1])

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "visualize.py needs matplotlib")
    def test_loads_in_visualize(self):
        import visualize
        trace_path = Path(self.directory.name) / "traces" / "nominal_prefill-delayer-real.json.gz"
        to_sim_trace.write_trace(to_sim_trace.build_trace(self.run_dir, self.replay_records_path, self.windows_path, self.simulator_args,
                                                          self.cost_file), trace_path)
        loaded = visualize.Trace(str(trace_path))
        self.assertEqual(loaded.n, 2)
        self.assertEqual(list(loaded.dt), [30, 20, 30])   # the step times, part by part


if __name__ == "__main__":
    unittest.main()
