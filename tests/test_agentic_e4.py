"""agentic_prefill/e4 (recorded_times.py, plan.py, run.py, metrics.py, summarize.py): the plans and the servers of every
cluster; the recorded issue times; Q_P(t), D(w), r*(w) and the round trip on requests worked by hand; a campaign of the
three replay modes against a fake prefill and decode server each (the decode server starts a request once its prefill
server has sent it): pairs, rooms, prompts, the open loop's timing, the control's requests, a rerun that starts nothing,
and the summary end to end; a pilot and a campaign from it; a slow link refused; a failed run retried. CPU only; needs
aiohttp, numpy and yaml; from the repository root:
    python3 -m unittest tests.test_agentic_e4
"""
import contextlib
import copy
import io
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fake_engine import FakeEngine  # noqa: E402

from agentic_prefill.e2 import run as e2_run  # noqa: E402
from agentic_prefill.e3 import sessions as e3_sessions  # noqa: E402
from agentic_prefill.e4 import metrics, recorded_times, summarize  # noqa: E402
from agentic_prefill.e4 import plan as e4_plan  # noqa: E402
from agentic_prefill.e4 import run as e4_run  # noqa: E402
from client import engine  # noqa: E402

NS = metrics.NS
ITERATION_S = 0.004
REAL = e4_plan.read_config()
POOL = {"servers": 1, "attn_dp_size": 1, "tp_size": 4, "ep_size": 4}
CONFIG = {
    **{key: REAL[key] for key in ("transfer", "ports", "estimates", "open_loop")},
    "model_path": "test/model",
    "layouts": {"1P1D": {"prefill": POOL, "decode": POOL},
                "2P-D2": {"prefill": {**POOL, "servers": 2, "tp_size": 2, "ep_size": 2},
                          "decode": {**POOL, "attn_dp_size": 2}}},
    "workload": {**REAL["workload"], "warm_prefix_tokens": 64, "max_new_tokens": 12, "max_cached_tokens": 240,
                 "max_output_tokens": 6, "max_idle_s": 0.02},
    "campaigns": {
        "test": {"layouts": ["2P-D2"], "decode_cache": [False], "modes": ["closed", "open", "poisson"], "seeds": [0],
                 "loads": {"rates": [12.0]}, "checks": {"min_hit_share": 0.9}},
        "part": {"part_of": "test", "modes": ["closed", "poisson"]},
        "pilot": {"layouts": ["1P1D"], "decode_cache": [False], "modes": ["closed"], "seeds": [0],
                  "loads": {"search": {"start": 4.0, "factor": 2.0, "min_rate": 1.0, "max_rate": 8.0,
                                       "bisection_steps": 1}}, "pacing": {"measured_s": 0.5}},
        "after": {"layouts": ["1P1D"], "decode_cache": [False, True], "modes": ["closed", "poisson"], "seeds": [0],
                  "loads": {"knee_factors": [0.5], "from": "pilot"}},
    },
    "pacing": {**REAL["pacing"], "warmup_s": 0.5, "measured_s": 1.0, "drain_s": 2.0, "engine_warmup_s": 0.2,
               "probe_output_tokens": 24, "probe_context_tokens": 40, "probe_skip_tokens": 2, "link_probe_tokens": 50,
               "start_lead_s": 0.05, "poll_s": 0.02, "engine_wait_timeout_s": 20},
    "engine": {**REAL["engine"], "chunk_tokens": 16, "min_kv_tokens_per_replica": 1000},
    "analysis": {**REAL["analysis"], "sample_s": 0.005, "windows_s": [0.05, 0.2], "autocorrelation_lags_s": [0.05, 0.2]},
}
CONFIG["open_loop"] = {**CONFIG["open_loop"], "max_call_s": 0.02, "unknown_call_s": 0.01}
NODE = {"name": "test-node", "moe_config_dir": "/nonexistent/moe_configs"}


class Rooms:
    """What the prefill servers have sent, by room: the cached tokens of each, read by the decode servers' threads."""

    def __init__(self):
        self.lock, self.sent = threading.Lock(), {}

    def send(self, room: int, cached_tokens: int) -> None:
        with self.lock:
            assert room not in self.sent, (room, "used twice")
            self.sent[room] = cached_tokens


class PrefillBody:
    """The HTTP request as a prefill server runs it: one output token."""

    def __init__(self, http_request, body: dict):
        self.transport = http_request.transport
        self.body = {**body, "routed_dp_rank": 0, "sampling_params": {**body["sampling_params"], "max_new_tokens": 1}}

    async def json(self) -> dict:
        return self.body


class FakePrefillServer(FakeEngine):
    """A prefill server: computes the prompt in chunks after its prefix cache's hit, then sends and answers; pd_log as
    ivsg.pd_log writes it."""

    def __init__(self, rooms: Rooms, link_gb_s: float, *arguments, **options):
        super().__init__(*arguments, prefix_cache=True, separate_batching=True, **options)
        self.rooms, self.link_gb_s, self.turns, self.fail_rooms = rooms, link_gb_s, [], set()

    async def flush_cache(self, http_request):
        response = await super().flush_cache(http_request)
        self.prefix_cache = [[] for _ in range(self.n_ranks)]   # as SGLang's: the runs do not share prompts
        return response

    def write_pd(self, record: dict) -> None:
        self.write_plugin_record("pd_log/rank0.jsonl", {"record": "hooks", "rank": 0, "targets": []}, record)

    async def generate(self, http_request):
        body, arrival_ns = await http_request.json(), time.monotonic_ns()
        self.turns.append(body)
        assert not body["stream"] and body["disagg_prefill_dp_rank"] == 0, body
        prompt = len(body["input_ids"])
        self.write_pd({"record": "arrival", "rid": body["rid"], "time_ns": arrival_ns, "prompt_tokens": prompt})
        response = await super().generate(PrefillBody(http_request, body))
        meta = json.loads(response.body)["meta_info"]
        if meta["finish_reason"]["type"] != "length":
            return response
        now = time.monotonic_ns()
        self.write_pd({"record": "done", "rid": body["rid"], "status": "sent", "received_ns": arrival_ns,
                       "bootstrap_entry_ns": arrival_ns, "bootstrap_done_ns": arrival_ns, "wait_entry_ns": arrival_ns,
                       "forward_entry_ns": now - 4_000_000, "prefill_finished_ns": now - 1_000_000,
                       "transfer_entry_ns": now - 1_000_000, "transfer_finished_ns": now, "prompt_tokens": prompt,
                       "cached_tokens": meta["cached_tokens"], "decode_prefix_tokens": 0, "transfer_mb_rank": prompt / 2,
                       "transfer_gb_s_rank": self.link_gb_s, "attn_tp_size": 2})
        self.rooms.send(body["bootstrap_room"], meta["cached_tokens"])
        return response


class FakeDecodeServer(FakeEngine):
    """A decode server: holds a request until its room has been sent, then decodes all of its tokens."""

    def __init__(self, rooms: Rooms, *arguments, **options):
        super().__init__(*arguments, **options)
        self.rooms = rooms

    async def generate(self, http_request):
        body = await http_request.json()
        if body["routed_dp_rank"] is None:
            assert self.n_ranks == 1, "a decode server of several replicas needs the turn's rank"
            body["routed_dp_rank"] = 0   # aiohttp keeps the body it read, not this change:
            http_request = type("Pinned", (), {"json": lambda _, body=body: _value(body),
                                               "__getattr__": lambda _, name, real=http_request: getattr(real, name)})()
        return await super().generate(http_request)

    def admit_waiting(self) -> None:
        for request in self.requests:
            room = request.body["bootstrap_room"]
            if request.waiting and room in self.rooms.sent:
                request.waiting, request.prefilled = False, True
                request.cached, request.first_forward_ct = self.rooms.sent[room], self.forward_ct + 1


async def _value(value):
    return value


class FakeLauncher:
    """run.py's Launcher on fake servers, the servers of a cluster start sharing their rooms."""

    def __init__(self, gate_dir: Path):
        self.gate_dir, self.link_gb_s, self.fail_starts = gate_dir, 120.0, 0
        self.starts: list[tuple[str, FakeEngine, list[str], dict]] = []
        self.rooms = Rooms()

    def start(self, server, engine_config, platform_config, run_dir, process_env) -> e2_run.EngineHandle:
        command, environment = engine.build_server_command(engine_config, platform_config, server.name, run_dir)
        if server.label == "P0":
            self.rooms = Rooms()
        chunk = server.load_flags()["chunked_prefill_size"] // server.attn_dp_size
        arguments = (run_dir / engine.PLUGIN_LOGS_SUBDIR, server.attn_dp_size, ITERATION_S, self.gate_dir)
        fake = FakePrefillServer(self.rooms, self.link_gb_s, *arguments, chunk_tokens=chunk) if server.role == "prefill" \
            else FakeDecodeServer(self.rooms, *arguments)
        self.starts.append((server.name, fake, command, {**environment, **process_env}))
        return e2_run.EngineHandle(fake.start(), run_dir, fake.stop, fake)

    def wait_ready(self, handle, engine_config) -> None:
        if self.fail_starts:
            self.fail_starts -= 1
            (handle.run_dir / "server.log").write_text(
                "Traceback (most recent call last):\n  File \"bootstrap.py\", line 482, in check\n"
                "RuntimeError: The memory capacity is unbalanced.\nReceived sigquit from a child process.\n")
            raise AssertionError("server exited before it was ready")

    def readback(self, handle, engine_config, platform_config, config, server) -> dict:
        return {"kv_capacity_tokens": [100_000] * server.attn_dp_size}

    def launcher(self) -> e4_run.Launcher:
        return e4_run.Launcher(self.start, self.wait_ready, self.readback, lambda model_path: None)


class E4PlanTest(unittest.TestCase):
    def test_the_clusters(self):
        small = e4_plan.plan(REAL, "small")
        clusters = {spec.name: spec for spec in small.engines}
        self.assertEqual(list(clusters), ["2P2D", "1P3D", "3P1D", "2P-D4"])
        self.assertEqual([clusters[name].prefill_share for name in clusters], [0.5, 0.25, 0.75, 0.5])
        for spec in clusters.values():
            gpus = [gpu for s in spec.servers for gpu in range(s.base_gpu_id, s.base_gpu_id + s.tp_size)]
            self.assertEqual(gpus, list(range(8)))
            ports = [port for s in spec.servers for port in (s.port, s.nccl_port, s.bootstrap_port) if port]
            self.assertEqual(len(set(ports)), len(ports))
            self.assertLess(max(ports) + 300, 32768)   # below the ephemeral range, with SGLang's derived ports
        self.assertEqual(clusters["2P2D"].servers[0].load_flags(), {
            "base_gpu_id": 0, "nccl_port": 29600, "chunked_prefill_size": 8192, "disaggregation_mode": "prefill",
            "disaggregation_transfer_backend": "mooncake", "enable_dp_lm_head": False,
            "disaggregation_bootstrap_port": 8998})
        wide = clusters["2P-D4"].servers[-1]
        self.assertEqual((wide.attn_dp_size, wide.attn_tp_size, wide.ep_size), (4, 1, 4))
        self.assertEqual(wide.load_flags()["chunked_prefill_size"], 4 * 8192)
        self.assertNotIn("enable_dp_lm_head", wide.load_flags())
        self.assertEqual([spec.unequal_tp for spec in clusters.values()], [False, False, False, True])
        cached = e4_plan.plan(REAL, "decode_cache").engines[1]
        self.assertEqual(cached.name, "2P2D-dcache")
        self.assertTrue(cached.decode[0].load_flags()["disaggregation_decode_enable_radix_cache"])
        self.assertNotIn("disaggregation_decode_enable_radix_cache", cached.prefill[0].load_flags())

    def test_pairs_use_every_link(self):
        for spec in e4_plan.plan(REAL, "small").engines:
            pairs = [spec.pair(position) for position in range(24)]
            replicas = len(spec.decode_replicas)
            self.assertEqual(len(set(pairs)), len(spec.prefill) * replicas, spec.name)
            self.assertEqual({pairs.count(pair) for pair in pairs}, {24 // len(set(pairs))}, spec.name)

    def test_runs_and_rates(self):
        small = e4_plan.plan(REAL, "small")
        self.assertEqual([run.name for run in small.runs["1P3D"]][:4],
                         ["L0.6-s0-closed", "L0.6-s0-open", "L0.6-s0-poisson", "L0.8-s0-closed"])
        self.assertEqual(small.runs["1P3D"][2].closed_name, "L0.6-s0-closed")
        e4_plan.resolve_rates(small, {"knee_rate": 0.5})
        self.assertEqual([run.rate for run in small.runs["1P3D"]][::3], [0.3, 0.4, 0.5, 0.6])
        self.assertIn("48 runs", e4_plan.describe(small, {"knee_rate": 0.5}))
        for campaign in REAL["campaigns"]:
            e4_plan.describe(e4_plan.plan(REAL, campaign))
        self.assertEqual(REAL["workload"]["max_cached_tokens"], 100_000)   # E3's

    def test_first_is_a_part_of_small(self):
        first, small = e4_plan.plan(REAL, "first"), e4_plan.plan(REAL, "small")
        self.assertEqual(e4_plan.results_name(REAL, "first"), "small")
        names = {(name, run.name) for name, runs in first.runs.items() for run in runs}
        self.assertEqual(names, {("2P2D", f"L{factor}-s0-{mode}") for factor in ("0.6", "0.8", "1", "1.2")
                                 for mode in ("closed", "poisson")})
        for name, runs in first.runs.items():
            self.assertLessEqual(set(runs), set(small.runs[name]))   # the same runs, every field
        self.assertIn(first.engines[0], small.engines)
        left = e4_plan.runs_left(small, names)
        self.assertEqual(sum(len(runs) for runs in left.runs.values()), 40)
        self.assertEqual([run.mode for run in left.runs["2P2D"]], ["open"] * 4)
        for part in ({"layouts": ["4P"]}, {"loads": {"rates": [1]}}):
            config = copy.deepcopy(REAL)
            config["campaigns"]["first"] |= part
            with self.assertRaises(AssertionError):
                e4_plan.plan(config, "first")

    def test_the_servers_environment(self):
        config = e4_plan.plan(REAL, "small").config
        for name, staging in (("2P2D", None), ("2P-D4", "1")):
            spec = next(spec for spec in e4_plan.engine_specs(config) if spec.name == name)
            engine_config, platform_config = e4_run.server_configs(config, spec, spec.servers[-1], NODE)
            self.assertEqual(engine_config["server_env"]["SGLANG_MOONCAKE_CUSTOM_MEM_POOL"], "INTRA_NODE_NVLINK")
            self.assertEqual(engine_config["server_env"].get("SGLANG_DISAGG_STAGING_BUFFER"), staging)
            self.assertNotIn("MC_INTRANODE_NVLINK", engine_config["server_env"])   # the readback sees SGLANG_* only
            command, _ = engine.build_server_command(engine_config, platform_config, spec.servers[-1].name, Path("/tmp"))
            self.assertEqual(command[command.index("--max-running-requests") + 1],
                             str(128 * spec.servers[-1].attn_dp_size))
            self.assertEqual(command[command.index("--port") + 1], str(spec.servers[-1].port))
            self.assertEqual("--enable-dp-lm-head" in command, spec.servers[-1].attn_dp_size > 1)


class RecordedTimesTest(unittest.TestCase):
    def test_the_file_and_the_offsets(self):
        workload = REAL["workload"]
        call_s = recorded_times.load(e4_plan.REPOSITORY / REAL["open_loop"]["call_times_file"], workload)
        self.assertEqual(sum(value is None for value in call_s.values()), 235)   # 231 without times, 4 backwards
        session = next(s for s in e3_sessions.load_pool(workload) if len(s.turns) > 3 and s.turns[0].idle_s > 0)
        offsets = recorded_times.issue_offsets_s(session, call_s, 300.0, 5.2)
        self.assertEqual(len(offsets), len(session.turns))
        self.assertAlmostEqual(offsets[1], min(call_s[session.turns[0].src_row], 300.0) + session.turns[0].idle_s)
        unknown = recorded_times.issue_offsets_s(session, {}, 4.0, 5.2)
        self.assertAlmostEqual(unknown[2], 8.0 + session.turns[0].idle_s + session.turns[1].idle_s)


def prefill_request(arrival_s: float, chunks: list[tuple[float, int]], output: int = 10, **fields) -> metrics.PrefillRequest:
    work = sum(tokens for _, tokens in chunks)
    return metrics.PrefillRequest("r", 0, round(arrival_s * NS), work, work, output, fields.pop("turn", {}),
                                  [(round(at * NS), tokens) for at, tokens in chunks], **fields)


class E4MetricsTest(unittest.TestCase):
    def test_the_queue(self):
        requests = [prefill_request(1.0, [(2.0, 60), (3.0, 40)]), prefill_request(2.5, [(4.0, 50)])]
        tokens, counts = metrics.queue_series(requests, 0, 5 * NS, 0.5)
        self.assertEqual(tokens.tolist(), [0, 0, 100, 100, 40, 90, 50, 50, 0, 0])
        self.assertEqual(counts.tolist(), [0, 0, 1, 1, 1, 2, 1, 1, 0, 0])
        statistics = metrics.queue_statistics(tokens, 0.5, [0.5, 4.0])
        self.assertAlmostEqual(statistics["mean"], 43.0)
        self.assertAlmostEqual(statistics["cv"], float(numpy.std(tokens)) / 43.0)
        self.assertAlmostEqual(statistics["empty"], 0.4)
        self.assertAlmostEqual(statistics["drift"], (190 / 5) / (240 / 5))
        self.assertIsNone(statistics["autocorrelation"]["4"])   # past half of the window
        ramp = metrics.queue_statistics(numpy.arange(1.0, 101.0), 0.1, [1])
        self.assertAlmostEqual(ramp["cv_detrended"], 0.0)
        self.assertGreater(ramp["cv"], 0.5)
        self.assertIsNone(metrics.queue_statistics(numpy.zeros(10), 0.1, [0.1])["cv"])

    def test_the_dispersion(self):
        rng = numpy.random.default_rng(0)
        arrivals, sizes = numpy.sort(rng.uniform(0, 5000, 20_000)), rng.integers(100, 4000, 20_000)
        poisson = [prefill_request(at, [(at + 1, int(size))]) for at, size in zip(arrivals, sizes)]
        for value in metrics.dispersion(poisson, 0, 5000 * NS, [1, 10]).values():
            self.assertAlmostEqual(value["D_rel"], 1.0, delta=0.15)
        batches = [prefill_request(at // 20 * 20, [(at + 1, int(size))]) for at, size in zip(arrivals, sizes)]
        self.assertGreater(metrics.dispersion(batches, 0, 5000 * NS, [1])["1"]["D_rel"], 5.0)
        self.assertIsNone(metrics.dispersion([], 0, NS * 10, [1])["1"]["D"])
        self.assertIsNone(metrics.dispersion(poisson, 0, 5 * NS, [10])["10"]["D"])   # no window fits

    def test_the_matching_ratio(self):
        # Windows alternate between 100 and 300 computed tokens for 100 decoded: r* = 1/2 and 3/4 at equal costs.
        requests = [prefill_request(second, [(second + 0.1, 100 if second % 2 else 300)], output=100) for second in range(10)]
        result = metrics.ratio_statistics(requests, 0, 10 * NS, [1], 1.0, 1.0, 0.5, 0.25)["1"]
        self.assertEqual((result["p10"], result["p90"], result["windows"]), (0.5, 0.75, 10))
        self.assertAlmostEqual(result["own_miss"], 0.5)    # 1/2 is 33% off 3/4
        self.assertAlmostEqual(result["best_miss"], 0.0)   # 0.6 is within 25% of both
        self.assertIsNone(metrics.ratio_statistics([], 0, 10 * NS, [1], 1.0, 1.0, 0.5, 0.25)["1"])

    def test_the_noise_grows_with_the_load(self):
        rng = numpy.random.default_rng(1)
        times, sizes = numpy.sort(rng.uniform(0, 480, 900)), rng.integers(100, 6000, 900)
        requests = [prefill_request(at, [(at + 1, int(size))]) for at, size in zip(times, sizes)]
        bounds, offered = (0, 180 * NS, 480 * NS), sizes.sum() / 480
        low, high = (metrics.control_noise(requests, bounds, offered / load, 0.1, 30, 0) for load in (0.3, 0.9))
        self.assertLess(low, 0.06)
        self.assertGreater(high, 2 * low)
        self.assertEqual(low, metrics.control_noise(requests, bounds, offered / 0.3, 0.1, 30, 0))
        self.assertIsNone(metrics.control_noise([], bounds, 1.0, 0.1, 2, 0))

    def test_the_round_trip_and_the_verdict(self):
        done = {"status": "sent", "prompt_tokens": 1000, "cached_tokens": 700, "decode_prefix_tokens": 250,
                "transfer_mb_rank": 512.0, "attn_tp_size": 2, "transfer_gb_s_rank": 50.0, "prefill_finished_ns": 0,
                "transfer_finished_ns": 5_000_000}
        turn = {"phase": "measured", "turn": 1, "new_tokens": 100, "previous_output_tokens": 200}
        later = prefill_request(0, [(1, 300)], turn=turn, done={**done, "prefill_finished_ns": 1_000_000})
        first = prefill_request(0, [(1, 300)], turn={**turn, "turn": 0}, done=done)
        result = metrics.round_trip([later, first])
        self.assertEqual((result["n"], result["recomputed"], result["sent_gib"], result["decode_held"]), (1, 200, 1.0, 0.25))
        self.assertAlmostEqual(result["recomputed_share"], 2 / 3)
        self.assertAlmostEqual(result["transfer_ms_p50"], 4.0)
        self.assertEqual([metrics.verdict(cv, 1.0, 0.1)[1] for cv in (1.05, 1.5, 0.5, None)],
                         ["falsified", "supported", "opposite", "no queue"])
        self.assertEqual([metrics.verdict(cv, 1.0, 0.1, 1.0) for cv in (1.05, 0.5, None)],
                         [(1.05, "past capacity"), (0.5, "past capacity"), (None, "no queue")])
        self.assertEqual(metrics.verdict(0.5, 1.0, 0.1, 0.95), (0.5, "opposite"))

    def test_the_growth(self):
        # 100 tokens arrive at 1 s, computed at 2 s; 300 at 6 s, never computed; the window is [0, 8) s.
        requests = [prefill_request(1.0, [(2.0, 100)]), prefill_request(6.0, [(20.0, 300)])]
        series, _ = metrics.queue_series(requests, 0, 8 * NS, 0.5)
        result = metrics.growth(requests, series, 0, 8 * NS)
        self.assertAlmostEqual(result["growth"], 300 / 400)   # Q_P 0 at the start, 300 at the end
        self.assertAlmostEqual(result["demand"], 300 / 100)
        self.assertEqual(metrics.growth([], series, 0, 8 * NS), {"growth": None, "demand": None})

    def test_the_offered_load(self):
        # A first-come server of 1,000 tokens/s: the load that its arrivals offer, below and past its capacity, over a
        # window that opens 180 s into the run.
        rng, window = numpy.random.default_rng(4), (180 * NS, 480 * NS)
        for load in (0.5, 0.8, 1.2, 1.5):
            times, free, requests = numpy.sort(rng.uniform(0, 480, round(load * 480 / 0.5))), 0.0, []
            for at in times:
                tokens = int(rng.integers(100, 900))
                free = max(free, at) + tokens / 1000
                requests.append(prefill_request(at, [(free, tokens)]))
            found = metrics.offered_load(requests, *window)
            self.assertAlmostEqual(found, load, delta=0.1)
            self.assertEqual(metrics.past_capacity(found), load > 1)
        # Two servers, worked by hand, the window [0, 10) s: 300 tokens in 3 s of work, 100 tokens in 2 s. Their paces, 100
        # and 50 tokens/s, would compute 1,500.
        first = [prefill_request(1.0, [(2.0, 100), (3.0, 100)]), prefill_request(8.0, [(9.0, 100)])]
        second = prefill_request(4.0, [(6.0, 100)])
        second.server = 1
        self.assertAlmostEqual(metrics.offered_load(sorted([*first, second], key=lambda r: r.arrival_ns), 0, 10 * NS),
                               400 / 1500)
        # One never computed (aborted) keeps its server occupied: 100 tokens in 9 s.
        stuck = [prefill_request(1.0, [(2.0, 100)]), metrics.PrefillRequest("r", 0, 2 * NS, 500, 500, 1, {})]
        self.assertAlmostEqual(metrics.offered_load(stuck, 0, 10 * NS), 600 / (100 * 10 / 9))
        self.assertIsNone(metrics.offered_load([], 0, NS))
        self.assertFalse(metrics.past_capacity(None))

    def test_the_control_has_the_closed_runs_requests(self):
        closed_run = {"start_ns": 0, "warmup_end_ns": 10 * NS, "measured_end_ns": 30 * NS, "stop_ns": 35 * NS, "rate": 1.0}
        turns = [{"phase": phase, "issue_us": index, "cached_hit": 64 if index != 4 else None, "prompt_tokens": 100,
                  "context_tokens": 90, "new_tokens": 20, "expected_hit": 70}
                 for index, phase in enumerate(["warmup"] * 2 + ["measured"] * 5 + ["tail"])]
        requests = e4_run.poisson_requests(turns, closed_run, 0)
        self.assertEqual([request["turn"] for request in requests], turns)   # the same order
        times = [request["issue_s"] for request in requests]
        self.assertEqual(times, sorted(times))
        self.assertTrue(times[1] < 10 <= times[2] and times[6] < 30 <= times[7] < 35)
        self.assertEqual([(r["prefix_tokens"], r["work_tokens"]) for r in requests[3:5]], [(64, 36), (70, 40)])
        self.assertEqual(e4_run.poisson_requests(turns, closed_run, 0), requests)


class E4RunTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.config_path = self.root / "e4.yaml"
        self.write_config(CONFIG)
        self.results = self.root / "results"
        (self.root / "gates").mkdir()
        self.launcher = FakeLauncher(self.root / "gates")

    def write_config(self, config: dict) -> None:
        self.config_path.write_text(yaml.safe_dump(config))

    def run_campaign(self, campaign: str) -> dict:
        with contextlib.redirect_stdout(io.StringIO()) as output:
            outcome = e4_run.run_campaign(campaign, self.config_path, self.results, self.launcher.launcher(), NODE)
        self.output = output.getvalue()
        return outcome

    def failures(self, campaign: str) -> list[dict]:
        path = self.results / campaign / "failures.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def test_the_three_modes_end_to_end(self):
        self.assertEqual(self.run_campaign("test")["not_finished"], [], self.output)
        campaign_dir = self.results / "test"
        self.assertEqual(self.failures("test"), [])
        self.assertEqual([(s["run"], s["status"]) for s in e2_run.read_steps(campaign_dir)],
                         [(f"r12-s0-{mode}", "finished") for mode in ("closed", "open", "poisson")])
        self.assertEqual([name for name, *_ in self.launcher.starts], ["2P-D2-P0", "2P-D2-P1", "2P-D2-D0"])
        for _, _, command, environment in self.launcher.starts:
            self.assertEqual(environment["MC_INTRANODE_NVLINK"], "true")
            self.assertNotIn("SGLANG_DISAGG_STAGING_BUFFER", environment)   # attention TP 2 on both sides
        cluster_dir = campaign_dir / "2P-D2-1"
        records = [json.loads(line) for line in (cluster_dir / "records.jsonl").read_text().splitlines()]
        self.assertEqual([record["record"] for record in records],
                         ["engine", "link", "link", "probe", "warmup", "run", "run", "run"])
        # Without the turns issued after the window: the run's stop cuts them wherever they are, even before a server.
        turns = {mode: [turn for turn in summarize.read_turns(cluster_dir / "turns" / f"r12-s0-{mode}.jsonl.gz")
                        if turn["phase"] != "tail"] for mode in ("closed", "open", "poisson")}
        sent = {body["rid"]: (f"P{index}", body) for index, (_, fake, *_) in enumerate(self.launcher.starts[:2])
                for body in fake.turns}
        decoded = {body["rid"]: body for body in self.launcher.starts[2][1].received_bodies}
        config = e4_plan.campaign_config(CONFIG, "test")
        spec = e4_plan.engine_specs(config)[0]
        for mode in ("closed", "open"):
            sessions = {}
            for turn in turns[mode]:
                sessions.setdefault(turn["session"], []).append(turn)
                server, body = sent[turn["rid"]]
                other = decoded[turn["rid"]]
                self.assertEqual((turn["prefill"], turn["decode"], turn["decode_rank"]), spec.pair(turn["session"]))
                self.assertEqual((server, other["routed_dp_rank"]), (f"P{turn['prefill']}", turn["decode_rank"]))
                self.assertEqual(body["input_ids"], other["input_ids"])
                self.assertEqual((body["bootstrap_room"], other["bootstrap_room"]), (turn["room"], turn["room"]))
                self.assertEqual(body["bootstrap_port"], spec.prefill[turn["prefill"]].bootstrap_port)
                self.assertEqual(len(body["input_ids"]), turn["context_tokens"] + turn["new_tokens"])
                mock_prefix = [b["kv_hints"]["actions"][0]["payload"]["prefix_tokens"] for b in (body, other)]
                self.assertEqual(mock_prefix, [64 if turn["turn"] == 0 else 0, 0])
            for session_turns in sessions.values():
                for earlier, later in zip(session_turns, session_turns[1:]):
                    previous, current = sent[earlier["rid"]][1]["input_ids"], sent[later["rid"]][1]["input_ids"]
                    self.assertEqual(current[:len(previous)], previous)
                    self.assertEqual(later["expected_hit"], len(previous))
                    if later["previous_done"]:   # its output is in the prompt, and not on the prefill server
                        output = list(range(1, earlier["output_tokens"] + 1))
                        self.assertEqual(current[len(previous):len(previous) + len(output)], output)
                        if later["cached_hit"] is not None:
                            self.assertEqual(later["cached_hit"], len(previous))
                    if mode == "closed":
                        self.assertGreaterEqual(later["issue_us"], earlier["end_us"] + earlier["idle_s"] * 1e6)
        arrivals = [{turn["session"]: turn["arrival_s"] for turn in turns[mode] if turn["turn"] == 0}
                    for mode in ("closed", "open")]
        self.assertEqual(*arrivals)   # the same sessions at the same times
        call_s = recorded_times.load(e4_plan.REPOSITORY / CONFIG["open_loop"]["call_times_file"], CONFIG["workload"])
        pool = {session.pool_index: session for session in e3_sessions.load_pool(CONFIG["workload"])}
        for turn in turns["open"]:
            offsets = recorded_times.issue_offsets_s(pool[turn["pool_index"]], call_s, 0.02, 0.01)
            self.assertAlmostEqual(turn["issue_us"] * 1e-6, turn["arrival_s"] + offsets[turn["turn"]], delta=0.1)
        # The control: the closed run's measured requests, their work and their order.
        closed, control = ([turn for turn in turns[mode] if turn["phase"] == "measured"] for mode in ("closed", "poisson"))
        self.assertGreater(len(closed), 20)
        self.assertEqual([(t["session"], t["turn"]) for t in closed], [(t["from_session"], t["from_turn"]) for t in control])
        for original, copied in zip(closed, control):
            self.assertEqual([original[key] for key in ("prefill", "decode_rank", "output_tokens", "cached_hit",
                                                        "prompt_tokens")],
                             [copied[key] for key in ("prefill", "decode_rank", "output_tokens", "cached_hit",
                                                      "prompt_tokens")])
        # A rerun starts nothing; the summary reads it all back.
        self.assertEqual(self.run_campaign("test")["not_finished"], [])
        self.assertEqual(len(self.launcher.starts), 3)
        text = summarize.summarize_campaigns([campaign_dir])
        for section in ("H4: CV of Q_P(t)", "QUEUE", "ARRIVALS", "DEMAND", "ROUND TRIP", "STAGES", "LATENCY", "LINKS",
                        "NOT MEASURED: none", "FAILURES: 0"):
            self.assertIn(section, text)
        rows = {row["mode"]: row for row in csv_rows(campaign_dir / "runs.csv")}
        self.assertEqual(set(rows), {"closed", "open", "poisson"})
        self.assertEqual(rows["closed"]["requests_without_prefill"], "0")
        self.assertGreater(float(rows["closed"]["q_tokens_mean"]), 0)
        self.assertTrue(all(float(row["offered_load"]) > 0 and row["q_growth"] for row in rows.values()))
        self.assertIn("load closed/open/poisson", text)
        # What each later turn recomputes is the previous output, no more.
        self.assertAlmostEqual(float(rows["closed"]["round_trip_recomputed"]),
                               float(rows["closed"]["round_trip_previous_output"]), delta=1e-6)
        self.assertEqual(rows["poisson"]["round_trip_n"], "0")

    def test_a_pilot_then_a_campaign_from_it(self):
        self.assertEqual(self.run_campaign("pilot")["not_finished"], [], self.output)
        path = self.results / "pilot" / "pilot.json"
        pilot = json.loads(path.read_text())
        self.assertEqual([rate for rate, _ in pilot["engines"]["1P1D"]["history"]], [4.0, 8.0])   # the fake meets every target
        with self.assertRaises(AssertionError):   # no knee: the campaign refuses to start
            self.run_campaign("after")
        path.write_text(json.dumps({**pilot, "knee_rate": 12.0}))
        self.assertEqual(self.run_campaign("after")["not_finished"], [], self.output)
        self.assertEqual([(s["engine"], s["run"], s["rate"]) for s in e2_run.read_steps(self.results / "after")],
                         [(name, f"L0.5-s0-{mode}", 6.0) for name in ("1P1D", "1P1D-dcache") for mode in ("closed", "poisson")])
        commands = {name: command for name, _, command, _ in self.launcher.starts}
        self.assertIn("--disaggregation-decode-enable-radix-cache", commands["1P1D-dcache-D0"])
        self.assertNotIn("--disaggregation-decode-enable-radix-cache", commands["1P1D-D0"])
        self.assertIn("PILOT: knee", summarize.summarize_campaigns([self.results / "pilot"]))
        self.assertIn("pilot: knee 12", summarize.summarize_campaigns([self.results / "after"]))
        both = summarize.summarize_campaigns([self.results / "after", self.results / "pilot"])
        self.assertIn("E4 after + pilot: 6 runs", both)

    def test_a_part_is_not_run_again_by_the_whole(self):
        self.assertEqual(self.run_campaign("part")["not_finished"], [], self.output)
        self.assertFalse((self.results / "part").exists())
        campaign_dir = self.results / "test"
        self.assertIn("NOT MEASURED: none", summarize.summarize_campaigns([campaign_dir]))
        turns = campaign_dir / "2P-D2-1" / "turns"
        before = {path.name: path.read_bytes() for path in turns.iterdir()}
        self.assertEqual(self.run_campaign("test"), {"finished": 3, "not_finished": []})
        self.assertIn("skipped: 2 of 3 runs; left: 1 runs", self.output)
        self.assertEqual([step["run"] for step in e2_run.read_steps(campaign_dir)],
                         ["r12-s0-closed", "r12-s0-poisson", "r12-s0-open"])   # each once
        self.assertEqual({path.name: path.read_bytes() for path in turns.iterdir()}, before)
        self.assertEqual([path.name for path in (campaign_dir / "2P-D2-2" / "turns").iterdir()], ["r12-s0-open.jsonl.gz"])
        text = summarize.summarize_campaigns([campaign_dir])   # one table from the two cluster starts
        self.assertIn("E4 test: 3 runs", text)
        row = next(line for line in text.splitlines() if line.startswith("2P-D2 s0  "))
        self.assertNotIn(" - ", row)                           # closed, open and poisson side by side
        starts = len(self.launcher.starts)
        self.run_campaign("part")                              # nothing left, and the whole's plan stays
        self.assertEqual(len(self.launcher.starts), starts)
        planned = json.loads((campaign_dir / "plan.json").read_text())["runs"]["2P-D2"]
        self.assertEqual(len(planned), 3)

    def test_finished_runs_of_another_experiment_are_not_reused(self):
        self.run_campaign("part")
        starts = len(self.launcher.starts)
        for section, change in (("pacing", {"measured_s": 2.0}), ("workload", {"max_output_tokens": 5})):
            config = copy.deepcopy(CONFIG)
            config[section] |= change
            self.write_config(config)
            with self.assertRaisesRegex(AssertionError, next(iter(change)) if section == "pacing" else section):
                self.run_campaign("test")
        self.assertEqual(len(self.launcher.starts), starts)

    def test_a_slow_link_is_refused(self):
        self.launcher.link_gb_s = 3.0
        outcome = self.run_campaign("test")
        self.assertEqual(len(outcome["not_finished"]), 3)
        failures = self.failures("test")
        self.assertEqual([failure["run"] for failure in failures], ["probes or warm-up"] * 2)   # run_attempts starts
        self.assertIn("do not go over NVLink", failures[0]["traceback"])
        self.assertIn("NOT MEASURED: 2P-D2 r12-s0-closed", summarize.summarize_campaigns([self.results / "test"]))

    def test_a_server_that_does_not_start_stops_the_others(self):
        self.launcher.fail_starts = 1
        outcome = self.run_campaign("test")
        self.assertEqual(len(outcome["not_finished"]), 3)
        self.assertEqual([failure["status"] for failure in self.failures("test")], ["start_failed"])
        self.assertTrue(all(not fake.thread.is_alive() for _, fake, *_ in self.launcher.starts))
        text = summarize.summarize_campaigns([self.results / "test"])
        self.assertIn("FAILURES: 1 over every launch of the campaign, 1 not made good since", text)
        self.assertIn("server.log: P0: RuntimeError: The memory capacity is unbalanced.", text)
        # The next launch runs them: the failure stays listed, as past, without its log.
        self.assertEqual(self.run_campaign("test")["not_finished"], [], self.output)
        text = summarize.summarize_campaigns([self.results / "test"])
        self.assertIn("NOT MEASURED: none\nFAILURES: 1 over every launch of the campaign, 0 not made good since", text)
        self.assertIn("attempt 1: start_failed (started since)", text)
        self.assertNotIn("server.log", text)

    def test_a_missing_runs_failure_is_not_made_good_by_another_run(self):
        campaign_dir = self.results / "lost"
        campaign_dir.mkdir(parents=True)
        step = {"engine": "2P2D", "run": "a", "status": "failed", "time": 1.0}
        (campaign_dir / "steps.jsonl").write_text(
            json.dumps(step) + "\n" + json.dumps({**step, "run": "b", "status": "finished", "time": 3.0}) + "\n")
        failure = {"engine": "2P2D", "attempt": 1, "status": "failed", "run": "a", "traceback": "E: x", "server_log": ["why"],
                   "time": 1.0}
        (campaign_dir / "failures.jsonl").write_text(
            json.dumps(failure) + "\n" + json.dumps({**failure, "run": "probes or warm-up", "time": 2.0}) + "\n")
        lines = summarize.standing_lines(campaign_dir, {"runs": {"2P2D": [{"name": "a"}, {"name": "b"}]}}, {("2P2D", "b"): ""})
        self.assertEqual(lines[:2], ["NOT MEASURED: 2P2D a",
                                     "FAILURES: 2 over every launch of the campaign, 1 not made good since"])
        self.assertTrue(lines[2].endswith("failed at a: E: x"))
        self.assertEqual(lines[3], "    server.log: why")
        self.assertTrue(lines[4].endswith("failed at probes or warm-up (started since): E: x"))
        self.assertEqual(len(lines), 5)

    def test_a_failed_check_is_retried_on_a_fresh_cluster(self):
        config = copy.deepcopy(CONFIG)
        config["campaigns"]["test"]["modes"] = ["closed"]
        self.write_config(config)
        shares = iter([0.1])
        real_hit_share = e4_run.hit_share
        e4_run.hit_share = lambda turns: next(shares, None) or real_hit_share(turns)
        self.addCleanup(setattr, e4_run, "hit_share", real_hit_share)
        self.assertEqual(self.run_campaign("test")["not_finished"], [], self.output)
        self.assertEqual([s["status"] for s in e2_run.read_steps(self.results / "test")], ["failed", "finished"])
        self.assertIn("(measured since)", summarize.summarize_campaigns([self.results / "test"]))


def csv_rows(path: Path) -> list[dict]:
    import csv
    with path.open() as source:
        return list(csv.DictReader(source))


if __name__ == "__main__":
    unittest.main()
