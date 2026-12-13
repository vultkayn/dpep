"""A fake SGLang v0.5.22 engine for the client's tests (B4): the HTTP endpoints the client calls, served
from a thread of its own, and a step log written as ivsg.steplog writes it.

It keeps only what the client relies on. While any request is in the system, every rank runs one
forward per iteration, in lockstep, and writes its step row (its launch and result host times the
forward's). A new request runs its input past its
mock prefix as one chunk, or, given a chunk budget, as chunks of at most that many tokens per rank and
forward, in arrival order; its last chunk emits its first token; a running request decodes one token per
iteration; a request ends after max_new_tokens tokens, at an abort, or when its streaming client
disconnects. Given a prefix cache (E3's sessions), each rank keeps the input and output ids of every request
that ended at its length (all but the last output id, whose KV SGLang never computes), and a new request's cached
tokens are the longest prefix of its input any of them holds, or its mock prefix if longer. Given separate batching (SGLang without --enable-mixed-chunk), a rank that runs a chunk in a
forward runs no decode in it, as SGLang's prefill-only batches: its running requests emit no token there and its
row counts no decode. Pinned requests run on their rank, the others round-robin. A request behind an admission
gate waits, as ivsg.admission_gate holds it: its held marker written, it runs from the forward after
its release file appears; one behind a forward gate waits, as ivsg.forward_gate holds it, until its
rank builds its release forward; waiting requests alone run no forward, as an idle engine. A profile window
opens and closes as SGLang's do (profiler_manager.py:143-157, 447-457) and writes one trace file per
rank. Tests can make an injection reach its rank late (the serial bodies, which the gate absorbs) or
see its release late (a straddled or never scheduled chunk), and retract a decode, which then runs its
input again as a chunk, as SGLang's retract_decode does. The plugins' other logs are written as ivsg
writes them: a mock_prefix record per request with a prefix, on its rank, and the DP controller's
pick of every request not pinned.
"""
import asyncio
import gzip
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from aiohttp import web

from client.engine import ADMIN_API_KEY

SHUTDOWN_GRACE_S = 1.0


@dataclass
class FakeRequest:
    body: dict
    rank: int
    prefilled: bool = False
    output_tokens: int = 0
    finish_reason: dict | None = None
    gate_id: str | None = None   # its admission gate, if any
    release_forward_ct: int | None = None   # its forward gate's forward, if any
    new_tokens_done: int = 0     # of its input past the mock prefix, prefilled by its chunks so far
    waiting: bool = True         # in its rank's waiting queue
    arrival_forward_ct: int = 0  # not in the waiting queue before this forward
    release_lag_forwards: int = 0   # runs this many forwards after its admission's
    first_forward_ct: int = 0    # not run before this forward
    retractions: int = 0
    cached: int | None = None    # its cached tokens at arrival, given a prefix cache
    output_ids: list = field(default_factory=list)
    output_events: asyncio.Queue = field(default_factory=asyncio.Queue)  # each output token, then None at the end
    transport: asyncio.Transport | None = None   # its /generate connection's


class FakeEngine:
    def __init__(self, plugin_log_dir: Path, n_ranks: int, iteration_s: float, gate_dir: Path,
                 chunk_tokens: int | None = None, separate_batching: bool = False, prefix_cache: bool = False):
        self.steplog_dir = plugin_log_dir / "steplog"
        self.chunk_tokens = chunk_tokens     # prefill tokens per rank and forward; None: each input as one chunk
        self.separate_batching = separate_batching   # a rank's forward with a chunk decodes nothing
        self.n_ranks = n_ranks
        self.prefix_cache = [[] for _ in range(n_ranks)] if prefix_cache else None   # per rank, the cached id lists
        self.iteration_s = iteration_s
        self.forward_ct = 0
        self.requests: list[FakeRequest] = []     # in the system
        self.received_bodies: list[dict] = []     # every /generate body, in arrival order
        self.next_unpinned_rank = 0
        self.profile: dict | None = None          # the open or pending window
        self.profile_windows: list[tuple[str, int, int]] = []   # profile_id, first and last traced forward_ct
        self.flush_count = 0
        self.abort_count = 0
        self.max_requests_in_system = 0
        self.shutting_down = False
        self.plugin_log_dir = plugin_log_dir
        self.gate_dir = gate_dir             # engine.yaml admission_gate_dir
        self.late_arrivals = 0               # the next injections pinned to the last rank reach it
        self.late_arrival_forwards = 1       # this many forwards after being sent
        self.late_releases = 0               # the next injections pinned to the last rank run
        self.late_release_forwards = 1       # this many forwards after the others of their gate
        self.retract_at_forward_ct: int | None = None   # retract the first decoding population request there
        self.die_on_injection: tuple[int, int] | None = None   # (mock prefix, new tokens): its arrival crashes it (die)
        self.on_death = None                 # called as it dies, e.g. to write the server log's traceback
        self.dead = False

    def start(self) -> str:
        """Serve in a new thread; returns the server URL."""
        started = threading.Event()

        def serve() -> None:
            self.loop = asyncio.new_event_loop()
            self.loop.run_until_complete(self.start_site())
            started.set()
            self.loop.run_forever()

        self.thread = threading.Thread(target=serve, daemon=True)
        self.thread.start()
        started.wait()
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        async def shut_down() -> None:
            self.iteration_task.cancel()
            self.shutting_down = True
            for request in list(self.requests):
                self.end(request, {"type": "abort", "message": "server shut down"})
            await self.runner.cleanup()
            for log_file in self.log_files:
                log_file.close()

        asyncio.run_coroutine_threadsafe(shut_down(), self.loop).result()
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join()
        self.loop.close()

    async def start_site(self) -> None:
        @web.middleware
        async def admin_only(http_request: web.Request, handler):
            # SGLang after v0.5.22 refuses its control endpoints without the server's admin key (client/engine.py
            # ADMIN_API_KEY); /generate stays open.
            if http_request.path != "/generate" \
                    and http_request.headers.get("Authorization") != f"Bearer {ADMIN_API_KEY}":
                return web.Response(status=403, text="Forbidden")
            return await handler(http_request)

        @web.middleware
        async def crashed(http_request: web.Request, handler):
            # After die, as a crashed server: the connection closed without a response.
            if self.dead:
                http_request.transport.close()
                return web.Response(status=503)   # never sent
            return await handler(http_request)

        app = web.Application(middlewares=[crashed, admin_only])
        app.add_routes([web.post("/generate", self.generate), web.post("/abort_request", self.abort_request),
                        web.post("/flush_cache", self.flush_cache), web.post("/start_profile", self.start_profile),
                        web.post("/stop_profile", self.stop_profile)])
        # Not 60 s of waiting for a handler whose client went away.
        self.runner = web.AppRunner(app, shutdown_timeout=SHUTDOWN_GRACE_S)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]
        self.steplog_dir.mkdir(parents=True, exist_ok=True)
        self.log_files = [(self.steplog_dir / f"rank{rank}.jsonl").open("a") for rank in range(self.n_ranks)]
        for rank, log_file in enumerate(self.log_files):
            log_file.write(json.dumps({"record": "hooks", "rank": rank, "targets": []}) + "\n")
        self.iteration_task = asyncio.create_task(self.iterate())

    def prefix_tokens(self, request: FakeRequest) -> int:
        """Its cached tokens: its mock prefix, or with a prefix cache what the cache held at its arrival."""
        if request.cached is not None:
            return request.cached
        return request.body["kv_hints"]["actions"][0]["payload"]["prefix_tokens"]

    def cache_hit(self, rank: int, input_ids: list[int]) -> int:
        """The longest prefix of input_ids that the rank's prefix cache holds, below its whole length."""
        best = 0
        for cached in self.prefix_cache[rank]:
            length = 0
            for mine, theirs in zip(input_ids, cached):
                if mine != theirs:
                    break
                length += 1
            best = max(best, length)
        return min(best, len(input_ids) - 1)

    def meta_info(self, request: FakeRequest) -> dict:
        prefix_tokens = self.prefix_tokens(request)
        return {"id": request.body["rid"], "finish_reason": request.finish_reason,
                "prompt_tokens": len(request.body["input_ids"]), "completion_tokens": request.output_tokens,
                "cached_tokens": prefix_tokens, "dp_rank": request.rank, "num_retractions": request.retractions}

    def die(self) -> None:
        """Crash as SGLang does when a scheduler raises: no forward any more, every connection closed without a
        response (the client's aiohttp ServerDisconnectedError), every later request too (start_site's crashed)."""
        self.dead = True
        self.iteration_task.cancel()
        if self.on_death:
            self.on_death()
        for request in list(self.requests):
            if request.transport is not None:
                request.transport.close()
            self.end(request, {"type": "abort", "message": "server crashed"})

    def end(self, request: FakeRequest, finish_reason: dict) -> None:
        request.finish_reason = finish_reason
        if self.prefix_cache is not None and finish_reason.get("type") == "length":
            self.prefix_cache[request.rank].append(request.body["input_ids"] + request.output_ids[:-1])
        self.requests.remove(request)
        request.output_events.put_nowait(None)

    async def generate(self, http_request: web.Request) -> web.StreamResponse:
        body = await http_request.json()
        self.received_bodies.append(body)
        rank = body["routed_dp_rank"]
        if rank is None:
            rank, self.next_unpinned_rank = self.next_unpinned_rank, (self.next_unpinned_rank + 1) % self.n_ranks
        request = FakeRequest(body, rank, transport=http_request.transport)
        prefix_tokens = body["kv_hints"]["actions"][0]["payload"]["prefix_tokens"]
        if self.prefix_cache is not None:
            request.cached = max(prefix_tokens, self.cache_hit(rank, body["input_ids"]))
        if body["sampling_params"]["max_new_tokens"] == 1 \
                and (prefix_tokens, len(body["input_ids"]) - prefix_tokens) == self.die_on_injection:
            self.die()
            http_request.transport.close()
            return web.Response(status=503)   # never sent
        if prefix_tokens:
            self.write_plugin_record(f"mock_prefix/rank{rank}.jsonl", {"record": "hooks", "rank": rank, "targets": []},
                                     {"record": "mock_prefix", "rid": body["rid"], "prefix_tokens": prefix_tokens})
        if body["routed_dp_rank"] is None:
            self.write_plugin_record("dispatch.jsonl", {"record": "hooks", "targets": []},
                                     {"record": "pick", "rid": body["rid"], "winner": rank})
        gate_actions = [action for action in body["kv_hints"]["actions"] if action["action_type"] == "admission_gate"]
        request.gate_id = gate_actions[0]["payload"]["gate_id"] if gate_actions else None
        forward_gates = [action for action in body["kv_hints"]["actions"] if action["action_type"] == "forward_gate"]
        request.release_forward_ct = forward_gates[0]["payload"]["release_forward_ct"] if forward_gates else None
        if body["sampling_params"]["max_new_tokens"] == 1 and rank == self.n_ranks - 1:
            if self.late_arrivals:
                self.late_arrivals -= 1
                request.arrival_forward_ct = self.forward_ct + self.late_arrival_forwards
            if self.late_releases:
                self.late_releases -= 1
                request.release_lag_forwards = self.late_release_forwards
        self.requests.append(request)
        self.max_requests_in_system = max(self.max_requests_in_system, len(self.requests))
        if self.shutting_down:   # its body was still arriving when shut_down ended the others
            self.end(request, {"type": "abort", "message": "server shut down"})
        if not body["stream"]:
            output_ids = []
            while (token_id := await request.output_events.get()) is not None:
                output_ids.append(token_id)
            return web.json_response({"output_ids": output_ids, "meta_info": self.meta_info(request)})
        response = web.StreamResponse()
        await response.prepare(http_request)
        try:
            while (token_id := await request.output_events.get()) is not None:
                event = {"output_ids": [token_id], "meta_info": self.meta_info(request)}
                await response.write(b"data: " + json.dumps(event).encode() + b"\n\n")
            await response.write(b"data: [DONE]\n\n")
        except ConnectionResetError:  # the client went away: SGLang aborts such a request
            if request in self.requests:
                self.end(request, {"type": "abort", "message": "client disconnected"})
        return response

    def write_plugin_record(self, relative_path: str, hooks_record: dict, record: dict) -> None:
        path = self.plugin_log_dir / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as log_file:
            log_file.write("".join(json.dumps(line) + "\n" for line in ([] if path.stat().st_size else [hooks_record])
                                   + [record]))

    async def abort_request(self, http_request: web.Request) -> web.Response:
        assert (await http_request.json()) == {"rid": "", "abort_all": True}
        for request in list(self.requests):
            self.end(request, {"type": "abort", "message": "Aborted", "status_code": None})
        self.abort_count += 1
        return web.Response()

    async def flush_cache(self, http_request: web.Request) -> web.Response:
        timeout_s = float(http_request.query["timeout"])
        for _ in range(int(timeout_s / self.iteration_s)):
            if not self.requests:
                self.flush_count += 1
                return web.Response(text="Cache flushed.\n")
            await asyncio.sleep(self.iteration_s)
        return web.Response(status=400, text="Timed out waiting for idle state.")

    async def start_profile(self, http_request: web.Request) -> web.Response:
        body = await http_request.json()
        assert (body["with_stack"], body["record_shapes"], body["activities"]) == (False, False, ["GPU"]), body
        # Only an open window refuses a start; a pending one is replaced (profiler_manager.py:121-160).
        assert self.profile is None or not self.profile["open"], "Profiling is already in progress"
        start_at_once = body["start_step"] is None
        self.profile = {"profile_id": body["profile_id"], "output_dir": Path(body["output_dir"]),
                        "num_steps": body["num_steps"], "open": start_at_once,
                        "first": self.forward_ct + 1 if start_at_once
                        else max(body["start_step"], self.forward_ct + 1)}
        return web.Response(text="Start profiling.\n")

    async def stop_profile(self, http_request: web.Request) -> web.Response:
        self.close_profile(self.forward_ct)
        return web.Response(text="Stop profiling.\n")

    def close_profile(self, last_forward_ct: int) -> None:
        """Record the window, which ended with forward last_forward_ct, and write its trace files."""
        self.profile["output_dir"].mkdir(parents=True, exist_ok=True)
        for rank in range(self.n_ranks):
            (self.profile["output_dir"] / f"{self.profile['profile_id']}-TP-{rank}.trace.json.gz").write_bytes(
                gzip.compress(b"{}"))
        self.profile_windows.append((self.profile["profile_id"], self.profile["first"], last_forward_ct))
        self.profile = None

    async def iterate(self) -> None:
        while True:
            await asyncio.sleep(self.iteration_s)
            self.admit_waiting()
            if any(not request.waiting for request in self.requests):
                self.run_forward()

    def admit_waiting(self) -> None:
        """As each rank's walk of its waiting queue: admit the requests that have reached it and are not
        held by their gate, to run from the next forward; write the held marker of a newly held one."""
        for request in self.requests:
            if not request.waiting or request.arrival_forward_ct > self.forward_ct:
                continue
            if request.release_forward_ct is not None and self.forward_ct + 1 < request.release_forward_ct:
                continue   # the walk builds forward forward_ct + 1
            if request.gate_id is None or self.gate_releases(request.gate_id):
                request.waiting = False
                request.first_forward_ct = self.forward_ct + 1 + request.release_lag_forwards
            else:
                (self.gate_dir / f"{request.gate_id}.{request.body['rid']}.held").touch()

    def gate_releases(self, gate_id: str) -> bool:
        """As ivsg.admission_gate: the gate's release file exists, and is empty or names a forward up to the
        one the walk builds."""
        path = self.gate_dir / gate_id
        if not path.exists():
            return False
        text = path.read_text()
        return not text.strip() or self.forward_ct + 1 >= int(text)

    def run_forward(self) -> None:
        self.forward_ct += 1
        # As Scheduler.run_batch's profile check, before the forward runs.
        if self.profile is not None and self.profile["open"] and self.profile["num_steps"] is not None \
                and self.forward_ct >= self.profile["first"] + self.profile["num_steps"]:
            self.close_profile(self.forward_ct - 1)
        if self.profile is not None and self.profile["first"] == self.forward_ct:
            self.profile["open"] = True
        now_ns = time.monotonic_ns()
        rows = [{"record": "step", "rank": rank, "forward_ct": self.forward_ct, "launch_ns": now_ns, "result_ns": now_ns,
                 "decodes": 0, "chunks": []} for rank in range(self.n_ranks)]
        if self.retract_at_forward_ct == self.forward_ct:
            retracted = next(request for request in self.requests
                             if request.prefilled and request.body["sampling_params"]["max_new_tokens"] > 1)
            retracted.prefilled, retracted.retractions = False, retracted.retractions + 1
            retracted.new_tokens_done = 0
        budgets = [self.chunk_tokens] * self.n_ranks
        running = [request for request in self.requests
                   if not request.waiting and request.first_forward_ct <= self.forward_ct]
        # Separate batching: the ranks with a chunk to run in this forward run it alone.
        prefill_ranks = {request.rank for request in running if not request.prefilled
                         and len(request.body["input_ids"]) > self.prefix_tokens(request) + request.new_tokens_done} \
            if self.separate_batching else set()
        for request in running:
            row = rows[request.rank]
            if request.prefilled:
                if request.rank in prefill_ranks:
                    continue   # waits for the prefill-only forward to end: no token
                row["decodes"] += 1
            else:
                prefix_tokens = self.prefix_tokens(request)
                left = len(request.body["input_ids"]) - prefix_tokens - request.new_tokens_done
                chunk_tokens = left if self.chunk_tokens is None else min(left, budgets[request.rank])
                if chunk_tokens == 0:
                    continue   # its rank's budget is spent: it waits for the next forward
                if self.chunk_tokens is not None:
                    budgets[request.rank] -= chunk_tokens
                row["chunks"].append({"rid": request.body["rid"], "prefix_tokens": prefix_tokens + request.new_tokens_done,
                                      "chunk_tokens": chunk_tokens})
                request.new_tokens_done += chunk_tokens
                if chunk_tokens < left:
                    continue   # not its last chunk: no token yet
                request.prefilled = True
            request.output_tokens += 1
            request.output_ids.append(request.output_tokens)
            request.output_events.put_nowait(request.output_tokens)
            max_new_tokens = request.body["sampling_params"]["max_new_tokens"]
            if request.output_tokens == max_new_tokens:
                self.end(request, {"type": "length", "length": max_new_tokens})
        for row, log_file in zip(rows, self.log_files):
            log_file.write(json.dumps(row) + "\n")
            log_file.write(json.dumps({"record": "device_time", "forward_ct": row["forward_ct"], "gpu_ms": 1.0,
                                       "category": "decode"}) + "\n")
            log_file.flush()
