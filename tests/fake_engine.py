"""A fake SGLang v0.5.22 engine for the client's tests (B4): the HTTP endpoints the client calls, served
from a thread of its own, and a step log written as ivsg.steplog writes it.

It keeps only what the client relies on. While any request is in the system, every rank runs one
forward per iteration, in lockstep, and writes its step row. A new request runs its input past its
mock prefix as one chunk, which emits its first token; a running request decodes one token per
iteration; a request ends after max_new_tokens tokens, at an abort, or when its streaming client
disconnects. Pinned requests run on their rank, the others round-robin. A profile window opens and
closes as SGLang's do (profiler_manager.py:143-157, 447-457) and writes one trace file per rank.
Tests can hold an injection back (a straddled or never scheduled chunk) and retract a decode, which
then runs its input again as a chunk, as SGLang's retract_decode does. The plugins' other logs are
written as ivsg writes them: a mock_prefix record per request with a prefix, on its rank, and the DP
controller's pick of every request not pinned.
"""
import asyncio
import gzip
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path

from aiohttp import web

SHUTDOWN_GRACE_S = 1.0


@dataclass
class FakeRequest:
    body: dict
    rank: int
    prefilled: bool = False
    output_tokens: int = 0
    finish_reason: dict | None = None
    first_forward_ct: int = 0    # not run before this forward
    retractions: int = 0
    output_events: asyncio.Queue = field(default_factory=asyncio.Queue)  # each output token, then None at the end


class FakeEngine:
    def __init__(self, plugin_log_dir: Path, n_ranks: int, iteration_s: float):
        self.steplog_dir = plugin_log_dir / "steplog"
        self.n_ranks = n_ranks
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
        self.injections_to_hold = 0          # the next injections pinned to the last rank are held back
        self.hold_forwards = 1               # by this many forwards past the others
        self.retract_at_forward_ct: int | None = None   # retract the first decoding population request there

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

    async def start_site(self) -> None:
        app = web.Application()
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

    def meta_info(self, request: FakeRequest) -> dict:
        prefix_tokens = request.body["kv_hints"]["actions"][0]["payload"]["prefix_tokens"]
        return {"id": request.body["rid"], "finish_reason": request.finish_reason,
                "prompt_tokens": len(request.body["input_ids"]), "completion_tokens": request.output_tokens,
                "cached_tokens": prefix_tokens, "dp_rank": request.rank, "num_retractions": request.retractions}

    def end(self, request: FakeRequest, finish_reason: dict) -> None:
        request.finish_reason = finish_reason
        self.requests.remove(request)
        request.output_events.put_nowait(None)

    async def generate(self, http_request: web.Request) -> web.StreamResponse:
        body = await http_request.json()
        self.received_bodies.append(body)
        rank = body["routed_dp_rank"]
        if rank is None:
            rank, self.next_unpinned_rank = self.next_unpinned_rank, (self.next_unpinned_rank + 1) % self.n_ranks
        request = FakeRequest(body, rank)
        prefix_tokens = body["kv_hints"]["actions"][0]["payload"]["prefix_tokens"]
        if prefix_tokens:
            self.write_plugin_record(f"mock_prefix/rank{rank}.jsonl", {"record": "hooks", "rank": rank, "targets": []},
                                     {"record": "mock_prefix", "rid": body["rid"], "prefix_tokens": prefix_tokens})
        if body["routed_dp_rank"] is None:
            self.write_plugin_record("dispatch.jsonl", {"record": "hooks", "targets": []},
                                     {"record": "pick", "rid": body["rid"], "winner": rank})
        if body["sampling_params"]["max_new_tokens"] == 1 and rank == self.n_ranks - 1 and self.injections_to_hold:
            self.injections_to_hold -= 1
            request.first_forward_ct = self.forward_ct + 1 + self.hold_forwards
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
            if self.requests:
                self.run_forward()

    def run_forward(self) -> None:
        self.forward_ct += 1
        # As Scheduler.run_batch's profile check, before the forward runs.
        if self.profile is not None and self.profile["open"] and self.profile["num_steps"] is not None \
                and self.forward_ct >= self.profile["first"] + self.profile["num_steps"]:
            self.close_profile(self.forward_ct - 1)
        if self.profile is not None and self.profile["first"] == self.forward_ct:
            self.profile["open"] = True
        rows = [{"record": "step", "rank": rank, "forward_ct": self.forward_ct, "decodes": 0, "chunks": []}
                for rank in range(self.n_ranks)]
        if self.retract_at_forward_ct == self.forward_ct:
            retracted = next(request for request in self.requests
                             if request.prefilled and request.body["sampling_params"]["max_new_tokens"] > 1)
            retracted.prefilled, retracted.retractions = False, retracted.retractions + 1
        for request in list(self.requests):
            if request.first_forward_ct > self.forward_ct:
                continue
            row = rows[request.rank]
            if request.prefilled:
                row["decodes"] += 1
            else:
                prefix_tokens = request.body["kv_hints"]["actions"][0]["payload"]["prefix_tokens"]
                row["chunks"].append({"rid": request.body["rid"], "prefix_tokens": prefix_tokens,
                                      "chunk_tokens": len(request.body["input_ids"]) - prefix_tokens})
                request.prefilled = True
            request.output_tokens += 1
            request.output_events.put_nowait(request.output_tokens)
            max_new_tokens = request.body["sampling_params"]["max_new_tokens"]
            if request.output_tokens == max_new_tokens:
                self.end(request, {"type": "length", "length": max_new_tokens})
        for row, log_file in zip(rows, self.log_files):
            log_file.write(json.dumps(row) + "\n")
            log_file.write(json.dumps({"record": "device_time", "forward_ct": row["forward_ct"], "gpu_ms": 1.0,
                                       "category": "decode"}) + "\n")
            log_file.flush()
