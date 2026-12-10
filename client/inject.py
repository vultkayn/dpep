"""Populations and injections of the controlled cells (PLAN §6.2), on a running engine load.

A population (N, K) is N decode requests on a rank, each with a mock prefix of K - 1 tokens and one
new token, so that it decodes from its first iteration at no prefill cost (PLAN §5). An injection
(r, H, C) is one request pinned to rank r, with a mock prefix of H tokens, C new tokens and
max_new_tokens 1. Its chunk is its only forward: the overlap scheduler does not decode a request
whose queued result finishes it (v0.5.22 scheduler.py:1977, 4320-4340). The client paces itself on
the step log (ivsg.steplog), which it reads as it grows: waits count iterations, and profile windows
start at an absolute forward_ct. Request indices run over the whole engine load, so that no two
requests share a radix-tree prefix (D10) without a cache flush between configurations: a flush also
empties the device allocator cache, which would weigh on the next eager forward (engine.flush_cache).

Appends to a records file (<run_dir>/cells.jsonl for the cells of cells.yaml), one JSON object per line
with a `record` key, the records of each configuration once it has passed its checks:
- injection: cell, config_index, repeat, attempt, profile_id (None for a plain repeat), rid, rank,
  history_tokens, chunk_tokens, send_ns and response_ns (host monotonic clock, as the plugins' logs),
  meta_info, forward_ct (the iteration that ran its chunk, from the step log). A repeat's injections are
  admitted together, behind one admission gate (run_injections), so that cell S's chunks run in one
  iteration; a repeat whose chunks still ran in two (the release between two ranks' walks of their
  waiting queues) is attempted again. Every attempt is recorded, each a valid measurement of the
  batches it ran;
- profile_window: cell, config_index, profile_id, trace_dir, num_steps (None: an idle engine's window,
  stopped after its injection), first_forward_ct and last_forward_ct (traced, both included);
- config: cell, config_index, load, population ([decodes, context_tokens] per rank), injections (as in
  cells.yaml), first_forward_ct (the first forward the configuration can have run), settled_forward_ct
  (the last of the population's admission and settle steps, which are discarded), last_forward_ct (the
  last before the population's abort).
"""
import asyncio
import collections
import itertools
import json
import os
import statistics
import time
from pathlib import Path
from typing import Callable, Iterator

import aiohttp

from client import engine
from client import requests as client_requests
from client.replay import NS_PER_MS, client_session

RECENT_STEPS = 64   # rank 0's latest step rows whose result times StepLogFollower keeps, for median_step_ms
RELEASE_LEAD_FORWARDS = 4   # release_gate: the gate opens this many forwards past the step log's latest


class StepLogFollower:
    """An engine load's step log (ivsg.steplog), read as the ranks write it: each rank's latest step
    row, rank 0's latest result times, and the chunks each request ran. A class because the read positions persist from one wait to
    the next, as do the running population and the pending injections, which every wait checks."""

    def __init__(self, steplog_dir: Path, n_ranks: int, poll_s: float, timeout_s: float):
        """steplog_dir: <IVSG_LOG_DIR>/steplog. n_ranks: the attention-DP ranks. poll_s: seconds between
        two reads while waiting. timeout_s: seconds after which a wait on the engine fails."""
        self.log_paths = [steplog_dir / f"rank{rank}.jsonl" for rank in range(n_ranks)]
        self.read_offsets = [0] * n_ranks
        self.latest_steps: list[dict | None] = [None] * n_ranks
        self.recent_result_ns: collections.deque[int] = collections.deque(maxlen=RECENT_STEPS)  # rank 0's
        self.chunks: dict[str, list[dict]] = {}  # rid → {rank, forward_ct, prefix_tokens, chunk_tokens} of each chunk
        self.poll_s = poll_s
        self.timeout_s = timeout_s
        self.population: dict[str, asyncio.Task] = {}  # rid → task of the running population's requests
        self.injection_tasks: list[asyncio.Task] = []  # the injections sent and not yet answered

    def read_new_rows(self) -> None:
        """Read the rows the ranks have written since the last call; a line still being written is read
        by a later call."""
        for rank, log_path in enumerate(self.log_paths):
            if not log_path.exists():
                continue
            with log_path.open("rb") as log_file:
                log_file.seek(self.read_offsets[rank])
                new_bytes = log_file.read()
            complete_lines = new_bytes[:new_bytes.rfind(b"\n") + 1]
            self.read_offsets[rank] += len(complete_lines)
            for row in map(json.loads, complete_lines.splitlines()):
                if row["record"] == "step":
                    self.latest_steps[rank] = row
                    if rank == 0:
                        self.recent_result_ns.append(row["result_ns"])
                    for chunk in row["chunks"]:
                        self.chunks.setdefault(chunk["rid"], []).append({
                            "rank": rank, "forward_ct": row["forward_ct"], "prefix_tokens": chunk["prefix_tokens"],
                            "chunk_tokens": chunk["chunk_tokens"]})

    def logged_forward_cts(self) -> list[int]:
        """Each rank's latest logged forward_ct, 0 before its first."""
        return [0 if step is None else step["forward_ct"] for step in self.latest_steps]

    def latest_forward_ct(self) -> int:
        """The latest forward every rank has logged (DP attention runs the ranks' forwards in lockstep)."""
        return min(self.logged_forward_cts())

    def median_step_ms(self, n_steps: int) -> float:
        """The median time between the results of rank 0's latest n_steps + 1 logged forwards, in ms:
        robust to a chunk iteration or an idle gap among them. Fails before two forwards are logged."""
        assert n_steps < RECENT_STEPS, (n_steps, RECENT_STEPS)
        result_ns = list(self.recent_result_ns)[-(n_steps + 1):]
        assert len(result_ns) > 1, "step log: fewer than two forwards logged"
        return statistics.median(later - earlier for earlier, later in zip(result_ns, result_ns[1:])) / NS_PER_MS

    def decodes_per_rank(self) -> list[int]:
        """The decodes in each rank's latest step row, 0 before its first."""
        return [0 if step is None else step["decodes"] for step in self.latest_steps]

    def prefilled_tokens(self, rid: str) -> int:
        """How far the logged chunks of request rid have prefilled its input, in tokens (prefix
        included); 0 before its first chunk."""
        return max((chunk["prefix_tokens"] + chunk["chunk_tokens"] for chunk in self.chunks.get(rid, ())),
                   default=0)

    def check_requests(self) -> None:
        """Fail if a request of the running population has ended (re-raising its error if it failed) or
        was retracted, or if a pending injection failed. A population decodes until its abort: one that
        ended early would leave the engine idle and every wait stalled until its timeout. A retracted
        request releases its KV and is prefilled again (schedule_batch.py:2242-2277, 3298), a second
        chunk in the step log: its rank's decodes, and the configuration's measurement, changed."""
        for rid, task in self.population.items():
            assert not task.done(), ("population request ended before its abort", task.result())
            assert len(self.chunks.get(rid, ())) <= 1, ("population request retracted", rid, self.chunks[rid])
        for task in self.injection_tasks:
            if task.done():
                task.result()   # re-raises its error

    async def wait_until(self, condition: Callable[[], bool], description: str) -> None:
        """Read new rows until condition() holds. Fails after timeout_s, description naming what was
        waited for, or as soon as check_requests fails."""
        deadline = time.monotonic() + self.timeout_s
        self.read_new_rows()
        while not condition():
            self.check_requests()
            assert time.monotonic() < deadline, f"step log: no {description} after {self.timeout_s} s"
            await asyncio.sleep(self.poll_s)
            self.read_new_rows()

    async def wait_for_iterations(self, n_iterations: int) -> None:
        """Wait until every rank has logged n_iterations more forwards than now."""
        self.read_new_rows()
        target_forward_ct = self.latest_forward_ct() + n_iterations
        await self.wait_until(lambda: self.latest_forward_ct() >= target_forward_ct, f"forward {target_forward_ct}")


def rank_populations(population: dict, n_ranks: int) -> list[tuple[int, int]]:
    """A cells.yaml population as (decodes, context_tokens) per rank, in rank order: `all` gives every
    rank the same; otherwise the ranks not listed are empty, (0, 0)."""
    if "all" in population:
        assert len(population) == 1, population
        return [tuple(population["all"])] * n_ranks
    assert set(population) <= set(range(n_ranks)), population
    return [tuple(population.get(rank, (0, 0))) for rank in range(n_ranks)]


async def post_generate(session: aiohttp.ClientSession, body: bytes) -> dict:
    """Send one non-streamed /generate request; returns its response once the request has ended.
    Fails on an error status."""
    async with session.post("/generate", data=body) as response:
        response.raise_for_status()
        return await response.json()


def start_population(session: aiohttp.ClientSession, run_name: str, population: list[tuple[int, int]],
                     request_indices: Iterator[int], max_new_tokens: int, token_id_range: tuple[int, int],
                     token_id_seed: int) -> dict[str, asyncio.Task]:
    """Send each rank's decodes, pinned to the rank: a mock prefix of context_tokens - 1 tokens and one
    new token each, so that each decodes from its first iteration.

    population: rank_populations'. request_indices: the load's request counter (run_cells).
    max_new_tokens: cells.yaml population_max_new_tokens, which must outlast the configuration.
    token_id_range, token_id_seed: random_token_ids'.
    Returns the requests' tasks by rid; they end once the requests are aborted.
    """
    tasks = {}
    for rank, (decodes, context_tokens) in enumerate(population):
        for _ in range(decodes):
            request_index = next(request_indices)
            rid = client_requests.request_id(run_name, request_index)
            token_ids = client_requests.random_token_ids(request_index, context_tokens, token_id_range,
                                                         token_id_seed)
            body = client_requests.generate_request_body(rid, token_ids, context_tokens - 1, max_new_tokens,
                                                         stream=False, routed_dp_rank=rank)
            tasks[rid] = asyncio.create_task(post_generate(session, body))
    return tasks


async def post_timed(session: aiohttp.ClientSession, body: bytes, record: dict) -> None:
    """post_generate, adding send_ns, the response's meta_info and response_ns to record."""
    record["send_ns"] = time.monotonic_ns()
    record["meta_info"] = (await post_generate(session, body))["meta_info"]
    record["response_ns"] = time.monotonic_ns()


async def run_injections(session: aiohttp.ClientSession, follower: StepLogFollower, run_name: str,
                         injections: list[list[int]], request_indices: Iterator[int],
                         token_id_range: tuple[int, int], token_id_seed: int, gate_dir: Path,
                         gate_id: str) -> list[dict]:
    """Send the injections, [rank, history_tokens, chunk_tokens] each, together: each pinned to its
    rank, with a mock prefix of history_tokens, chunk_tokens new tokens and max_new_tokens 1, all behind
    the admission gate gate_id (ivsg.admission_gate). They reach their ranks one after the other, ~10 ms
    per 33K-id body (a batch request cannot pin its items to different ranks, io_struct.py:298, 1031),
    so the gate is released only once each is held in its rank's waiting queue, from a forward no rank
    has begun to build (release_gate): every rank, and every process of its attention-TP group, then
    admits them in that forward (cell S). Returns, once every chunk is logged and every response has
    come, one record each: rid, rank, history_tokens, chunk_tokens, release_forward_ct, send_ns,
    meta_info, response_ns.
    Fails, after the follower's timeout, if a request is never held, a chunk is not logged or a response
    does not follow; at once if a request fails.
    gate_dir: engine.yaml admission_gate_dir, where the gate's files are made and removed again.
    gate_id: unique within the engine load. Other parameters: start_population's.
    """
    records, bodies = [], []
    for rank, history_tokens, chunk_tokens in injections:
        request_index = next(request_indices)
        rid = client_requests.request_id(run_name, request_index)
        token_ids = client_requests.random_token_ids(request_index, history_tokens + chunk_tokens, token_id_range,
                                                     token_id_seed)
        bodies.append(client_requests.generate_request_body(rid, token_ids, history_tokens, 1, stream=False,
                                                            routed_dp_rank=rank, gate_id=gate_id))
        records.append({"rid": rid, "rank": rank, "history_tokens": history_tokens, "chunk_tokens": chunk_tokens})
    release_path = gate_dir / gate_id
    held_paths = [gate_dir / f"{gate_id}.{record['rid']}.held" for record in records]
    gate_dir.mkdir(parents=True, exist_ok=True)
    for path in [release_path, *gate_dir.glob(f"{gate_id}.*.held")]:   # an earlier run's, with the same rids
        path.unlink(missing_ok=True)
    follower.injection_tasks = [asyncio.create_task(post_timed(session, body, record))
                                for body, record in zip(bodies, records)]
    await follower.wait_until(lambda: all(path.exists() for path in held_paths), f"hold of {gate_id}")
    release = release_gate(follower, release_path)
    for record in records:
        record["release_forward_ct"] = release
    # Its last chunk logged, an injection is over: the engine runs nothing more for it. The step log
    # first, which the follower checks against a timeout: a request never scheduled sends no response.
    await follower.wait_until(lambda: all(follower.prefilled_tokens(record["rid"])
                                          == record["history_tokens"] + record["chunk_tokens"]
                                          for record in records), f"chunk of {records[0]['rid']}")
    # The response leaves once the chunk's result is processed, as its step row closes.
    await asyncio.wait_for(asyncio.gather(*follower.injection_tasks), follower.timeout_s)
    follower.injection_tasks = []
    for path in [release_path, *held_paths]:
        path.unlink()
    return records


def release_gate(follower: StepLogFollower, release_path: Path) -> int | None:
    """Release an admission gate (ivsg.admission_gate) from a forward that no rank has begun to build:
    RELEASE_LEAD_FORWARDS past the latest forward any rank has logged. A rank has launched at most one
    forward past its latest logged one (the overlap scheduler) and its pass in progress builds the next,
    so every process of every rank reads the file before its pass builds that forward, and all admit in
    it. On an idle engine (no population running), whose forwards do not advance, at once (an empty
    file): there the processes of an attention-TP group may admit in different passes. The file is
    written whole (a rename), as the ranks read it meanwhile. Returns the forward, None for at once."""
    if follower.population:
        follower.read_new_rows()
        release_forward_ct = max(follower.logged_forward_cts()) + RELEASE_LEAD_FORWARDS
    else:
        release_forward_ct = None
    temporary = release_path.with_name(f".{release_path.name}.tmp")
    temporary.write_text("" if release_forward_ct is None else str(release_forward_ct))
    os.replace(temporary, release_path)
    return release_forward_ct


async def open_profile_window(follower: StepLogFollower, engine_config: dict, trace_dir: Path, profile_id: str,
                              num_steps: int | None, lead_iterations: int) -> dict:
    """Start tracing every rank (engine.start_profile) and return the window's profile_window record so
    far: profile_id, trace_dir, num_steps, first_forward_ct.

    num_steps: the window's forwards, from lead_iterations past the step log's latest; returns once
        the first of them is logged. None, on an idle engine: the trace starts at once, its first
        forward is the next one, and close_profile_window stops it.
    Fails if a rank may have started the window late.
    """
    server_url, activities = engine_config["server_url"], engine_config["profile_activities"]
    follower.read_new_rows()
    if num_steps is None:
        first_forward_ct = follower.latest_forward_ct() + 1
        engine.start_profile(server_url, trace_dir, None, None, activities, profile_id)
    else:
        first_forward_ct = follower.latest_forward_ct() + lead_iterations
        engine.start_profile(server_url, trace_dir, first_forward_ct, num_steps, activities, profile_id)
        follower.read_new_rows()
        # Every rank had the request by now, and had then launched at most one forward past its latest
        # logged one (the overlap scheduler); a rank already at the window's start would start late.
        assert max(follower.logged_forward_cts()) + 1 < first_forward_ct, (profile_id,
                                                                           "raise profile_lead_iterations")
        await follower.wait_until(lambda: follower.latest_forward_ct() >= first_forward_ct,
                                  f"first forward of {profile_id}")
    return {"record": "profile_window", "profile_id": profile_id, "trace_dir": str(trace_dir),
            "num_steps": num_steps, "first_forward_ct": first_forward_ct}


async def close_profile_window(follower: StepLogFollower, server_url: str, window: dict) -> dict:
    """Wait for the end of a window of open_profile_window, or end it (num_steps None, once its
    injection's chunk is logged). Returns its profile_window record with last_forward_ct."""
    if window["num_steps"] is None:
        engine.stop_profile(server_url)
        follower.read_new_rows()
        return {**window, "last_forward_ct": follower.latest_forward_ct()}
    last_forward_ct = window["first_forward_ct"] + window["num_steps"] - 1
    # The trace is written in the forward after the window, before it runs (engine.start_profile).
    await follower.wait_until(lambda: follower.latest_forward_ct() > last_forward_ct,
                              f"end of {window['profile_id']}")
    return {**window, "last_forward_ct": last_forward_ct}


def check_injection_chunks(injections: list[dict], windows: list[dict], follower: StepLogFollower) -> None:
    """Add each injection record's forward_ct, the iteration that ran its chunk. Fails if an injection
    did not run as one chunk of chunk_tokens after its mock prefix, or was retracted, if a profiled
    injection's chunk is outside its window, or if an idle engine's window holds any other forward."""
    windows_by_id = {window["profile_id"]: window for window in windows}
    for injection in injections:
        assert injection["meta_info"]["num_retractions"] == 0, injection
        chunks = follower.chunks[injection["rid"]]
        assert [(chunk["prefix_tokens"], chunk["chunk_tokens"]) for chunk in chunks] == [
            (injection["history_tokens"], injection["chunk_tokens"])], (injection["rid"], chunks)
        injection["forward_ct"] = chunks[0]["forward_ct"]
        if injection["profile_id"] is not None:
            window = windows_by_id[injection["profile_id"]]
            traced = range(window["first_forward_ct"], window["last_forward_ct"] + 1)
            assert injection["forward_ct"] in traced, (injection["rid"], window)
            assert window["num_steps"] is not None or len(traced) == 1, window


def append_records(path: Path, records: list[dict]) -> None:
    """Append records to the JSONL file path, creating it and its directory if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as records_file:
        records_file.write("".join(json.dumps(record) + "\n" for record in records))


async def run_cell_config(session: aiohttp.ClientSession, follower: StepLogFollower, request_indices: Iterator[int],
                          engine_config: dict, cells_config: dict, cell: dict, config_index: int,
                          run_dir: Path, records_path: Path) -> None:
    """One configuration of a cell: its population, admitted then settled; its plain then profiled
    repeats (injection cells) or steps (decode-only cells), injections separated by
    decode_steps_between_injections steps, a repeat attempted again (up to injection_attempts times)
    until its injections' chunks run in one iteration; then the population's abort.

    engine_config, cells_config: engine.yaml, cells.yaml. cell: in cells.yaml's notation.
    request_indices: the load's request counter (run_cells).
    Appends the configuration's records to records_path once its checks pass (module docstring); its
    windows' traces go to <run_dir>/traces/<profile_id>/. Fails if the population does
    not decode whole from its admission to its abort, if a request was retracted, if a repeat's
    injections never ran in one iteration, or on a check of check_injection_chunks.
    """
    config = cell["configs"][config_index]
    run_name = f"{cell['name']}-c{config_index}"
    server_url = engine_config["server_url"]
    token_id_range = tuple(engine_config["random_token_id_range"])
    population = rank_populations(config["population"], engine_config["server_flags"]["attn_dp_size"])
    population_decodes = [decodes for decodes, _ in population]
    # Without decodes the engine idles between injections, so a window traces just its injection.
    window_steps = cells_config["profiled_window_iterations"] if any(population_decodes) else None
    labels = {"cell": cell["name"], "config_index": config_index}
    lead_iterations = cells_config["profile_lead_iterations"]

    follower.read_new_rows()
    first_forward_ct = follower.latest_forward_ct() + 1
    follower.population = start_population(session, run_name, population, request_indices,
                                           cells_config["population_max_new_tokens"], token_id_range,
                                           cells_config["token_id_seed"])
    if any(population_decodes):
        # Every request's chunk first: rows from before them can show the same decodes (the previous population's).
        await follower.wait_until(lambda: all(rid in follower.chunks for rid in follower.population)
                                  and follower.decodes_per_rank() == population_decodes, "running population")
        await follower.wait_for_iterations(cells_config["population_settle_steps"])
    settled_forward_ct = follower.latest_forward_ct()

    windows, injections = [], []
    if "injections" in config:
        for repeat in range(cell["plain_repeats"] + cell["profiled_repeats"]):
            for attempt in range(cells_config["injection_attempts"]):
                profile_id = f"{run_name}-r{repeat}-a{attempt}" if repeat >= cell["plain_repeats"] else None
                if profile_id is not None:
                    trace_dir = run_dir / engine.TRACES_SUBDIR / profile_id
                    window = await open_profile_window(follower, engine_config, trace_dir, profile_id, window_steps,
                                                       lead_iterations)
                sent = await run_injections(session, follower, run_name, config["injections"], request_indices,
                                            token_id_range, cells_config["token_id_seed"],
                                            Path(engine_config["admission_gate_dir"]),
                                            f"{run_name}-r{repeat}-a{attempt}")
                if profile_id is not None:
                    windows.append(await close_profile_window(follower, server_url, window))
                injections += [{"record": "injection", **labels, "repeat": repeat, "attempt": attempt,
                                "profile_id": profile_id, **injection} for injection in sent]
                if any(population_decodes):
                    await follower.wait_for_iterations(cells_config["decode_steps_between_injections"])
                if len({follower.chunks[injection["rid"]][0]["forward_ct"] for injection in sent}) == 1:
                    break
            else:
                raise AssertionError((run_name, repeat, "injections never ran in one iteration",
                                      "attempts:", cells_config["injection_attempts"]))
    else:
        await follower.wait_for_iterations(cell["plain_steps"])
        profile_id = f"{run_name}-steps"
        window = await open_profile_window(follower, engine_config, run_dir / engine.TRACES_SUBDIR / profile_id,
                                           profile_id, cell["profiled_steps"], lead_iterations)
        windows.append(await close_profile_window(follower, server_url, window))

    last_forward_ct = follower.latest_forward_ct()
    follower.check_requests()
    assert follower.decodes_per_rank() == population_decodes, (run_name, follower.decodes_per_rank())
    population_tasks, follower.population = list(follower.population.values()), {}
    engine.abort_all_requests(server_url)
    population_responses = await asyncio.wait_for(asyncio.gather(*population_tasks), follower.timeout_s)
    # A retraction between two waits, its request admitted again before the next read, shows only here.
    assert all(response["meta_info"]["num_retractions"] == 0 for response in population_responses), run_name
    check_injection_chunks(injections, windows, follower)
    config_record = {"record": "config", **labels, "load": cell["load"], "population": population,
                     "injections": config.get("injections", []), "first_forward_ct": first_forward_ct,
                     "settled_forward_ct": settled_forward_ct, "last_forward_ct": last_forward_ct}
    window_records = [{**labels, **window} for window in windows]
    append_records(records_path, [*injections, *window_records, config_record])


async def run_cells(engine_config: dict, cells_config: dict, cells: list[dict], run_dir: Path,
                    records_path: Path) -> None:
    """Every configuration of every cell of cells, in order (run_cell_config), on the running, idle engine
    whose run directory is run_dir, the records appended to records_path.

    cells_config: cells.yaml, whose keys other than its cells pace every cell. cells: in cells.yaml's
    notation, all of the running engine's load (cells.yaml's own, or preflight.yaml's).

    Flushes the radix cache first, so that the load's request indices can start at 0 (D10). The
    flush's allocator cost (engine.flush_cache) falls on the first configuration's population
    admission, which is discarded: fails if that configuration has no population. Fails at once if
    records_path exists: its cells already ran on this engine, and their rids and step log rows would
    repeat (client/run_stages.py starts each engine load in a run directory of its own).
    """
    assert not records_path.exists(), (records_path, "cells already run in this run directory")
    n_ranks = engine_config["server_flags"]["attn_dp_size"]
    first_population = rank_populations(cells[0]["configs"][0]["population"], n_ranks)
    assert any(decodes for decodes, _ in first_population), (cells[0]["name"],
                                                              "the load's first cell needs a population")
    engine.flush_cache(engine_config["server_url"], engine_config["flush_timeout_s"])
    follower = StepLogFollower(run_dir / engine.PLUGIN_LOGS_SUBDIR / "steplog", n_ranks,
                               cells_config["step_log_poll_s"], cells_config["engine_wait_timeout_s"])
    request_indices = itertools.count()
    async with client_session(engine_config["server_url"]) as session:
        try:
            for cell in cells:
                for config_index in range(len(cell["configs"])):
                    await run_cell_config(session, follower, request_indices, engine_config, cells_config, cell,
                                          config_index, run_dir, records_path)
        finally:
            # After a failure, end the population's and the injections' requests, so that their errors are
            # not reported over it.
            pending = [*follower.population.values(), *follower.injection_tasks]
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
