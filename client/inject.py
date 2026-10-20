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

Appends to <run_dir>/cells.jsonl, one JSON object per line with a `record` key, the records of each
configuration once it has passed its checks:
- injection: cell, config_index, repeat, profile_id (None for a plain repeat), rid, rank,
  history_tokens, chunk_tokens, send_ns and response_ns (host monotonic clock, as the plugins' logs),
  meta_info, forward_ct (the iteration that ran its chunk, from the step log);
- profile_window: cell, config_index, profile_id, trace_dir, num_steps (None: an idle engine's window,
  stopped after its injection), first_forward_ct and last_forward_ct (traced, both included);
- config: cell, config_index, load, population ([decodes, context_tokens] per rank), injections (as in
  cells.yaml), first_forward_ct (the first forward the configuration can have run), settled_forward_ct
  (the last of the population's admission and settle steps, which are discarded), last_forward_ct (the
  last before the population's abort).
"""
import asyncio
import itertools
import json
import time
from pathlib import Path
from typing import Callable, Iterator

import aiohttp

from client import engine
from client import requests as client_requests
from client.replay import client_session


class StepLogFollower:
    """An engine load's step log (ivsg.steplog), read as the ranks write it: each rank's latest step
    row, and the chunks each request ran. A class because the read positions persist from one wait to
    the next, as does the running population, which every wait checks."""

    def __init__(self, steplog_dir: Path, n_ranks: int, poll_s: float, timeout_s: float):
        """steplog_dir: <IVSG_LOG_DIR>/steplog. n_ranks: the attention-DP ranks. poll_s: seconds between
        two reads while waiting. timeout_s: seconds after which a wait fails."""
        self.log_paths = [steplog_dir / f"rank{rank}.jsonl" for rank in range(n_ranks)]
        self.read_offsets = [0] * n_ranks
        self.latest_steps: list[dict | None] = [None] * n_ranks
        self.chunks: dict[str, list[dict]] = {}  # rid → {forward_ct, prefix_tokens, chunk_tokens} of each chunk
        self.poll_s = poll_s
        self.timeout_s = timeout_s
        self.population: dict[str, asyncio.Task] = {}  # rid → task of the running population's requests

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
                    for chunk in row["chunks"]:
                        self.chunks.setdefault(chunk["rid"], []).append({
                            "forward_ct": row["forward_ct"], "prefix_tokens": chunk["prefix_tokens"],
                            "chunk_tokens": chunk["chunk_tokens"]})

    def logged_forward_cts(self) -> list[int]:
        """Each rank's latest logged forward_ct, 0 before its first."""
        return [0 if step is None else step["forward_ct"] for step in self.latest_steps]

    def latest_forward_ct(self) -> int:
        """The latest forward every rank has logged (DP attention runs the ranks' forwards in lockstep)."""
        return min(self.logged_forward_cts())

    def decodes_per_rank(self) -> list[int]:
        """The decodes in each rank's latest step row, 0 before its first."""
        return [0 if step is None else step["decodes"] for step in self.latest_steps]

    def prefilled_tokens(self, rid: str) -> int:
        """How far the logged chunks of request rid have prefilled its input, in tokens (prefix
        included); 0 before its first chunk."""
        return max((chunk["prefix_tokens"] + chunk["chunk_tokens"] for chunk in self.chunks.get(rid, ())),
                   default=0)

    def check_population(self) -> None:
        """Fail if a request of the running population has ended, re-raising its error if it failed: a
        population decodes until its abort, and one that ended early would leave the engine idle and
        every wait stalled until its timeout."""
        for task in self.population.values():
            assert not task.done(), ("population request ended before its abort", task.result())

    async def wait_until(self, condition: Callable[[], bool], description: str) -> None:
        """Read new rows until condition() holds. Fails after timeout_s, description naming what was
        waited for, or as soon as check_population fails."""
        deadline = time.monotonic() + self.timeout_s
        self.read_new_rows()
        while not condition():
            self.check_population()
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


async def send_injections(session: aiohttp.ClientSession, run_name: str, injections: list[list[int]],
                          request_indices: Iterator[int], token_id_range: tuple[int, int],
                          token_id_seed: int) -> list[dict]:
    """Send the injections, [rank, history_tokens, chunk_tokens] each, together: each pinned to its
    rank, with a mock prefix of history_tokens, chunk_tokens new tokens and max_new_tokens 1. The bodies
    are encoded before any is sent (~10 ms per 128K ids), so that the requests of cell S reach the
    engine as close together as they can. Returns, once all have completed, one record each: rid, rank,
    history_tokens, chunk_tokens, send_ns, meta_info, response_ns. Other parameters: start_population's.
    """
    records, bodies = [], []
    for rank, history_tokens, chunk_tokens in injections:
        request_index = next(request_indices)
        rid = client_requests.request_id(run_name, request_index)
        token_ids = client_requests.random_token_ids(request_index, history_tokens + chunk_tokens, token_id_range,
                                                     token_id_seed)
        bodies.append(client_requests.generate_request_body(rid, token_ids, history_tokens, 1, stream=False,
                                                            routed_dp_rank=rank))
        records.append({"rid": rid, "rank": rank, "history_tokens": history_tokens, "chunk_tokens": chunk_tokens})
    await asyncio.gather(*(post_timed(session, body, record) for body, record in zip(bodies, records)))
    return records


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
    did not run as one chunk of chunk_tokens after its mock prefix, if a profiled injection's chunk is
    outside its window, or if an idle engine's window holds any other forward."""
    windows_by_id = {window["profile_id"]: window for window in windows}
    for injection in injections:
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
                          run_dir: Path) -> None:
    """One configuration of a cell: its population, admitted then settled; its plain then profiled
    repeats (injection cells) or steps (decode-only cells), injections separated by
    decode_steps_between_injections steps; then the population's abort.

    engine_config, cells_config: engine.yaml, cells.yaml. cell: one of cells_config's cells.
    request_indices: the load's request counter (run_cells).
    Appends the configuration's records to <run_dir>/cells.jsonl once its checks pass (module
    docstring); its windows' traces go to <run_dir>/traces/<profile_id>/. Fails if the population does
    not decode whole from its admission to its abort, or on a check of check_injection_chunks.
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
            profile_id = f"{run_name}-r{repeat}" if repeat >= cell["plain_repeats"] else None
            if profile_id is not None:
                trace_dir = run_dir / engine.TRACES_SUBDIR / profile_id
                window = await open_profile_window(follower, engine_config, trace_dir, profile_id, window_steps,
                                                   lead_iterations)
            sent = await send_injections(session, run_name, config["injections"], request_indices, token_id_range,
                                         cells_config["token_id_seed"])
            # Its last chunk logged, an injection is over: the engine runs nothing more for it.
            await follower.wait_until(lambda: all(follower.prefilled_tokens(injection["rid"])
                                                  == injection["history_tokens"] + injection["chunk_tokens"]
                                                  for injection in sent), f"chunk of {sent[0]['rid']}")
            if profile_id is not None:
                windows.append(await close_profile_window(follower, server_url, window))
            injections += [{"record": "injection", **labels, "repeat": repeat, "profile_id": profile_id,
                            **injection} for injection in sent]
            if any(population_decodes):
                await follower.wait_for_iterations(cells_config["decode_steps_between_injections"])
    else:
        await follower.wait_for_iterations(cell["plain_steps"])
        profile_id = f"{run_name}-steps"
        window = await open_profile_window(follower, engine_config, run_dir / engine.TRACES_SUBDIR / profile_id,
                                           profile_id, cell["profiled_steps"], lead_iterations)
        windows.append(await close_profile_window(follower, server_url, window))

    last_forward_ct = follower.latest_forward_ct()
    follower.check_population()
    assert follower.decodes_per_rank() == population_decodes, (run_name, follower.decodes_per_rank())
    population_tasks, follower.population = list(follower.population.values()), {}
    engine.abort_all_requests(server_url)
    await asyncio.gather(*population_tasks)
    check_injection_chunks(injections, windows, follower)
    config_record = {"record": "config", **labels, "load": cell["load"], "population": population,
                     "injections": config.get("injections", []), "first_forward_ct": first_forward_ct,
                     "settled_forward_ct": settled_forward_ct, "last_forward_ct": last_forward_ct}
    window_records = [{**labels, **window} for window in windows]
    append_records(run_dir / "cells.jsonl", [*injections, *window_records, config_record])


async def run_cells(engine_config: dict, cells_config: dict, load_name: str, run_dir: Path) -> None:
    """Every configuration of every cell whose load is load_name, in cells.yaml order (run_cell_config),
    on the running, idle engine of that load, whose run directory is run_dir.

    Flushes the radix cache first, so that the load's request indices can start at 0 (D10). The
    flush's allocator cost (engine.flush_cache) falls on the first configuration's population
    admission, which is discarded: fails if that configuration has no population.
    """
    n_ranks = engine_config["server_flags"]["attn_dp_size"]
    cells = [cell for cell in cells_config["cells"] if cell["load"] == load_name]
    first_population = rank_populations(cells[0]["configs"][0]["population"], n_ranks)
    assert any(decodes for decodes, _ in first_population), (cells[0]["name"],
                                                              "the load's first cell needs a population")
    engine.flush_cache(engine_config["server_url"], engine_config["flush_timeout_s"])
    follower = StepLogFollower(run_dir / engine.PLUGIN_LOGS_SUBDIR / "steplog", n_ranks,
                               cells_config["step_log_poll_s"], cells_config["step_log_timeout_s"])
    request_indices = itertools.count()
    async with client_session(engine_config["server_url"]) as session:
        try:
            for cell in cells:
                for config_index in range(len(cell["configs"])):
                    await run_cell_config(session, follower, request_indices, engine_config, cells_config, cell,
                                          config_index, run_dir)
        finally:
            # After a failure, end the population's requests, so that their errors are not reported over it.
            for task in follower.population.values():
                task.cancel()
            await asyncio.gather(*follower.population.values(), return_exceptions=True)
