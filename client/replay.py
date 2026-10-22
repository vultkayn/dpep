"""The agent_70k replay (PLAN §6.3) on a running engine load: the open-loop replay of a request list,
and the closed-loop ceiling probe. Requests are not pinned: the DP controller routes them by
total_tokens. Each carries its cached prefix as a mock prefix (PLAN §5), random distinct token ids
(D10), and max_new_tokens = n_decode with ignore_eos and greedy sampling; it streams its tokens. The
server runs with --incremental-streaming-output (configs/engine.yaml), so that each event carries only
its new tokens.

Writes one JSONL file per run, one JSON object per line with a `record` key:
- replay or ceiling_probe, first: run_name, start_ns (host monotonic clock, as the plugins' logs; the
  replay sends each request at start_ns + its arrival_time), and the run's parameters;
- request, in list order (the replay: every request; the probe: those sent): index (in the request
  list), rid, the request's fields (arrival_time in ms, prefix, n_prefill, n_decode), send_ns (None if
  the replay stopped before its arrival), token_ns (the arrival of every output
  token), end_ns (None if the run stopped before the request completed), meta_info (the last one
  received, None before any token).
"""
import asyncio
import json
import time
from pathlib import Path
from typing import Iterator

import aiohttp

from client import engine
from client import requests as client_requests

NS_PER_MS = 1_000_000
NS_PER_S = 1_000_000_000


def client_session(server_url: str) -> aiohttp.ClientSession:
    """The HTTP session of every client request to the engine at server_url. No overall timeout: a
    request lives as long as its queueing and decode, minutes. No connection limit: every request in
    the system holds a connection, and aiohttp's default limit (100) would hold back a population.
    Idle connections are dropped after 1 s, before SGLang's uvicorn closes them (SGLANG_TIMEOUT_KEEP_ALIVE,
    5 s): with aiohttp's default 15 s, a request sent on a connection as the server closes it fails with
    ServerDisconnectedError (P2's stage 4 cells, I-alone, 2026-10-22)."""
    return aiohttp.ClientSession(base_url=server_url, timeout=aiohttp.ClientTimeout(total=None),
                                 connector=aiohttp.TCPConnector(limit=0, keepalive_timeout=1),
                                 headers={"Content-Type": "application/json"})


def request_record(request: dict, request_index: int, run_name: str) -> dict:
    """The record of the request_index-th request of a request list (module docstring), before it is
    sent."""
    return {"record": "request", "index": request_index, "rid": client_requests.request_id(run_name, request_index),
            **request, "send_ns": None, "token_ns": [], "end_ns": None, "meta_info": None}


def replay_request_body(record: dict, token_id_range: tuple[int, int], token_id_seed: int) -> bytes:
    """The /generate body of a request record: unpinned, streamed, prefix as a mock prefix.
    token_id_range, token_id_seed: random_token_ids'. Encoding ~70K ids takes ~10 ms."""
    token_ids = client_requests.random_token_ids(record["index"], record["prefix"] + record["n_prefill"],
                                                 token_id_range, token_id_seed)
    return client_requests.generate_request_body(record["rid"], token_ids, record["prefix"], record["n_decode"],
                                                 stream=True, routed_dp_rank=None)


async def stream_request(session: aiohttp.ClientSession, body: bytes, record: dict) -> None:
    """Send one streamed /generate request and fill its record as events arrive: send_ns, the arrival
    of every output token, the last meta_info, then end_ns. Filled in place, so that a request still in
    flight when the run stops keeps what it received. Fails on an error status or an error event."""
    record["send_ns"] = time.monotonic_ns()
    async with session.post("/generate", data=body) as response:
        response.raise_for_status()
        # Server-sent events: "data: <json>" lines, a blank line after each, "data: [DONE]" last
        # (entrypoints/http_server.py:933-959).
        async for line in response.content:
            arrival_ns = time.monotonic_ns()
            if not line.startswith(b"data: "):
                continue
            payload = line.removeprefix(b"data: ").strip()
            if payload == b"[DONE]":
                break
            event = json.loads(payload)
            assert "error" not in event, (record["rid"], event)
            record["token_ns"] += [arrival_ns] * len(event["output_ids"])
            record["meta_info"] = event["meta_info"]
    record["end_ns"] = time.monotonic_ns()


async def stream_request_at(session: aiohttp.ClientSession, due_ns: int, body: bytes, record: dict) -> None:
    """stream_request once the host monotonic clock reaches due_ns."""
    await asyncio.sleep(max(0, due_ns - time.monotonic_ns()) / NS_PER_S)
    await stream_request(session, body, record)


async def cancel_tasks(tasks: list[asyncio.Task]) -> None:
    """Cancel the tasks still running and wait for all of them; re-raise the first one that failed."""
    for task in tasks:
        task.cancel()
    outcomes = await asyncio.gather(*tasks, return_exceptions=True)
    failures = [outcome for outcome in outcomes if isinstance(outcome, Exception)]  # not CancelledError
    if failures:
        raise failures[0]


def write_run_records(output_path: Path, header: dict, records: list[dict]) -> None:
    """Write the run's header and request records as JSONL (module docstring). Creates the parent
    directory."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("".join(json.dumps(record) + "\n" for record in [header, *records]))


async def replay_open_loop(server_url: str, request_list: list[dict], measured_indices: range, run_name: str,
                           token_id_range: tuple[int, int], token_id_seed: int, output_path: Path,
                           replay_started: asyncio.Future) -> None:
    """Send each request of request_list at its arrival_time after the start, whatever the others do
    (open loop); stop as soon as every measured request has completed, cancel the rest and abort what
    the engine still runs.

    request_list: client/requests.py's list, in arrival order (arrival_time in ms).
    measured_indices: client/requests.measured_request_indices'.
    run_name: the rids' prefix, unique per run.
    token_id_range, token_id_seed: random_token_ids'.
    output_path: the run's records (module docstring).
    replay_started: resolved with (start_ns, the request records) once the clock starts; the records are
        filled in place as the requests run (run_stages' window sampler reads them).
    Fails if any request fails. Side effect: the engine is left idle, its radix cache holding the run's
    prefixes; flush it before the next run (PLAN §6.3).
    """
    records = [request_record(request, index, run_name) for index, request in enumerate(request_list)]
    # Encoded before the clock starts: at send time, encoding would delay the other requests' events.
    bodies = [replay_request_body(record, token_id_range, token_id_seed) for record in records]
    async with client_session(server_url) as session:
        start_ns = time.monotonic_ns()
        replay_started.set_result((start_ns, records))
        due_ns = [start_ns + round(request["arrival_time"] * NS_PER_MS) for request in request_list]
        tasks = [asyncio.create_task(stream_request_at(session, request_due_ns, body, record))
                 for request_due_ns, body, record in zip(due_ns, bodies, records, strict=True)]
        try:
            await asyncio.gather(*(tasks[index] for index in measured_indices))
        finally:
            await cancel_tasks(tasks)
    engine.abort_all_requests(server_url)
    header = {"record": "replay", "run_name": run_name, "start_ns": start_ns,
              "measured_indices": [measured_indices.start, measured_indices.stop]}
    write_run_records(output_path, header, records)


async def stream_requests_back_to_back(session: aiohttp.ClientSession, request_list: list[dict],
                                       request_indices: Iterator[int], records: list[dict], run_name: str,
                                       token_id_range: tuple[int, int], token_id_seed: int) -> None:
    """One slot of the closed loop: stream the next unsent request of request_list, again and again,
    each once the previous one has completed. request_indices is shared by all slots, so each request
    is sent once, in list order; each record is appended to records as it is sent. Its body is encoded
    at send time (~10 ms), which only delays the other slots. Fails when request_list runs out."""
    for index in request_indices:
        record = request_record(request_list[index], index, run_name)
        records.append(record)
        await stream_request(session, replay_request_body(record, token_id_range, token_id_seed), record)
    raise AssertionError(f"{run_name}: the probe's request list ran out")


async def probe_ceiling(server_url: str, request_list: list[dict], requests_in_system: int, duration_s: float,
                        run_name: str, token_id_range: tuple[int, int], token_id_seed: int,
                        output_path: Path) -> None:
    """Closed loop: keep requests_in_system requests of request_list in the system for duration_s, each
    sent as soon as another completes, in list order (arrival times are not used); then cancel the
    requests in flight and abort what the engine still runs. The completed requests' end_ns are the
    completions the ceiling is measured on (analysis/ceiling.py).

    request_list: client/requests.py's list, longer than the requests completing in duration_s.
    requests_in_system: the platform file's probe_requests_in_system.
    duration_s: the probe's warm-up plus its window (replay.yaml ceiling_probe), seconds.
    run_name, token_id_range, token_id_seed, output_path: as replay_open_loop's.
    Fails if a request fails or if request_list runs out before duration_s. Side effect: as
    replay_open_loop's.
    """
    records = []
    request_indices = iter(range(len(request_list)))
    async with client_session(server_url) as session:
        start_ns = time.monotonic_ns()
        slots = [asyncio.create_task(stream_requests_back_to_back(session, request_list, request_indices, records,
                                                                  run_name, token_id_range, token_id_seed))
                 for _ in range(requests_in_system)]
        await asyncio.wait(slots, timeout=duration_s, return_when=asyncio.FIRST_EXCEPTION)
        await cancel_tasks(slots)
    engine.abort_all_requests(server_url)
    header = {"record": "ceiling_probe", "run_name": run_name, "start_ns": start_ns,
              "requests_in_system": requests_in_system, "duration_s": duration_s}
    write_run_records(output_path, header, records)
