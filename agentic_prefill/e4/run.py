"""E4's driver (e4.yaml, plan.py): a campaign's clusters in order, each one's prefill and decode servers started
together, read back, probed, warmed up, its runs run, then stopped. In SGLang's Python, from the checkout
(native/e4_run.sh passes the last two options):
    python -m agentic_prefill.e4.run <campaign> [<campaign> ...] [--plan] [--config agentic_prefill/e4/e4.yaml]
        [--results-dir /workspace/results/e4] [--moe-config-dir <dir>] [--sglang-version <version>]
Several campaigns run one after the other (pilot small: small's loads come from the pilot's knee).

A turn goes to both servers of its session's pair at once (plan.py EngineSpec.pair), as SGLang's routers send it: the same
ids and sampling, and the prefill server's bootstrap address with a room number of its own. The decode server allocates
the turn's KV and tells the prefill server where; that one computes what its cache lacks, sends the KV and answers; the
decode server streams the output. The driver places the turns itself: no router, whose choices would move the queue.

Per cluster start, before its runs:
- the link probe: per (prefill server, decode server), a request of link_probe_tokens, all but one a mock prefix, twice; the
  better rate of its KV transfer (ivsg.pd_log). Below engine.min_link_gb_s the cluster is refused: not NVLink;
- the T_dec probe: E3's, through the first pair;
- the warm-up: E3's, engine_warmup_s of closed-loop sessions at the campaign's lowest λ, not measured.

A run (one λ, seed and mode): every server's cache flushed, then, from the sessions of e3/sessions.py draw (E3's, the
same for a seed at every λ but for their spacing):
- closed: each session's turns one after the other, the next one once the last token of the previous one has arrived,
  plus its tool time; its prompt is the previous prompt, the ids the engine returned and P new ones;
- open: the same sessions and arrivals, every turn at the session's arrival plus its original offset in the trace
  (recorded_times.py), whatever became of the previous one; its prompt holds the previous output's ids if they have all
  arrived, else as many ids drawn in advance;
- poisson: the closed run's requests, each on its own, in the order and as many as the closed run issued them in its
  warm-up, its window and its drain, at times drawn uniformly in each (a Poisson process, given its count). Each asks
  its prefill server for what its closed turn did: a mock prefix of the cache hit that turn found, then as many tokens
  as it computed (the previous output with the new ones), the same output length, on the same pair. Only the timing differs.
The replay goes on after the window until every measured turn has ended, at most drain_s; then every request is aborted.

A campaign resumes: its finished runs are skipped, those of a part_of campaign (plan.py) included, unless e4.yaml or the pilot
changed what they are, which fails (check_finished).

Results, <results-dir>/<campaign>/ (E3's layout; a part_of campaign's are in the directory of the one it is part of): e4.yaml, engine.yaml, checkout.txt, plan.json, steps.jsonl,
failures.jsonl, pilot.json (a search), and per cluster start <cluster>-<attempt>/:
- <P|D><i>/: the server's server_command.json, server.log, readback.json and plugin_logs/ (steplog, mock_prefix, and on
  a prefill server pd_log);
- records.jsonl: engine (the cluster, its servers and KV pools), link, probe, warmup, and per run: run (the RunSpec, its
  times on the host's monotonic clock, as the plugins', and E3's metrics);
- turns/<run>.jsonl.gz: one line per turn, in issue order: E3's fields, and mode, prefill, decode, decode_rank (its
  pair), room, previous_output_tokens, expected_hit (its previous prompt, what its prefill server can hold),
  previous_done (open: whether the previous turn had ended); for poisson, from_session and from_turn (the closed turn).
  cached_hit is the prefill server's. new_tokens is P; the tokens computed are prompt_tokens - cached_hit.
"""
import argparse
import asyncio
import contextlib
import json
import random
import shutil
import signal
import statistics
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import yaml

from agentic_prefill.e2 import run as e2_run
from agentic_prefill.e3 import metrics as e3_metrics
from agentic_prefill.e3 import run as e3_run
from agentic_prefill.e3 import sessions as e3_sessions
from agentic_prefill.e3.summarize import read_turns
from agentic_prefill.e4 import plan as e4_plan
from agentic_prefill.e4 import recorded_times
from client import engine
from client import requests as client_requests
from client.replay import client_session

DEFAULT_RESULTS_DIR = Path("/workspace/results/e4")
RECORDS_FILE, TURNS_SUBDIR, NS = e3_run.RECORDS_FILE, e3_run.TURNS_SUBDIR, e3_run.NS
OUTPUT_KIND = 4                      # e3/sessions.py's token-id keys go up to 3
FILLER_RANGE = (10_000, 100_000)     # the poisson contexts' ids: five digits each, so that they can be cut as text
FILLER_ITEM_BYTES = len(b"12345, ")
LINK_PROBES = 2                      # per pair; the first opens the peer's memory


@dataclass
class Launcher:
    """How the driver starts, waits for, reads back and stops a server: SGLang's by default, a fake one in the tests."""
    start: Callable[[e4_plan.ServerSpec, dict, dict, Path, dict], e2_run.EngineHandle]
    wait_ready: Callable[[e2_run.EngineHandle, dict], None]
    readback: Callable[[e2_run.EngineHandle, dict, dict, dict, e4_plan.ServerSpec], dict]
    check_model: Callable[[str], None]


@dataclass
class ClusterState:
    """What the runs of one cluster start share. The names e3/run.py's warm_prefix reads are E3's."""
    handles: dict[str, e2_run.EngineHandle]   # by server label
    spec: e4_plan.EngineSpec
    config: dict
    engine_config: dict                       # any server's: the token id range, the timeouts
    cluster_dir: Path
    pool: list
    call_s: dict
    http: dict = field(default_factory=dict)  # by server label, its client session
    run_counter: int = 0
    room: int = 0
    shared_json: dict = field(default_factory=dict)
    filler: bytes = b""
    t_dec_s: float | None = None

    @property
    def token_id_range(self) -> tuple[int, int]:
        return tuple(self.engine_config["random_token_id_range"])

    @property
    def urls(self) -> list[str]:
        return [handle.server_url for handle in self.handles.values()]


@dataclass
class Replay:
    """The records of one session of a run (one request of a poisson run)."""
    records: list[dict] = field(default_factory=list)


# ----------------------------------------------------------------------------------------------- one turn


def turn_body(record: dict, spec: e4_plan.EngineSpec, ids: bytes, prefix_tokens: int, role: str) -> bytes:
    """The /generate body of a turn for one server of its pair. ids: the prompt, as JSON items. The decode server gets no
    mock prefix: all its KV comes from the prefill server."""
    prefill, decode = spec.prefill[record["prefill"]], spec.decode[record["decode"]]
    is_decode = role == "decode"
    rank = record["decode_rank"] if is_decode and decode.attn_dp_size > 1 else None
    body = client_requests.generate_request_body(record["rid"], [], 0 if is_decode else prefix_tokens,
                                                 record["output_tokens"], stream=is_decode, routed_dp_rank=rank)
    pair = {"bootstrap_host": "127.0.0.1", "bootstrap_port": prefill.bootstrap_port, "bootstrap_room": record["room"],
            "disagg_prefill_dp_rank": 0}
    assert body.count(e3_run.INPUT_PLACEHOLDER) == 1 and body.startswith(b"{"), body[:200]
    return b"{" + json.dumps(pair)[1:-1].encode() + b", " + body[1:].replace(
        e3_run.INPUT_PLACEHOLDER, b'"input_ids": [' + ids + b"]")


async def post_prefill(session, body: bytes, record: dict) -> None:
    """The turn on its prefill server, which answers once its KV has been sent."""
    async with session.post("/generate", data=body) as response:
        response.raise_for_status()
        answer = await response.json()
    assert "error" not in answer, (record["rid"], answer)
    record["cached_hit"] = answer["meta_info"].get("cached_tokens")
    record["prompt_tokens"] = answer["meta_info"].get("prompt_tokens")
    record["prefill_finish_reason"] = (answer["meta_info"].get("finish_reason") or {}).get("type")


async def stream_decode(session, body: bytes, record: dict, send_ns: int) -> tuple[list[int], dict]:
    """The turn on its decode server: its tokens' arrivals into the record; returns its ids and last meta_info."""
    output_ids, meta_info = [], {}
    async with session.post("/generate", data=body) as response:
        response.raise_for_status()
        async for line in response.content:
            arrival_ns = time.monotonic_ns()
            if not line.startswith(b"data: "):
                continue
            payload = line.removeprefix(b"data: ").strip()
            if payload == b"[DONE]":
                break
            event = json.loads(payload)
            assert "error" not in event, (record["rid"], event)
            record["token_us"] += [(arrival_ns - send_ns) // 1000] * len(event["output_ids"])
            output_ids += event["output_ids"]
            meta_info = event["meta_info"]
    return output_ids, meta_info


async def send_turn(state: ClusterState, record: dict, ids: bytes, prefix_tokens: int, start_ns: int) -> list[int]:
    """Send a turn to both servers of its pair and fill its record; returns its output ids. Fails if either fails, the
    other's request then closed."""
    state.room += 1
    record["room"] = state.room
    prefill_body = turn_body(record, state.spec, ids, prefix_tokens, "prefill")
    decode_body = turn_body(record, state.spec, ids, prefix_tokens, "decode")
    send_ns = time.monotonic_ns()
    record["issue_us"], record["status"] = (send_ns - start_ns) // 1000, "cancelled"   # until both have ended
    halves = [asyncio.create_task(post_prefill(state.http[f"P{record['prefill']}"], prefill_body, record)),
              asyncio.create_task(stream_decode(state.http[f"D{record['decode']}"], decode_body, record, send_ns))]
    try:
        _, (output_ids, meta_info) = await asyncio.gather(*halves)
    finally:
        for half in halves:
            half.cancel()
        await asyncio.gather(*halves, return_exceptions=True)
    record["end_us"] = (time.monotonic_ns() - start_ns) // 1000
    record["finish_reason"] = (meta_info.get("finish_reason") or {}).get("type")
    record["status"] = ("completed" if record["finish_reason"] == "length" and len(output_ids) == record["output_tokens"]
                        else "aborted")
    record["dp_rank"], record["retractions"] = meta_info.get("dp_rank"), meta_info.get("num_retractions")
    return output_ids


def new_record(rid: str, pair: tuple[int, int, int], mode: str, **fields) -> dict:
    """A turn's record, its outcome still open (module docstring)."""
    prefill, decode, decode_rank = pair
    return {"rid": rid, "mode": mode, "prefill": prefill, "decode": decode, "decode_rank": decode_rank, "room": None,
            **fields, "issue_us": None, "token_us": [], "end_us": None, "status": "cancelled", "finish_reason": None,
            "cached_hit": None, "prompt_tokens": None, "prefill_finish_reason": None, "dp_rank": None,
            "retractions": None, "queue_time_s": None}


# ----------------------------------------------------------------------------------------------- the three replays


def phase_at(clock: e3_run.RunClock, now_ns: int) -> str:
    return "warmup" if now_ns < clock.warmup_end_ns else "measured" if now_ns < clock.measured_end_ns else "tail"


async def replay_session(state: ClusterState, replay: Replay, scheduled, context: bytes, clock: e3_run.RunClock,
                         run_tag: str, seed: int, mode: str) -> None:
    """One session's turns, closed or open loop (module docstring), until its last, the run's stop or, closed, a turn that
    did not complete."""
    session, warm_tokens = scheduled.session, state.config["workload"]["warm_prefix_tokens"]
    open_loop = mode == "open"
    offsets = recorded_times.issue_offsets_s(session, state.call_s, state.config["open_loop"]["max_call_s"],
                                             state.config["open_loop"]["unknown_call_s"]) if open_loop else None
    context_tokens, sent, previous = warm_tokens, [], None   # previous: the last turn's (Turn, record, task)
    try:
        for index, turn in enumerate(session.turns):
            if index == 0 or open_loop:
                due_ns = clock.start_ns + round((scheduled.arrival_s + (offsets[index] if open_loop else 0.0)) * NS)
            else:
                due_ns = clock.start_ns + previous[1]["end_us"] * 1000 + round(previous[0].idle_s * NS)
            await e3_run.sleep_until(due_ns)
            if clock.stopping:
                return
            previous_done = None
            if previous is not None:
                previous_turn, previous_record, previous_task = previous
                previous_done = previous_task.done() and previous_record["status"] == "completed"
                output_ids = previous_task.result() if previous_done else e3_sessions.token_ids(
                    (OUTPUT_KIND, seed, scheduled.position, index - 1), previous_turn.output_tokens, state.token_id_range)
                context += b", " + e3_run.ids_json(output_ids)
                context_tokens += previous_turn.output_tokens
            new_ids = e3_sessions.turn_ids(seed, scheduled.position, index, turn.new_tokens, state.token_id_range)
            previous_output = previous[0].output_tokens if previous else 0
            record = new_record(
                f"{run_tag}-s{scheduled.position:05d}-t{index:04d}", state.spec.pair(scheduled.position), mode,
                session=scheduled.position, turn=index, pool_index=session.pool_index, source=session.source,
                src_session=session.src_session, episode=session.episode, segment=session.segment, src_row=turn.src_row,
                arrival_s=scheduled.arrival_s, new_tokens=turn.new_tokens, cached_tokens=turn.cached_tokens,
                context_tokens=context_tokens, output_tokens=turn.output_tokens, idle_s=turn.idle_s,
                raw_new_tokens=turn.raw_new_tokens, previous_output_tokens=previous_output,
                expected_hit=context_tokens - previous_output, previous_done=previous_done,
                phase=phase_at(clock, time.monotonic_ns()))
            replay.records.append(record)
            context += b", " + e3_run.ids_json(new_ids)
            context_tokens += turn.new_tokens
            task = asyncio.create_task(send_turn(state, record, context, warm_tokens if index == 0 else 0,
                                                 clock.start_ns))
            sent.append(task)
            previous = (turn, record, task)
            if open_loop:
                for earlier in sent:   # a failed one fails the run
                    if earlier.done():
                        earlier.result()
            else:
                await task
                if record["status"] != "completed":
                    return
        await asyncio.gather(*sent)
    finally:
        await e3_run.cancel_all(sent)


def poisson_requests(closed_turns: list[dict], closed_run: dict, seed: int) -> list[dict]:
    """The control's requests (module docstring): per phase of the closed run, its turns in issue order, at as many sorted
    uniform times of the phase. Each {issue_s, turn (the closed run's record), prefix_tokens, work_tokens}; a turn the closed
    run never got an answer for takes its planned sizes."""
    draws = random.Random(f"e4-poisson-{seed}-{closed_run['rate']:.6g}")
    bounds = [(closed_run[name] - closed_run["start_ns"]) / NS for name in ("warmup_end_ns", "measured_end_ns", "stop_ns")]
    requests, begin = [], 0.0
    for phase, end in zip(("warmup", "measured", "tail"), bounds):
        turns = [turn for turn in closed_turns if turn["phase"] == phase and turn["issue_us"] is not None]
        for turn, issue_s in zip(turns, sorted(draws.uniform(begin, max(begin, end)) for _ in turns)):
            known = turn["cached_hit"] is not None and turn["prompt_tokens"] is not None
            prefix = turn["cached_hit"] if known else turn["expected_hit"]
            total = turn["prompt_tokens"] if known else turn["context_tokens"] + turn["new_tokens"]
            requests.append({"issue_s": issue_s, "turn": turn, "prefix_tokens": prefix, "work_tokens": total - prefix})
        begin = end
    return requests


def filler_ids(state: ClusterState, position: int, n_tokens: int) -> bytes:
    """n_tokens ids as JSON items, the first two the request's own, the rest the same in every request: no two share a
    prefix, and none costs the client's loop an encoding of its ~60K ids."""
    low, high = FILLER_RANGE
    assert n_tokens >= 2 and position < (high - low) ** 2, (n_tokens, position)
    longest = 2 * state.config["workload"]["max_cached_tokens"]
    if len(state.filler) < longest * FILLER_ITEM_BYTES:
        ids = e3_sessions.token_ids((OUTPUT_KIND, 0), longest, FILLER_RANGE)
        state.filler = e3_run.ids_json(ids) + b", "
    own = [low + position % (high - low), low + position // (high - low)]
    assert (n_tokens - 2) * FILLER_ITEM_BYTES <= len(state.filler), n_tokens
    return (e3_run.ids_json(own) + b", " + state.filler[:(n_tokens - 2) * FILLER_ITEM_BYTES])[:-2]


async def replay_request(state: ClusterState, replay: Replay, position: int, request: dict, clock: e3_run.RunClock,
                         run_tag: str) -> None:
    """One request of the poisson control."""
    await e3_run.sleep_until(clock.start_ns + round(request["issue_s"] * NS))
    if clock.stopping:
        return
    turn, prefix, work = request["turn"], request["prefix_tokens"], request["work_tokens"]
    record = new_record(
        f"{run_tag}-s{position:05d}-t0000", (turn["prefill"], turn["decode"], turn["decode_rank"]), "poisson",
        session=position, turn=0, from_session=turn["session"], from_turn=turn["turn"], source=turn["source"],
        src_row=turn["src_row"], arrival_s=request["issue_s"], new_tokens=turn["new_tokens"], cached_tokens=prefix,
        context_tokens=prefix, output_tokens=turn["output_tokens"], idle_s=0.0, previous_output_tokens=0,
        expected_hit=prefix, previous_done=None, phase=turn["phase"])   # its time was drawn in that phase
    replay.records.append(record)
    await send_turn(state, record, filler_ids(state, position, prefix + work), prefix, clock.start_ns)


def finished_run(campaign_dir: Path, engine_name: str, name: str) -> tuple[Path, dict]:
    """A finished run's cluster directory (beside steps.jsonl if the results were moved) and its run record."""
    cluster_dir = campaign_dir / Path(e3_run.finished_steps(campaign_dir)[(engine_name, name)]["engine_dir"]).name
    records = [record for record in e3_run.read_records(cluster_dir / RECORDS_FILE)
               if record["record"] == "run" and record["name"] == name]
    return cluster_dir, records[-1]


def closed_partner(campaign_dir: Path, run: e4_plan.RunSpec) -> tuple[list[dict], dict]:
    """The finished closed run a poisson run is made from: its turns and its run record."""
    cluster_dir, record = finished_run(campaign_dir, run.engine, run.closed_name)
    return read_turns(cluster_dir / TURNS_SUBDIR / f"{run.closed_name}.jsonl.gz"), record


async def replay_run(state: ClusterState, mode: str, seed: int, rate: float, warmup_s: float, measured_s: float,
                     drain_s: float, closed: tuple[list[dict], dict] | None) -> tuple[list[Replay], e3_run.RunClock, int]:
    """Replay a run (module docstring); returns its records, its clock and its stop time. Fails on a failed turn."""
    pacing = state.config["pacing"]
    state.run_counter += 1
    run_tag = f"e4r{state.run_counter:03d}"
    if mode == "poisson":
        requests = poisson_requests(*closed, seed)
        filler_ids(state, 0, 2)   # built before the clock starts
        replays = [Replay() for _ in requests]
    else:
        drawn = e3_sessions.draw(state.pool, seed, rate, warmup_s + measured_s + drain_s, 1)
        contexts = [e3_run.warm_prefix(state, seed, scheduled) for scheduled in drawn]
        replays = [Replay() for _ in drawn]
    start_ns = time.monotonic_ns() + round(pacing["start_lead_s"] * NS)
    clock = e3_run.RunClock(start_ns, start_ns + round(warmup_s * NS), start_ns + round((warmup_s + measured_s) * NS), False)
    if mode == "poisson":
        tasks = [asyncio.create_task(replay_request(state, replay, position, request, clock, run_tag))
                 for position, (replay, request) in enumerate(zip(replays, requests))]
    else:
        tasks = [asyncio.create_task(replay_session(state, replay, scheduled, context, clock, run_tag, seed, mode))
                 for replay, scheduled, context in zip(replays, drawn, contexts)]
    deadline_ns = clock.measured_end_ns + round(drain_s * NS)

    def failures() -> list[BaseException]:
        return [task.exception() for task in tasks if task.done() and not task.cancelled() and task.exception()]

    try:
        while time.monotonic_ns() < clock.measured_end_ns and not failures():
            await asyncio.sleep(pacing["poll_s"])
        while time.monotonic_ns() < deadline_ns and not failures() and any(
                record["phase"] == "measured" and record["end_us"] is None
                for replay in replays for record in replay.records):
            await asyncio.sleep(pacing["poll_s"])
    finally:
        clock.stopping = True
        stop_ns = time.monotonic_ns()
        errors = failures() + await e3_run.cancel_all(tasks)
        await asyncio.gather(*(asyncio.to_thread(engine.abort_all_requests, url) for url in state.urls))
    if errors:
        raise errors[0]
    return replays, clock, stop_ns


# ----------------------------------------------------------------------------------------------- probes and runs


async def flush(state: ClusterState) -> None:
    await asyncio.gather(*(asyncio.to_thread(engine.flush_cache, url, state.engine_config["flush_timeout_s"])
                           for url in state.urls))


async def send_probe(state: ClusterState, pair: tuple[int, int, int], tokens: int, output_tokens: int) -> dict:
    """One request alone: a mock prefix of all its tokens but one."""
    state.run_counter += 1
    ids = e3_sessions.private_prefix_ids(e3_run.PROBE_SEED, state.run_counter, tokens, state.token_id_range)
    record = new_record(f"e4probe{state.run_counter:03d}", pair, "probe", output_tokens=output_tokens)
    await asyncio.wait_for(send_turn(state, record, e3_run.ids_json(ids), tokens - 1, time.monotonic_ns()),
                           state.config["pacing"]["engine_wait_timeout_s"])
    assert record["status"] == "completed", ("a probe did not complete", record)
    return record


async def sent_record(state: ClusterState, record: dict) -> dict:
    """The prefill server's done record of a request (ivsg.pd_log), once written."""
    path = state.cluster_dir / f"P{record['prefill']}" / engine.PLUGIN_LOGS_SUBDIR / "pd_log" / "rank0.jsonl"
    for _ in range(100):
        for line in reversed(path.read_text().splitlines() if path.exists() else []):
            if record["rid"] in line and (entry := json.loads(line))["record"] == "done":
                return entry
        await asyncio.sleep(0.1)
    raise AssertionError(f"{path} has no done record of {record['rid']}: is the ivsg plugin's pd_log hooked?")


async def link_probe(state: ClusterState, records_path: Path) -> None:
    """The link probe (module docstring); appends its records; fails below engine.min_link_gb_s."""
    tokens, slow = state.config["pacing"]["link_probe_tokens"], []
    for prefill in state.spec.prefill:
        for decode in state.spec.decode:
            await flush(state)
            sent = [await sent_record(state, await send_probe(state, (prefill.index, decode.index, 0), tokens, 2))
                    for _ in range(LINK_PROBES)]
            best = max(sent, key=lambda entry: entry["transfer_gb_s_rank"])
            rate = best["transfer_gb_s_rank"]
            e3_run.append_records(records_path, [{
                "record": "link", "prefill": prefill.label, "decode": decode.label, "tokens": tokens,
                "gb_s_rank": rate, "mb_rank": best["transfer_mb_rank"], "attn_tp_size": best["attn_tp_size"],
                "rates": [entry["transfer_gb_s_rank"] for entry in sent]}])
            e2_run.log(f"  {state.spec.name}: KV {prefill.label} -> {decode.label}: {rate:.1f} GiB/s per GPU "
                       f"({best['transfer_mb_rank'] / 1024:.2f} GiB each, one forward included)")
            if rate < state.config["engine"]["min_link_gb_s"]:
                slow.append(f"{prefill.label} -> {decode.label} at {rate:.2f}")
    assert not slow, (f"KV transfers below {state.config['engine']['min_link_gb_s']} GiB/s per GPU (e4.yaml engine."
                      f"min_link_gb_s): {slow}. They do not go over NVLink: see the servers' logs for Mooncake's transport")


async def probe(state: ClusterState, records_path: Path) -> float:
    """The T_dec probe through the first pair; appends its record; returns T_dec in seconds."""
    pacing = state.config["pacing"]
    await flush(state)
    record = await send_probe(state, (0, 0, 0), pacing["probe_context_tokens"], pacing["probe_output_tokens"])
    gaps = e3_metrics.turn_gaps_s(record)[pacing["probe_skip_tokens"]:]
    t_dec_s = statistics.median(gaps)
    e3_run.append_records(records_path, [{"record": "probe", "t_dec_s": t_dec_s,
                                          "gap_p99_s": e3_metrics.percentile(gaps, 99),
                                          "context_tokens": pacing["probe_context_tokens"],
                                          "output_tokens": pacing["probe_output_tokens"],
                                          "cached_hit": record["cached_hit"]}])
    return t_dec_s


async def engine_warmup(state: ClusterState, rate: float, records_path: Path) -> None:
    seconds = state.config["pacing"]["engine_warmup_s"]
    if seconds <= 0:
        return
    await flush(state)
    replays, _, _ = await replay_run(state, "closed", e3_run.ENGINE_WARMUP_SEED, rate, seconds, 0.0, 0.0, None)
    e3_run.append_records(records_path, [{"record": "warmup", "rate": rate, "seconds": seconds, "sessions": len(replays),
                                          "turns": sum(len(replay.records) for replay in replays)}])


def hit_share(turns: list[dict]) -> float | None:
    """The share of turns after a session's first whose previous prompt was found on their prefill server (the rest of their
    context is the previous output, which only the decode server computed); of the open loop, those whose previous turn had
    ended. None without such a turn."""
    later = [turn for turn in turns if turn["turn"] > 0 and turn["cached_hit"] is not None and turn["previous_done"]]
    return (sum(turn["cached_hit"] >= turn["expected_hit"] - 1 - e3_metrics.PAGE_SLACK_TOKENS for turn in later)
            / len(later)) if later else None


async def run_one(state: ClusterState, run: e4_plan.RunSpec, t_dec_s: float, campaign_dir: Path,
                  records_path: Path) -> dict:
    """One run (module docstring): writes its turns, appends its run record; returns it."""
    closed = closed_partner(campaign_dir, run) if run.mode == "poisson" else None
    await flush(state)
    begin_ns = time.monotonic_ns()
    replays, clock, stop_ns = await replay_run(state, run.mode, run.seed, run.rate, run.warmup_s, run.measured_s,
                                               run.drain_s, closed)
    turns = e3_run.write_turns(records_path.parent / TURNS_SUBDIR / f"{run.name}.jsonl.gz", replays)
    share, minimum = hit_share(turns), state.config["checks"].get("min_hit_share")
    if minimum is not None and run.mode != "poisson":
        assert share is not None and share >= minimum, (
            run.name, f"{share} of the turns after a session's first found their previous prompt cached", f"< {minimum}")
    summary = e3_metrics.run_metrics(turns, asdict(run), state.config["analysis"]["targets"], t_dec_s)
    summary["hit_share"] = share
    run_record = {"record": "run", **asdict(run), "t_dec_s": t_dec_s, "engine_t_dec_s": state.t_dec_s,
                  "sessions": len(replays), "turns": len(turns), "start_ns": clock.start_ns,
                  "warmup_end_ns": clock.warmup_end_ns, "measured_end_ns": clock.measured_end_ns, "stop_ns": stop_ns,
                  "begin_ns": begin_ns, "end_ns": time.monotonic_ns(), "metrics": summary}
    e3_run.append_records(records_path, [run_record])
    return run_record


def describe_run(record: dict) -> str:
    result = record["metrics"]

    def number(value, scale=1.0):
        return "-" if value is None else f"{value * scale:.3g}"

    return (f"λ {record['rate']:.4g}/s {record['mode']}: {result['turns']} measured turns, {result['censored']} censored; "
            f"attainment {number(next(iter(result['attainment'].values())))}; TTFT p50 {number(result['ttft_s']['p50'])} "
            f"p90 {number(result['ttft_p90_s'])} s, TBT p99 {number(result['gap_p99_s'], 1e3)} ms; hit "
            f"{number(result['hit_share'])}; {result['output_tokens_per_s']:.0f} output tokens/s")


# ----------------------------------------------------------------------------------------------- the cluster


def server_configs(config: dict, cluster: e4_plan.EngineSpec, server: e4_plan.ServerSpec, node: dict) -> tuple[dict, dict]:
    """e2/run.py engine_configs for one server: its own URL, its share of the running requests, and the transfer's SGLANG_*
    environment, which the readback then checks."""
    limits = {**config["engine"]["server_flags"], "max_running_requests":
              config["engine"]["max_running_requests_per_replica"] * server.attn_dp_size}
    engine_config, platform_config = e2_run.engine_configs(
        {**config, "engine": {**config["engine"], "server_flags": limits}}, server, node)
    engine_config["server_url"] = server.server_url
    engine_config["server_env"] = {**engine_config["server_env"], **config["transfer"]["server_env"],
                                   **(config["transfer"]["unequal_tp_server_env"] if cluster.unequal_tp else {})}
    return engine_config, platform_config


def start_sglang(server: e4_plan.ServerSpec, engine_config: dict, platform_config: dict, run_dir: Path,
                 process_env: dict) -> e2_run.EngineHandle:
    """The server's process, not waited for (wait_ready)."""
    command, environment = engine.build_server_command(engine_config, platform_config, server.name, run_dir)
    (run_dir / "server_command.json").write_text(json.dumps(command))
    process = engine.start_server(command, {**environment, **process_env}, run_dir / "server.log")
    return e2_run.EngineHandle(engine_config["server_url"], run_dir, lambda: engine.stop_server(
        process, engine_config["stop_timeout_s"], engine_config["server_poll_s"]), process)


def wait_ready_sglang(handle: e2_run.EngineHandle, engine_config: dict) -> None:
    engine.wait_until_ready(handle.server_url, handle.process, engine_config["ready_timeout_s"],
                            engine_config["server_poll_s"], handle.run_dir / "server.log",
                            engine_config["ready_idle_timeout_s"])


def readback_sglang(handle: e2_run.EngineHandle, engine_config: dict, platform_config: dict, config: dict,
                    server: e4_plan.ServerSpec) -> dict:
    """e3/run.py readback_sglang's checks on one server. Writes readback.json; fails on a failure."""
    from client import preflight
    server_info = engine.read_server_info(handle.server_url)
    command = json.loads((handle.run_dir / "server_command.json").read_text())
    server_log = (handle.run_dir / "server.log").read_text(errors="replace")
    failures = preflight.check_readback(server_info, command, server_log, engine_config, platform_config, False)
    warnings = [] if config["engine"]["require_tuned_moe"] else [text for text in failures if "tuned config" in text]
    failures = [failure for failure in failures if failure not in warnings]
    capacities = [state["memory_usage"]["token_capacity"] for state in server_info["internal_states"]]
    need = config["engine"]["min_kv_tokens_per_replica"]
    failures += [f"rank {rank}: KV pool {capacity:,} tokens < {need:,} (engine.min_kv_tokens_per_replica) at "
                 f"mem_fraction_static {server_info.get('mem_fraction_static')}: raise e4.yaml "
                 f"engine.mem_fraction_static_by_engine {server.name}"
                 for rank, capacity in enumerate(capacities) if capacity < need]
    report = {"failures": failures, "warnings": warnings, "kv_capacity_tokens": capacities, "server_info": server_info}
    (handle.run_dir / "readback.json").write_text(json.dumps(report, indent=1, default=str))
    for warning in warnings:
        print(f"    {server.label}: warning: {warning}", flush=True)
    assert not failures, (server.name, failures)
    return report


SGLANG = Launcher(start_sglang, wait_ready_sglang, readback_sglang, e2_run.check_full_attention_model)


def stop_servers(handles: dict[str, e2_run.EngineHandle]) -> None:
    """Stop every server, together; an error of one does not keep the others running."""
    with ThreadPoolExecutor(max(1, len(handles))) as stopping:
        outcomes = [stopping.submit(handle.stop) for handle in handles.values()]
    for outcome in outcomes:
        outcome.result()


@contextlib.contextmanager
def running_cluster(cluster: e4_plan.EngineSpec, config: dict, node: dict, cluster_dir: Path, launcher: Launcher):
    """The cluster's servers, started together and ready: yields (handles, engine configs, platform config) by server
    label; stops them all on leaving, also when one fails to start."""
    handles, configs, platform_config = {}, {}, None
    try:
        for server in cluster.servers:
            run_dir = cluster_dir / server.label
            (run_dir / engine.PLUGIN_LOGS_SUBDIR).mkdir(parents=True)
            configs[server.label], platform_config = server_configs(config, cluster, server, node)
            handles[server.label] = launcher.start(server, configs[server.label], platform_config, run_dir,
                                                   config["transfer"]["process_env"])
        for label, handle in handles.items():
            launcher.wait_ready(handle, configs[label])
        yield handles, configs, platform_config
    finally:
        stop_servers(handles)


# ----------------------------------------------------------------------------------------------- the campaign


def next_runs(campaign_plan: e4_plan.Plan, spec: e4_plan.EngineSpec, campaign_dir: Path,
              failed_attempts: dict[str, int], max_attempts: int) -> list[e4_plan.RunSpec]:
    """The cluster's runs left, with attempts left; for a search, its next λ. A poisson run whose closed run has not
    finished is not one of them: it comes after it, or is never run if that one fails for good."""
    if campaign_plan.is_search:
        state = e3_metrics.search_state(e3_run.search_history(campaign_dir, spec.name), campaign_plan.loads["search"],
                                        campaign_plan.config["analysis"]["attainment"])
        if state["next"] is None:
            return []
        runs = [e4_plan.make_run(campaign_plan.config, spec, campaign_plan.config["grid"]["seeds"][0], state["next"],
                                 None, "closed")]
    else:
        runs = campaign_plan.runs[spec.name]
    finished = e3_run.finished_steps(campaign_dir)
    return [run for run in runs if (spec.name, run.name) not in finished
            and failed_attempts.get(run.name, 0) < max_attempts
            and (run.mode != "poisson" or (spec.name, run.closed_name) in finished)]


async def run_cluster_runs(state: ClusterState, campaign_plan: e4_plan.Plan, campaign_dir: Path,
                           failed_attempts: dict[str, int], t_dec_s: float | None) -> dict | None:
    """The cluster's probes, warm-up and runs, until one fails or none is left. Returns None, or the failure: {status,
    run, traceback}, its attempt counted in failed_attempts."""
    records_path = state.cluster_dir / RECORDS_FILE
    max_attempts = campaign_plan.config["pacing"]["run_attempts"]
    async with contextlib.AsyncExitStack() as sessions:
        for label, handle in state.handles.items():
            state.http[label] = await sessions.enter_async_context(client_session(handle.server_url))
        try:
            await link_probe(state, records_path)
            state.t_dec_s = await probe(state, records_path)
            e2_run.log(f"  {state.spec.name}: T_dec {state.t_dec_s * 1e3:.2f} ms (probe)")
            await engine_warmup(state, e4_plan.lowest_rate(campaign_plan), records_path)
        except Exception:   # noqa: BLE001: the cluster is restarted for its runs
            for run in next_runs(campaign_plan, state.spec, campaign_dir, failed_attempts, max_attempts):
                failed_attempts[run.name] = failed_attempts.get(run.name, 0) + 1
            return {"status": "failed", "run": "probes or warm-up", "traceback": traceback.format_exc()}
        while runs := next_runs(campaign_plan, state.spec, campaign_dir, failed_attempts, max_attempts):
            run = runs[0]
            e2_run.log(f"  {state.spec.name} {run.name}")
            step = {"engine": state.spec.name, "run": run.name, "engine_dir": str(state.cluster_dir), "rate": run.rate,
                    "seed": run.seed, "mode": run.mode}
            try:
                record = await run_one(state, run, t_dec_s or state.t_dec_s, campaign_dir, records_path)
            except Exception:   # noqa: BLE001: recorded, then the cluster is restarted
                failed_attempts[run.name] = failed_attempts.get(run.name, 0) + 1
                e2_run.append_line(campaign_dir / "steps.jsonl", {**step, "status": "failed", "time": time.time()})
                return {"status": "failed", "run": run.name, "traceback": traceback.format_exc()}
            e2_run.append_line(campaign_dir / "steps.jsonl", {
                **step, "status": "finished", "attainment": next(iter(record["metrics"]["attainment"].values())),
                "time": time.time()})
            e2_run.log(f"    {describe_run(record)}")
    return None


def run_cluster(campaign_plan: e4_plan.Plan, spec: e4_plan.EngineSpec, campaign_dir: Path, cluster_dir: Path, node: dict,
                launcher: Launcher, pool: list, call_s: dict, failed_attempts: dict[str, int],
                t_dec_s: float | None) -> dict | None:
    """One start of a cluster, read back and run; returns its failure, if any."""
    config, stage = campaign_plan.config, "start_failed"
    try:
        with running_cluster(spec, config, node, cluster_dir, launcher) as (handles, configs, platform_config):
            stage = "readback_failed"
            capacities = {}
            for server in spec.servers:
                report = launcher.readback(handles[server.label], configs[server.label], platform_config, config, server)
                capacities[server.label] = report["kv_capacity_tokens"]
            e3_run.append_records(cluster_dir / RECORDS_FILE, [{"record": "engine", **asdict(spec),
                                                                "kv_capacity_tokens": capacities}])
            e2_run.log("  KV pools: " + "; ".join(f"{label} {', '.join(f'{tokens:,}' for tokens in pools)}"
                                                  for label, pools in capacities.items()) + " tokens per replica")
            state = ClusterState(handles, spec, config, configs[spec.servers[0].label], cluster_dir, pool, call_s)
            stage = "cluster_failed"
            return asyncio.run(run_cluster_runs(state, campaign_plan, campaign_dir, failed_attempts, t_dec_s))
    except Exception:   # noqa: BLE001: recorded by the caller, which skips the cluster's runs
        return {"status": stage, "run": None, "traceback": traceback.format_exc()}


def check_finished(campaign_plan: e4_plan.Plan, campaign_dir: Path) -> set[tuple[str, str]]:
    """The campaign's finished (cluster, run)s, which it skips. Fails if one is not the run now planned under its name
    (another λ after a new pilot, other durations) or the workload changed: the results would mix two experiments."""
    plan_path, advice = campaign_dir / "plan.json", f"move {campaign_dir} away, or restore e4.yaml and pilot.json"
    finished = set(e3_run.finished_steps(campaign_dir)) if (campaign_dir / "steps.jsonl").exists() else set()
    if not finished:
        return finished
    assert json.loads(plan_path.read_text())["workload"] == campaign_plan.config["workload"], (
        f"e4.yaml's workload is not the one {campaign_dir} was measured with: {advice}")
    planned = {(name, run.name): run for name, runs in campaign_plan.runs.items() for run in runs}
    for key in finished & set(planned):
        _, record = finished_run(campaign_dir, *key)
        changed = [f"{name} {record[name]} measured, {value} planned" for name, value in asdict(planned[key]).items()
                   if record[name] != value]
        assert not changed, f"{' '.join(key)} is finished in {campaign_dir} with {'; '.join(changed)}: {advice}"
    return finished & set(planned)


def describe_resume(campaign_plan: e4_plan.Plan, finished: set[tuple[str, str]], campaign_dir: Path) -> str:
    """What is finished already and the estimate of the rest; empty if nothing is."""
    if not finished:
        return ""
    left = e4_plan.runs_left(campaign_plan, finished)
    n_left = sum(len(runs) for runs in left.runs.values())
    return (f"finished already in {campaign_dir}, skipped: {len(finished)} of {len(finished) + n_left} runs; left: {n_left} "
            f"runs, {sum(e4_plan.estimate_s(left).values()) / 3600:.1f} h (estimate)")


def write_plan(campaign_plan: e4_plan.Plan, campaign_dir: Path, pilot: dict | None) -> None:
    """plan.json, which summarize.py lists the missing runs from. A part_of campaign run after the one it is part of
    leaves that one's runs in it."""
    path, config = campaign_dir / "plan.json", campaign_plan.config
    data = {"engines": [asdict(spec) for spec in campaign_plan.engines],
            "runs": {name: [asdict(run) for run in runs] for name, runs in campaign_plan.runs.items()},
            "loads": campaign_plan.loads, "pilot": pilot, "analysis": config["analysis"], "workload": config["workload"]}
    if campaign_dir.name != campaign_plan.campaign and path.exists():
        previous = json.loads(path.read_text())
        if all(run["name"] in {other["name"] for other in previous["runs"].get(name, [])}
               for name, runs in data["runs"].items() for run in runs):
            data |= {"engines": previous["engines"], "runs": previous["runs"]}
    path.write_text(json.dumps(data, indent=1))


def run_campaign(campaign: str, config_path: Path, results_dir: Path, launcher: Launcher = SGLANG,
                 node: dict | None = None) -> dict:
    """Every cluster of the campaign with runs left (module docstring), restarted after a failed run while a run has
    attempts left; one that fails to start or to read back is skipped. Returns {finished, not_finished}."""
    from agentic_prefill.zgrid.run import server_error_lines
    campaign_plan, pilot = e4_plan.plan(e4_plan.read_config(config_path), campaign), None
    if campaign_plan.from_pilot:
        pilot = e4_plan.read_pilot(results_dir / "pilot" / e4_plan.PILOT_FILE)
        assert pilot is not None, f"{results_dir / 'pilot' / e4_plan.PILOT_FILE} not found: run the pilot first"
        e4_plan.resolve_rates(campaign_plan, pilot)
    config = campaign_plan.config
    node = node or yaml.safe_load(e2_run.NODE_CONFIG.read_text())
    campaign_dir = results_dir / e4_plan.results_name(config, campaign)
    campaign_dir.mkdir(parents=True, exist_ok=True)
    skipped = check_finished(campaign_plan, campaign_dir)
    shutil.copyfile(config_path, campaign_dir / "e4.yaml")
    shutil.copyfile(e2_run.REPOSITORY / "configs" / "engine.yaml", campaign_dir / "engine.yaml")
    (campaign_dir / "checkout.txt").write_text(e2_run.checkout_commit() + "\n")
    write_plan(campaign_plan, campaign_dir, pilot)
    print(e4_plan.describe(campaign_plan, pilot), flush=True)
    print(describe_resume(campaign_plan, skipped, campaign_dir), flush=True)
    pool = e3_sessions.load_pool(config["workload"])
    call_s = recorded_times.load(e4_plan.REPOSITORY / config["open_loop"]["call_times_file"], config["workload"])
    max_attempts, checked_model = config["pacing"]["run_attempts"], False
    for spec in campaign_plan.engines:
        failed_attempts: dict[str, int] = {}
        while next_runs(campaign_plan, spec, campaign_dir, failed_attempts, max_attempts):
            if not checked_model:
                launcher.check_model(config["model_path"])
                checked_model = True
            attempt = len(e3_run.engine_dirs(campaign_dir, spec.name)) + 1
            cluster_dir = campaign_dir / f"{spec.name}-{attempt}"
            cluster_dir.mkdir()
            e2_run.log(f"cluster {spec.name} (attempt {attempt}): {', '.join(server.label for server in spec.servers)}")
            failure = run_cluster(campaign_plan, spec, campaign_dir, cluster_dir, node, launcher, pool, call_s,
                                  failed_attempts, pilot["t_dec_s"] if pilot else None)
            if failure:
                server_log = [f"{server.label}: {line}" for server in spec.servers
                              if (cluster_dir / server.label / "server.log").exists()
                              for line in server_error_lines(cluster_dir / server.label / "server.log")]
                e2_run.append_line(campaign_dir / "failures.jsonl", {
                    "engine": spec.name, "attempt": attempt, "engine_dir": str(cluster_dir), **failure,
                    "server_log": server_log, "time": time.time()})
                e2_run.log(f"FAILED {spec.name} ({failure['status']})"
                           + (f" at {failure['run']}" if failure["run"] else "")
                           + f": {failure['traceback'].strip().splitlines()[-1]}")
                for line in server_log:
                    e2_run.log(f"  server.log {line}")
                if failure["status"] != "failed":
                    e2_run.log(f"  {spec.name}: its runs skipped")
                    break
    finished = e3_run.finished_steps(campaign_dir)
    if campaign_plan.is_search:
        found = e3_run.write_pilot(campaign_plan, campaign_dir)
        e2_run.log(f"campaign {campaign}: knee {found['knee_rate']} sessions/s ({found['search_outcome']}); T_dec "
                   f"{found['t_dec_s']}; written {campaign_dir / e4_plan.PILOT_FILE}")
        return {"finished": len(finished), "not_finished": [
            f"{name} search" for name, outcome in found["search_outcome"].items() if outcome == "running"]}
    planned = [(name, run.name) for name, runs in campaign_plan.runs.items() for run in runs]
    not_finished = [f"{name} {run}" for name, run in planned if (name, run) not in finished]
    e2_run.log(f"campaign {campaign}: {len(planned) - len(not_finished)} of {len(planned)} runs finished"
               + (f"; not finished: {not_finished} (rerun the campaign to retry them)" if not_finished else ""))
    return {"finished": len(planned) - len(not_finished), "not_finished": not_finished}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("campaigns", nargs="+")
    parser.add_argument("--plan", action="store_true", help="print the plans and exit (CPU only)")
    parser.add_argument("--config", type=Path, default=e4_plan.DEFAULT_CONFIG)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--moe-config-dir", help="the tuned fused-MoE configs' directory (SGLANG_MOE_CONFIG_DIR), "
                                                 "in place of node.yaml's container path")
    parser.add_argument("--sglang-version", help="the SGLang version the readback requires, in place of "
                                                 "configs/engine.yaml's (the image's)")
    arguments = parser.parse_args()
    if arguments.plan:
        for name in arguments.campaigns:
            shown = e4_plan.plan(e4_plan.read_config(arguments.config), name)
            directory = arguments.results_dir / e4_plan.results_name(shown.config, name)
            pilot_data = e4_plan.read_pilot(arguments.results_dir / "pilot" / e4_plan.PILOT_FILE) \
                if shown.from_pilot else None
            if pilot_data is not None and pilot_data.get("knee_rate") is not None:
                e4_plan.resolve_rates(shown, pilot_data)
            else:
                pilot_data = None
            print(e4_plan.describe(shown, pilot_data))
            if pilot_data is not None or not shown.from_pilot:   # else no λ to compare the finished runs' with yet
                print(describe_resume(shown, check_finished(shown, directory), directory))
            print()
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, e2_run.raise_on_sigterm)
    node_config = yaml.safe_load(e2_run.NODE_CONFIG.read_text())
    node_config["moe_config_dir"] = arguments.moe_config_dir or node_config["moe_config_dir"]
    node_config["sglang_version"] = arguments.sglang_version
    status = 0
    for name in arguments.campaigns:
        outcome = run_campaign(name, arguments.config.resolve(), arguments.results_dir, node=node_config)
        if outcome["not_finished"]:
            status = 1
            if name == "pilot":
                e2_run.log("the pilot did not finish: the campaigns after it are not run")
                break
    raise SystemExit(status)
