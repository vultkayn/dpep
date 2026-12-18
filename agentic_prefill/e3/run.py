"""E3's driver (e3.yaml, plan.py, sessions.py): a campaign's engines in order, each started, read back, probed, warmed
up, its runs run, then stopped. In SGLang's Python, from the checkout (native/e3_run.sh passes the last two options):
    python -m agentic_prefill.e3.run <campaign> [<campaign> ...] [--plan] [--config agentic_prefill/e3/e3.yaml]
        [--results-dir /workspace/results/e3] [--moe-config-dir <dir>] [--sglang-version <version>]
        [--accept-other-build]
Several campaigns run one after the other (pilot small: the small campaign's loads come from the pilot's knee).

Per engine start, before its runs:
- the T_dec probe: one request alone on replica 0 (the others idle), a mock prefix of probe_context_tokens - 1 tokens
  and one new one, probe_output_tokens output tokens, streamed; T_dec = the median gap past its first
  probe_skip_tokens (the decode-only iteration time of one request: S_gap = gap_factor T_dec);
- the engine warm-up: engine_warmup_s of sessions (seed 10,000, other sessions than any run's) at the campaign's lowest
  λ, closed loop, not measured (JIT compiles, allocator growth); then every request aborted.
A run (one λ and one seed): the cache flushed; its sessions drawn (sessions.py draw, horizon warmup_s + measured_s +
drain_s); every body's warm prefix built before the clock starts. Each session then runs as a task of its own: its
turn 0 at its arrival, with its warm prefix as a mock prefix, pinned to its replica (routed_dp_rank), streamed, with
max_new_tokens O and ignore_eos; each next turn's prompt the previous prompt, the previous output's ids and its own P
new ids, issued (pacing.warmup_mode) on the reference schedule while that is before warmup_s (once the previous turn
has ended), else closed loop: the previous turn's last token plus its tool time; a session's first turn whose
reference is at or after warmup_s, not before that reference either, so that no turn the reference places in the
window is issued before it, and the sessions that ran ahead do not all start at warmup_s. A turn whose reference issue
is before warmup_s but which is issued at or after it is "spilled" (not measured). At warmup_s
+ measured_s the turns issued since warmup_s are the measured ones; the replay goes on until each has ended or
drain_s has passed, then every task is cancelled and every request aborted. A run fails if a request fails (HTTP, a
stream error), if a turn ran on another replica than its pin, or, under the campaign's checks, if fewer than
min_hit_share of the turns after a session's first found their context cached. A failed run is retried once on a
fresh engine (pacing.run_attempts).

The pilot (loads: search) finds each engine's knee, its capacity in sessions/s, without a latency target: its runs are
chosen one at a time by metrics.search_state from the runs before, each held or overloaded (metrics.load_metrics: the
sessions pile up, or requests wait for admission), and the knee is the highest λ held below the lowest overloaded one:
held over the run, 20 min. Over hours an engine holds less (e3.yaml analysis.overload).
Then pilot.json is written: per engine its runs, outcome and knee; knee_rate and highest_knee_rate, the lowest and the
highest engine's; T_dec (the median of the engines' probes), and the reference schedule's TTFT and TPOT (the knee
engine's medians at its knee). A campaign whose loads come from the pilot reads <results-dir>/pilot/pilot.json and takes
its T_dec for every run's S_gap; any other campaign takes each engine's own probe. (Criterion attainment, E4's pilot:
the knee is where the strict target's attainment crosses analysis.attainment, metrics.crossing_rate.)

Under <results_dir>/<campaign>/:
- plan.json, e3.yaml, engine.yaml: the plan and the configs as run; checkout.txt: this checkout's commit; pilot.json
  (the pilot);
- steps.jsonl: one line per measured run attempt: engine, run, status (finished, failed), engine_dir, rate, seed,
  attainment (the strict target's), load (metrics.load_metrics), time. A rerun of the campaign skips the finished runs
  and retries the others; it refuses if a finished run was measured on another SGLang build (check_build;
  --accept-other-build), or at another λ or window than the plan's (check_plan);
- failures.jsonl: each failed run or engine start (e1/run.py's fields);
- <engine>-<attempt>/: one engine start: server_command.json, server.log, readback.json, plugin_logs/ (the step log,
  mock_prefix), records.jsonl and turns/:
  - records.jsonl: engine (the spec, launch flags, KV capacity per replica), probe (t_dec_s, gaps, meta_info), warmup
    (its sessions and turns), and per run: run (the RunSpec, rate, t_dec_s, sessions, turns, spilled_warmup_turns,
    start_ns, warmup_end_ns, measured_end_ns, stop_ns, end_ns on the host monotonic clock, as the plugins', its
    metrics.load_metrics under load, and its metrics.run_metrics);
  - turns/<run>.jsonl.gz: one line per turn, in issue order: session (its position, arrival order), turn, rank,
    pool_index, source, src_session, episode, segment, src_row (TraceLab's JSONL row), arrival_s, new_tokens (P),
    cached_tokens (planned K), context_tokens (the prompt's ids before the new ones), output_tokens (O), idle_s,
    raw_new_tokens, ref_issue_s, phase (warmup, spilled, measured, tail), issue_us (from the run's start), token_us
    (each output token's arrival, from the issue), end_us, status (completed, aborted, cancelled), finish_reason,
    cached_hit, prompt_tokens, dp_rank, retractions, queue_time_s (meta_info's, if any). These are the protocol's replay
    log: arrival, replica, trajectory, turn, P, K and decode length of every prefill.
"""
import argparse
import asyncio
import gzip
import json
import shutil
import signal
import statistics
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from agentic_prefill.e2 import run as e2_run
from agentic_prefill.e3 import metrics
from agentic_prefill.e3 import plan as e3_plan
from agentic_prefill.e3 import sessions as e3_sessions
from client import engine
from client import requests as client_requests
from client.replay import client_session

DEFAULT_RESULTS_DIR = Path("/workspace/results/e3")
RECORDS_FILE = "records.jsonl"
TURNS_SUBDIR = "turns"
SOURCE_INDEX = {"claude": 0, "codex": 1}
ENGINE_WARMUP_SEED = 10_000
PROBE_SEED = 99_999
NS = 1_000_000_000
INPUT_PLACEHOLDER = b'"input_ids": []'


@dataclass
class EngineRunState:
    """What the runs of one engine start share."""
    handle: e2_run.EngineHandle
    spec: e3_plan.EngineSpec
    config: dict                 # the campaign's resolved e3.yaml
    engine_config: dict
    pool: list
    session: object = None
    run_counter: int = 0         # the runs and warm-ups of this start, for unique rids
    shared_json: dict = field(default_factory=dict)   # (source, tokens) → the shared prefix's ids, as JSON items
    t_dec_s: float | None = None   # this start's probe

    @property
    def token_id_range(self) -> tuple[int, int]:
        return tuple(self.engine_config["random_token_id_range"])


@dataclass
class Replay:
    """One session of a run, as it is replayed."""
    scheduled: object            # sessions.Scheduled
    reference_s: list[float]     # each turn's reference issue time
    context: bytes               # the next prompt's ids so far, as JSON items
    context_tokens: int
    records: list[dict] = field(default_factory=list)


@dataclass
class RunClock:
    start_ns: int
    warmup_end_ns: int
    measured_end_ns: int
    reference: bool
    stopping: bool = False


def ids_json(ids: list[int]) -> bytes:
    return json.dumps(ids)[1:-1].encode()


def turn_body(rid: str, context: bytes, new_ids: list[int], prefix_tokens: int, max_new_tokens: int,
              rank: int) -> bytes:
    """The /generate body of a turn: context and new ids, a mock prefix of prefix_tokens (turn 0's warm prefix, else 0),
    pinned to rank, streamed."""
    body = client_requests.generate_request_body(rid, [], prefix_tokens, max_new_tokens, stream=True,
                                                 routed_dp_rank=rank)
    assert body.count(INPUT_PLACEHOLDER) == 1, body[:200]
    return body.replace(INPUT_PLACEHOLDER, b'"input_ids": [' + context + b", " + ids_json(new_ids) + b"]")


def warm_prefix(state: EngineRunState, seed: int, scheduled) -> bytes:
    """The session's warm prefix as JSON items: its source's shared prefix, then its own ids (sessions.py)."""
    session, workload = scheduled.session, state.config["workload"]
    key = (session.source, session.shared_prefix_tokens)
    if key not in state.shared_json:
        state.shared_json[key] = ids_json(e3_sessions.shared_prefix_ids(SOURCE_INDEX[session.source],
                                                                        session.shared_prefix_tokens,
                                                                        state.token_id_range))
    own = e3_sessions.private_prefix_ids(seed, scheduled.position,
                                         workload["warm_prefix_tokens"] - session.shared_prefix_tokens,
                                         state.token_id_range)
    return state.shared_json[key] + b", " + ids_json(own)


async def stream_turn(session, body: bytes, record: dict, clock: RunClock) -> list[int]:
    """Send one turn and fill its record as its events arrive (issue_us, token_us, end_us, status, meta_info's
    fields); returns its output ids. Fails on an error status or an error event."""
    send_ns = time.monotonic_ns()
    record["issue_us"] = (send_ns - clock.start_ns) // 1000
    record["status"] = "cancelled"   # until the stream ends
    output_ids, meta_info = [], None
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
    record["end_us"] = (time.monotonic_ns() - clock.start_ns) // 1000
    finish = (meta_info or {}).get("finish_reason") or {}
    record["finish_reason"] = finish.get("type")
    record["status"] = ("completed" if finish.get("type") == "length" and len(output_ids) == record["output_tokens"]
                        else "aborted")
    if meta_info is not None:
        record["cached_hit"] = meta_info.get("cached_tokens")
        record["prompt_tokens"] = meta_info.get("prompt_tokens")
        record["dp_rank"] = meta_info.get("dp_rank")
        record["retractions"] = meta_info.get("num_retractions")
        record["queue_time_s"] = meta_info.get("queue_time")
        assert record["dp_rank"] in (None, record["rank"]), (record["rid"], "ran on replica", record["dp_rank"],
                                                             "not its pin", record["rank"])
    return output_ids


async def sleep_until(due_ns: int) -> None:
    await asyncio.sleep(max(0, due_ns - time.monotonic_ns()) / NS)


async def replay_session(state: EngineRunState, replay: Replay, clock: RunClock, run_tag: str, seed: int) -> None:
    """One session's turns, in order (module docstring), until its last turn, a turn that did not complete, or the
    run's stop."""
    scheduled = replay.scheduled
    session_turns = scheduled.session.turns
    previous_end_ns = None
    for index, turn in enumerate(session_turns):
        reference_ns = clock.start_ns + round(replay.reference_s[index] * NS)
        if index == 0:
            due_ns = clock.start_ns + round(scheduled.arrival_s * NS)
        elif clock.reference and reference_ns < clock.warmup_end_ns:
            due_ns = max(reference_ns, previous_end_ns)
        else:
            due_ns = previous_end_ns + round(session_turns[index - 1].idle_s * NS)
            if clock.reference and clock.start_ns + round(replay.reference_s[index - 1] * NS) < clock.warmup_end_ns:
                due_ns = max(due_ns, reference_ns)   # its first turn past the warm-up: not before its reference
                                                     # (>= warmup_s), so the early sessions do not all start at once
        await sleep_until(due_ns)
        if clock.stopping:
            return
        new_ids = e3_sessions.turn_ids(seed, scheduled.position, index, turn.new_tokens, state.token_id_range)
        issue_ns = time.monotonic_ns()
        phase = ("warmup" if issue_ns < clock.warmup_end_ns
                 else "spilled" if clock.reference and reference_ns < clock.warmup_end_ns
                 else "measured" if issue_ns < clock.measured_end_ns else "tail")
        session = scheduled.session
        record = {"session": scheduled.position, "turn": index, "rank": scheduled.rank,
                  "rid": f"{run_tag}-s{scheduled.position:05d}-t{index:04d}", "pool_index": session.pool_index,
                  "source": session.source, "src_session": session.src_session, "episode": session.episode,
                  "segment": session.segment, "src_row": turn.src_row, "arrival_s": scheduled.arrival_s,
                  "new_tokens": turn.new_tokens, "cached_tokens": turn.cached_tokens,
                  "context_tokens": replay.context_tokens, "output_tokens": turn.output_tokens, "idle_s": turn.idle_s,
                  "raw_new_tokens": turn.raw_new_tokens, "ref_issue_s": replay.reference_s[index], "phase": phase,
                  "issue_us": None, "token_us": [], "end_us": None, "status": "cancelled", "finish_reason": None,
                  "hit_slack_tokens": state.config["workload"].get("hit_slack_tokens", metrics.PAGE_SLACK_TOKENS),
                  "cached_hit": None, "prompt_tokens": None, "dp_rank": None, "retractions": None,
                  "queue_time_s": None}
        replay.records.append(record)
        prefix_tokens = state.config["workload"]["warm_prefix_tokens"] if index == 0 else 0
        body = turn_body(record["rid"], replay.context, new_ids, prefix_tokens, turn.output_tokens, scheduled.rank)
        output_ids = await stream_turn(state.session, body, record, clock)
        previous_end_ns = clock.start_ns + record["end_us"] * 1000
        if record["status"] != "completed":
            return
        replay.context += b", " + ids_json(new_ids) + b", " + ids_json(output_ids)
        replay.context_tokens += turn.new_tokens + len(output_ids)


async def cancel_all(tasks: list[asyncio.Task]) -> list[BaseException]:
    """Cancel the tasks still running, wait for all; their exceptions other than cancellation."""
    for task in tasks:
        task.cancel()
    outcomes = await asyncio.gather(*tasks, return_exceptions=True)
    return [outcome for outcome in outcomes
            if isinstance(outcome, BaseException) and not isinstance(outcome, asyncio.CancelledError)]


async def replay_sessions(state: EngineRunState, seed: int, rate: float, warmup_s: float, measured_s: float,
                          drain_s: float, reference: bool) -> tuple[list[Replay], RunClock, int]:
    """Replay a run's sessions (module docstring); returns them, the clock and the stop time. Fails on a failed
    turn."""
    config, pacing = state.config, state.config["pacing"]
    state.run_counter += 1
    run_tag = f"e3r{state.run_counter:03d}"
    drawn = e3_sessions.draw(state.pool, seed, rate, warmup_s + measured_s + drain_s, state.spec.attn_dp_size)
    replays = [Replay(scheduled, e3_sessions.reference_issue_s(scheduled, pacing["reference_ttft_s"],
                                                               pacing["reference_tpot_s"]),
                      warm_prefix(state, seed, scheduled), config["workload"]["warm_prefix_tokens"])
               for scheduled in drawn]
    start_ns = time.monotonic_ns() + round(pacing["start_lead_s"] * NS)
    clock = RunClock(start_ns, start_ns + round(warmup_s * NS), start_ns + round((warmup_s + measured_s) * NS),
                     reference)
    tasks = [asyncio.create_task(replay_session(state, replay, clock, run_tag, seed)) for replay in replays]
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
        errors = failures() + await cancel_all(tasks)
        await asyncio.to_thread(engine.abort_all_requests, state.handle.server_url)
    if errors:
        raise errors[0]
    return replays, clock, stop_ns


def write_turns(path: Path, replays: list[Replay]) -> list[dict]:
    """Every turn's record, in issue order, to path (gzipped JSONL); returns them."""
    turns = sorted((record for replay in replays for record in replay.records),
                   key=lambda record: (record["issue_us"] is None, record["issue_us"] or 0, record["rid"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as output:
        output.writelines(json.dumps(record) + "\n" for record in turns)
    return turns


async def flush(state: EngineRunState) -> None:
    await asyncio.to_thread(engine.flush_cache, state.handle.server_url, state.engine_config["flush_timeout_s"])


async def probe(state: EngineRunState, records_path: Path) -> float:
    """The T_dec probe (module docstring); appends its record; returns T_dec in seconds."""
    pacing = state.config["pacing"]
    await flush(state)
    context = pacing["probe_context_tokens"]
    ids = e3_sessions.private_prefix_ids(PROBE_SEED, state.run_counter, context, state.token_id_range)
    body = client_requests.generate_request_body(f"e3probe{state.run_counter:03d}", ids, context - 1,
                                                 pacing["probe_output_tokens"], stream=True, routed_dp_rank=0)
    state.run_counter += 1
    record = {"rid": "probe", "rank": 0, "output_tokens": pacing["probe_output_tokens"], "token_us": []}
    clock = RunClock(time.monotonic_ns(), 0, 0, False)
    await asyncio.wait_for(stream_turn(state.session, body, record, clock), pacing["engine_wait_timeout_s"])
    assert record["status"] == "completed", ("the T_dec probe did not complete", record)
    gaps = metrics.turn_gaps_s(record)[pacing["probe_skip_tokens"]:]
    t_dec_s = statistics.median(gaps)
    append_records(records_path, [{"record": "probe", "t_dec_s": t_dec_s, "gap_p99_s": metrics.percentile(gaps, 99),
                                   "context_tokens": context, "output_tokens": pacing["probe_output_tokens"],
                                   "cached_hit": record.get("cached_hit")}])
    return t_dec_s


async def engine_warmup(state: EngineRunState, rate: float, records_path: Path) -> None:
    """engine_warmup_s of sessions at rate, closed loop, not measured; then the engine is left idle."""
    seconds = state.config["pacing"]["engine_warmup_s"]
    if seconds <= 0:
        return
    await flush(state)
    replays, _, _ = await replay_sessions(state, ENGINE_WARMUP_SEED, rate, seconds, 0.0, 0.0, False)
    append_records(records_path, [{"record": "warmup", "rate": rate, "seconds": seconds, "sessions": len(replays),
                                   "turns": sum(len(replay.records) for replay in replays)}])


def check_run(turns: list[dict], checks: dict, run_name: str) -> None:
    """The campaign's checks (e3.yaml campaigns' checks)."""
    if "min_hit_share" in checks:
        later = [metrics.context_hit(turn) for turn in turns if turn["turn"] > 0 and turn["cached_hit"] is not None]
        share = sum(later) / len(later) if later else None
        assert share is not None and share >= checks["min_hit_share"], (
            run_name, f"{share} of the {len(later)} turns after a session's first found their context cached",
            f"< {checks['min_hit_share']}")


async def run_one(state: EngineRunState, run: e3_plan.RunSpec, rate: float, t_dec_s: float,
                  records_path: Path) -> dict:
    """One run (module docstring): writes its turns, appends its run record; returns it."""
    await flush(state)
    started_ns = time.monotonic_ns()
    replays, clock, stop_ns = await replay_sessions(state, run.seed, rate, run.warmup_s, run.measured_s, run.drain_s,
                                                    run.warmup_mode == "reference")
    turns = write_turns(records_path.parent / TURNS_SUBDIR / f"{run.name}.jsonl.gz", replays)
    check_run(turns, state.config["checks"], run.name)
    summary = metrics.run_metrics(turns, asdict(run), state.config["analysis"]["targets"], t_dec_s)
    load = metrics.load_metrics(turns, {**asdict(run), "rate": rate},
                                {session.pool_index: session for session in state.pool},
                                metrics.waiting_requests(records_path.parent, clock.measured_end_ns),
                                state.config["analysis"].get("overload"))
    run_record = {"record": "run", **asdict(run), "rate": rate, "t_dec_s": t_dec_s, "engine_t_dec_s": state.t_dec_s,
                  "sessions": len(replays), "turns": len(turns),
                  "spilled_warmup_turns": sum(turn["phase"] == "spilled" for turn in turns),
                  "reference_ttft_s": state.config["pacing"]["reference_ttft_s"],
                  "reference_tpot_s": state.config["pacing"]["reference_tpot_s"],
                  "start_ns": clock.start_ns, "warmup_end_ns": clock.warmup_end_ns,
                  "measured_end_ns": clock.measured_end_ns, "stop_ns": stop_ns, "begin_ns": started_ns,
                  "end_ns": time.monotonic_ns(), "load": load, "metrics": summary}
    append_records(records_path, [run_record])
    return run_record


def append_records(path: Path, records: list[dict]) -> None:
    with path.open("a") as output:
        output.writelines(json.dumps(record, default=str) + "\n" for record in records)


def describe_run(record: dict) -> str:
    result, load = record["metrics"], record["load"]

    def number(value, scale=1.0, digits=3):
        return "-" if value is None else f"{value * scale:.{digits}g}"

    return (f"λ {record['rate']:.4g}/s: {result['turns']} measured turns of {result['sessions']} sessions, "
            f"{result['censored']} censored, {record['spilled_warmup_turns']} spilled; active sessions "
            f"{number(load['active_start'])} > {number(load['active_end'])}, pile-up {load['pile_up']:+.2f}, waiting "
            f"{number(load['backlog'])}: {'OVERLOADED' if load['overloaded'] else 'held'}; TTFT p90 "
            f"{number(result['ttft_p90_s'])} s, TBT p99 {number(result['gap_p99_s'], 1e3)} ms "
            f"(T_dec {number(record['t_dec_s'], 1e3)} ms); hit {number(result['hit_share'])}; "
            f"{result['output_tokens_per_s']:.0f} output tokens/s")


# ----------------------------------------------------------------------------------------------- the engine


def readback_sglang(handle: e2_run.EngineHandle, engine_config: dict, platform_config: dict, config: dict,
                    spec: e3_plan.EngineSpec, runs: list) -> dict:
    """e2/run.py readback_sglang's checks (client/preflight.py check_readback: every passed flag, the delayers'
    included, reads back as passed), and each replica's KV pool against engine.min_kv_tokens_per_replica. Writes
    readback.json; fails on a failure."""
    from client import preflight
    server_info = engine.read_server_info(handle.server_url)
    command = json.loads((handle.run_dir / "server_command.json").read_text())
    server_log = (handle.run_dir / "server.log").read_text(errors="replace")
    failures = preflight.check_readback(server_info, command, server_log, engine_config, platform_config, False)
    moe = [failure for failure in failures if "tuned config" in failure]
    warnings = [] if config["engine"]["require_tuned_moe"] else moe
    failures = [failure for failure in failures if failure not in warnings]
    capacities = [state["memory_usage"]["token_capacity"] for state in server_info["internal_states"]]
    need = config["engine"]["min_kv_tokens_per_replica"]
    failures += [f"rank {rank}: KV pool {capacity:,} tokens < {need:,} (engine.min_kv_tokens_per_replica) at "
                 f"mem_fraction_static {server_info.get('mem_fraction_static')}: raise e3.yaml "
                 f"engine.mem_fraction_static_by_engine {spec.name}"
                 for rank, capacity in enumerate(capacities) if capacity < need]
    report = {"failures": failures, "warnings": warnings, "kv_capacity_tokens": capacities,
              "server_info": server_info}
    (handle.run_dir / "readback.json").write_text(json.dumps(report, indent=1, default=str))
    for warning in warnings:
        print(f"    warning: {warning}", flush=True)
    assert not failures, failures
    return report


SGLANG = e2_run.Launcher(e2_run.start_sglang, readback_sglang, e2_run.check_mock_prefix_model)


# ----------------------------------------------------------------------------------------------- the campaign


def engine_dirs(campaign_dir: Path, name: str) -> list[Path]:
    starts = [path for path in campaign_dir.glob(f"{name}-*") if path.name[len(name) + 1:].isdigit()]
    return sorted(starts, key=lambda path: int(path.name[len(name) + 1:]))


def finished_steps(campaign_dir: Path) -> dict[tuple[str, str], dict]:
    return {(step["engine"], step["run"]): step for step in e2_run.read_steps(campaign_dir)
            if step["status"] == "finished"}


def check_build(campaign_dir: Path, version: str | None) -> None:
    """Fails if a finished run of the campaign, which a rerun skips, was measured on another SGLang than version (its
    engine's readback.json): the arms would be compared across builds, and an engine's name does not tell them apart."""
    others = {}
    for (engine_name, run_name), step in finished_steps(campaign_dir).items():
        readback = campaign_dir / Path(step["engine_dir"]).name / "readback.json"
        if version is None or not readback.exists():
            continue
        measured = json.loads(readback.read_text())["server_info"]["version"]
        if measured != version:
            others.setdefault(measured, []).append(f"{engine_name} {run_name}")
    assert not others, (
        f"{campaign_dir} holds runs of another SGLang build than {version}: "
        + "; ".join(f"{measured}: {', '.join(runs)}" for measured, runs in others.items())
        + f". Move {campaign_dir} away, or pass --accept-other-build to keep them beside this build's")


def check_plan(campaign_dir: Path, campaign_plan: e3_plan.Plan) -> None:
    """Fails if a finished run of the campaign is not the planned run of its name: another λ (a pilot's run again since)
    or another warm-up or window. A run is resumed by engine and name only."""
    finished = finished_steps(campaign_dir)
    others = []
    for name, runs in campaign_plan.runs.items():
        for run in runs:
            step = finished.get((name, run.name))
            if step is None:
                continue
            measured = {key: step.get(key, getattr(run, key)) for key in ("rate", "warmup_s", "measured_s")}
            if any(abs(value - getattr(run, key)) > 1e-6 * abs(value) for key, value in measured.items()):
                others.append(f"{name} {run.name} (measured: {measured}; the plan: "
                              f"{ {key: getattr(run, key) for key in measured} })")
    assert not others, (f"{campaign_dir} holds {len(others)} finished runs of another load or window than the plan's, "
                        f"e.g. {others[0]}: move it away (mv), then run the campaign again")


def search_history(campaign_dir: Path, engine_name: str, criterion: str = "attainment") -> list[tuple[float, float]]:
    """The engine's finished pilot runs, [(λ, value)], in the order they finished. value, what metrics.search_state
    compares (search_threshold): the strict target's attainment; criterion overload: 1 for a λ the engine held, 0 for
    an overloaded one."""
    steps = [step for step in e2_run.read_steps(campaign_dir)
             if step["engine"] == engine_name and step["status"] == "finished"]
    if criterion == "attainment":
        return [(step["rate"], step["attainment"]) for step in steps]
    assert criterion == "overload", criterion
    assert all("load" in step for step in steps), (
        f"{campaign_dir} holds runs of the pilot before 2026-12-17, which searched an attainment in short runs: move it "
        "away (mv), then run the pilot again")
    return [(step["rate"], 0.0 if step["load"]["overloaded"] else 1.0) for step in steps]


def search_criterion(campaign_plan) -> str:
    return campaign_plan.loads["search"].get("criterion", "attainment")


def search_threshold(campaign_plan) -> float:
    return 0.5 if search_criterion(campaign_plan) == "overload" else campaign_plan.config["analysis"]["attainment"]


def next_runs(campaign_plan: e3_plan.Plan, spec: e3_plan.EngineSpec, campaign_dir: Path,
              failed_attempts: dict[str, int], max_attempts: int) -> list[e3_plan.RunSpec]:
    """The engine's runs left: the planned ones not finished (with attempts left); for a search, the next λ of
    metrics.search_state (with attempts left)."""
    if campaign_plan.is_search:
        state = metrics.search_state(search_history(campaign_dir, spec.name, search_criterion(campaign_plan)),
                                     campaign_plan.loads["search"], search_threshold(campaign_plan))
        if state["next"] is None:
            return []
        run = e3_plan.make_run(campaign_plan.config, spec, campaign_plan.config["grid"]["seeds"][0], state["next"], None)
        return [run] if failed_attempts.get(run.name, 0) < max_attempts else []
    finished = finished_steps(campaign_dir)
    return [run for run in campaign_plan.runs[spec.name] if (spec.name, run.name) not in finished
            and failed_attempts.get(run.name, 0) < max_attempts]


async def run_engine_runs(state: EngineRunState, campaign_plan: e3_plan.Plan, campaign_dir: Path,
                          failed_attempts: dict[str, int], t_dec_s: float | None) -> dict | None:
    """The engine's probe, warm-up and runs, until one fails or none is left. Returns None, or the failure: {status,
    run, traceback}, its attempt counted in failed_attempts."""
    records_path = state.handle.run_dir / RECORDS_FILE
    max_attempts = campaign_plan.config["pacing"]["run_attempts"]
    async with client_session(state.handle.server_url) as session:
        state.session = session
        try:
            state.t_dec_s = await probe(state, records_path)
            e2_run.log(f"  {state.spec.name}: T_dec {state.t_dec_s * 1e3:.2f} ms (probe)")
            await engine_warmup(state, e3_plan.lowest_rate(campaign_plan), records_path)
        except Exception:   # noqa: BLE001: the engine is restarted for its runs
            pending = next_runs(campaign_plan, state.spec, campaign_dir, failed_attempts, max_attempts)
            for run in pending:
                failed_attempts[run.name] = failed_attempts.get(run.name, 0) + 1
            return {"status": "failed", "run": "probe or warm-up", "traceback": traceback.format_exc()}
        while runs := next_runs(campaign_plan, state.spec, campaign_dir, failed_attempts, max_attempts):
            run = runs[0]
            e2_run.log(f"  {state.spec.name} {run.name}")
            step = {"engine": state.spec.name, "run": run.name, "engine_dir": str(state.handle.run_dir),
                    "rate": run.rate, "seed": run.seed, "warmup_s": run.warmup_s, "measured_s": run.measured_s}
            try:
                record = await run_one(state, run, run.rate, t_dec_s or state.t_dec_s, records_path)
            except Exception:   # noqa: BLE001: recorded, then the engine is restarted
                failed_attempts[run.name] = failed_attempts.get(run.name, 0) + 1
                e2_run.append_line(campaign_dir / "steps.jsonl", {**step, "status": "failed", "time": time.time()})
                return {"status": "failed", "run": run.name, "traceback": traceback.format_exc()}
            strict = next(iter(record["metrics"]["attainment"].values()))
            e2_run.append_line(campaign_dir / "steps.jsonl", {**step, "status": "finished", "attainment": strict,
                                                              "load": record["load"], "time": time.time()})
            e2_run.log(f"    {describe_run(record)}")
    return None


def read_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def write_pilot(campaign_plan: e3_plan.Plan, campaign_dir: Path) -> dict:
    """pilot.json (module docstring) from the campaign's finished runs and records."""
    criterion, threshold = search_criterion(campaign_plan), search_threshold(campaign_plan)
    engines, probes = {}, []
    for spec in campaign_plan.engines:
        history = search_history(campaign_dir, spec.name, criterion)
        state = metrics.search_state(history, campaign_plan.loads["search"], threshold)
        knee = (metrics.crossing_rate(history, threshold) if criterion == "attainment"
                else state["bracket"][0] if state["outcome"] == "bracketed" else None)
        runs = {}
        for path in engine_dirs(campaign_dir, spec.name):
            for record in read_records(path / RECORDS_FILE):
                if record["record"] == "probe":
                    probes.append(record["t_dec_s"])
                elif record["record"] == "run":
                    runs[record["name"]] = record
        engines[spec.name] = {"history": history, "outcome": state["outcome"], "bracket": state["bracket"],
                              "knee_rate": knee, "runs": {
                                  name: {"rate": record["rate"], "attainment": record["metrics"]["attainment"],
                                         "load": record.get("load"),
                                         "ttft_p50_s": record["metrics"]["ttft_s"]["p50"],
                                         "tpot_p50_s": record["metrics"]["tpot_s"]["p50"]}
                                  for name, record in runs.items()}}
    knees = {name: entry["knee_rate"] for name, entry in engines.items() if entry["knee_rate"] is not None}
    pilot = {"campaign": campaign_plan.campaign, "criterion": criterion, "engines": engines,
             "knee_rate": min(knees.values()) if knees else None,
             "highest_knee_rate": max(knees.values()) if knees else None,
             "knee_engine": min(knees, key=knees.get) if knees else None,
             "search_outcome": {name: entry["outcome"] for name, entry in engines.items()},
             "t_dec_s": statistics.median(probes) if probes else None,
             "reference_ttft_s": None, "reference_tpot_s": None}
    if pilot["knee_engine"] is not None:
        candidates = [run for run in engines[pilot["knee_engine"]]["runs"].values()
                      if run["rate"] <= pilot["knee_rate"] * (1 + 1e-9)]
        nearest = max(candidates, key=lambda run: run["rate"]) if candidates else None
        if nearest is not None:
            pilot["reference_ttft_s"], pilot["reference_tpot_s"] = nearest["ttft_p50_s"], nearest["tpot_p50_s"]
    (campaign_dir / e3_plan.PILOT_FILE).write_text(json.dumps(pilot, indent=1))
    return pilot


def run_campaign(campaign: str, config_path: Path, results_dir: Path, launcher: e2_run.Launcher = SGLANG,
                 node: dict | None = None, accept_other_build: bool = False) -> dict:
    """Every engine of the campaign with runs left (module docstring), restarted after a failed run while a run has
    attempts left; an engine that fails to start or to read back is skipped. Returns {finished, not_finished}."""
    from agentic_prefill.zgrid.run import server_error_lines
    campaign_plan = e3_plan.plan(e3_plan.read_config(config_path), campaign)
    pilot_t_dec_s = None
    if campaign_plan.from_pilot:
        pilot_path = results_dir / campaign_plan.pilot_campaign / e3_plan.PILOT_FILE
        pilot = e3_plan.read_pilot(pilot_path)
        assert pilot is not None, f"{pilot_path} not found: run the pilot first"
        e3_plan.resolve_rates(campaign_plan, pilot)
        pilot_t_dec_s = pilot["t_dec_s"]
    else:
        pilot = None
    resolved = campaign_plan.config
    node = node or yaml.safe_load(e2_run.NODE_CONFIG.read_text())
    campaign_dir = results_dir / campaign
    if not accept_other_build:
        check_build(campaign_dir, node.get("sglang_version"))
    check_plan(campaign_dir, campaign_plan)
    campaign_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, campaign_dir / "e3.yaml")
    shutil.copyfile(e2_run.REPOSITORY / "configs" / "engine.yaml", campaign_dir / "engine.yaml")
    (campaign_dir / "checkout.txt").write_text(e2_run.checkout_commit() + "\n")
    (campaign_dir / "plan.json").write_text(json.dumps(
        {"engines": [asdict(spec) for spec in campaign_plan.engines],
         "runs": {name: [asdict(run) for run in runs] for name, runs in campaign_plan.runs.items()},
         "loads": campaign_plan.loads, "pilot": pilot}, indent=1))
    print(e3_plan.describe(campaign_plan, pilot), flush=True)
    pool = e3_sessions.load_pool(resolved["workload"])
    max_attempts = resolved["pacing"]["run_attempts"]
    checked_model = False
    for spec in campaign_plan.engines:
        failed_attempts: dict[str, int] = {}
        while next_runs(campaign_plan, spec, campaign_dir, failed_attempts, max_attempts):
            if not checked_model:
                launcher.check_model(resolved["model_path"])
                checked_model = True
            attempt = len(engine_dirs(campaign_dir, spec.name)) + 1
            run_dir = campaign_dir / f"{spec.name}-{attempt}"
            (run_dir / engine.PLUGIN_LOGS_SUBDIR).mkdir(parents=True)
            engine_config, platform_config = e2_run.engine_configs(resolved, spec, node)
            e2_run.log(f"engine {spec.name} (attempt {attempt})")
            failure = None
            try:
                handle = launcher.start(engine_config, platform_config, spec.name, run_dir)
            except Exception:   # noqa: BLE001: an engine that does not start skips its runs
                failure = {"status": "start_failed", "run": None, "traceback": traceback.format_exc()}
            else:
                try:
                    try:
                        report = launcher.readback(handle, engine_config, platform_config, resolved, spec, [])
                    except Exception:   # noqa: BLE001: a readback failure would recur: the engine is skipped
                        failure = {"status": "readback_failed", "run": None, "traceback": traceback.format_exc()}
                    else:
                        capacities = (report or {}).get("kv_capacity_tokens")
                        append_records(run_dir / RECORDS_FILE, [{
                            "record": "engine", **asdict(spec), "arm": spec.arm, "load_flags": spec.load_flags(),
                            "kv_capacity_tokens": capacities}])
                        if capacities:
                            e2_run.log(f"  KV pool per replica: {', '.join(f'{c:,}' for c in capacities)} tokens")
                        state = EngineRunState(handle, spec, resolved, engine_config, pool)
                        failure = asyncio.run(run_engine_runs(state, campaign_plan, campaign_dir, failed_attempts,
                                                              pilot_t_dec_s))
                finally:
                    handle.stop()
            if failure:
                server_log = server_error_lines(run_dir / "server.log")
                e2_run.append_line(campaign_dir / "failures.jsonl", {
                    "engine": spec.name, "attempt": attempt, "engine_dir": str(run_dir), **failure,
                    "server_log": server_log, "time": time.time()})
                e2_run.log(f"FAILED {spec.name} ({failure['status']})"
                           + (f" at {failure['run']}" if failure["run"] else "")
                           + f": {failure['traceback'].strip().splitlines()[-1]}")
                for line in server_log:
                    e2_run.log(f"  server.log: {line}")
                if failure["status"] != "failed":
                    e2_run.log(f"  {spec.name}: its runs skipped")
                    break
    finished = finished_steps(campaign_dir)
    if campaign_plan.is_search:
        pilot = write_pilot(campaign_plan, campaign_dir)
        not_finished = [f"{name} search ({outcome})" for name, outcome in pilot["search_outcome"].items()
                        if outcome == "running"]
        e2_run.log(f"campaign {campaign}: knee {pilot['knee_rate']} sessions/s ({pilot['knee_engine']}); "
                   f"per engine: {', '.join(f'{n}: {e['knee_rate']} ({e['outcome']})' for n, e in pilot['engines'].items())}"
                   f"; T_dec {pilot['t_dec_s']}; written {campaign_dir / e3_plan.PILOT_FILE}")
        return {"finished": len(finished), "not_finished": not_finished}
    planned = [(name, run.name) for name, runs in campaign_plan.runs.items() for run in runs]
    not_finished = [f"{name} {run}" for name, run in planned if (name, run) not in finished]
    e2_run.log(f"campaign {campaign}: {len(planned) - len(not_finished)} of {len(planned)} runs finished"
               + (f"; not finished: {not_finished} (rerun the campaign to retry them)" if not_finished else ""))
    return {"finished": len(planned) - len(not_finished), "not_finished": not_finished}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("campaigns", nargs="+")
    parser.add_argument("--plan", action="store_true", help="print the plans and exit (CPU only)")
    parser.add_argument("--config", type=Path, default=e3_plan.DEFAULT_CONFIG)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--moe-config-dir", help="the tuned fused-MoE configs' directory (SGLANG_MOE_CONFIG_DIR), "
                                                 "in place of node.yaml's container path")
    parser.add_argument("--sglang-version", help="the SGLang version the readback requires, in place of "
                                                 "configs/engine.yaml's (the image's)")
    parser.add_argument("--accept-other-build", action="store_true",
                        help="resume a campaign whose finished runs were measured on another SGLang build")
    arguments = parser.parse_args()
    if arguments.plan:
        for name in arguments.campaigns:
            campaign_plan = e3_plan.plan(e3_plan.read_config(arguments.config), name)
            pilot_data = (e3_plan.read_pilot(arguments.results_dir / campaign_plan.pilot_campaign / e3_plan.PILOT_FILE)
                          if campaign_plan.from_pilot else None)
            if pilot_data is not None and pilot_data.get("knee_rate") is not None:
                e3_plan.resolve_rates(campaign_plan, pilot_data)
            print(e3_plan.describe(campaign_plan, pilot_data) + "\n")
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, e2_run.raise_on_sigterm)
    node_config = yaml.safe_load(e2_run.NODE_CONFIG.read_text())
    node_config["moe_config_dir"] = arguments.moe_config_dir or node_config["moe_config_dir"]
    node_config["sglang_version"] = arguments.sglang_version
    status = 0
    for name in arguments.campaigns:
        outcome = run_campaign(name, arguments.config.resolve(), arguments.results_dir, node=node_config,
                               accept_other_build=arguments.accept_other_build)
        if outcome["not_finished"]:
            status = 1
            if e3_plan.plan(e3_plan.read_config(arguments.config), name).is_search:
                e2_run.log("the pilot did not finish: the campaigns after it are not run")
                break
    raise SystemExit(status)
