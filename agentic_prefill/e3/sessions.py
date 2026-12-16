"""E3's workload (e3.yaml `workload`): TraceLab sessions as E3 replays them, and a run's schedule of sessions. CPU only;
numpy for the token ids. Summary of the pool and of a draw, from the repository root:
    python3 -m agentic_prefill.e3.sessions [--seed 0 --rate 0.4 --horizon-s 660]

The sessions file is thunderagent-replay's (sessions_from_tracelab.py, format sessions/1, columnar): sessions {source,
src_session, episode, segment, user, model, subagent, first_turn, n_turns}, turns {prompt, output, prefix_valid,
idle_after_s, idle_kind, src_row, compact_shift}; its src_row is the 0-based row of TraceLab's JSONL, so every replayed
turn traces back to the dataset.

A session as E3 replays it (`transform`), W = warm_prefix_tokens:
- its context before turn 0 is K_0 = W tokens: a mock prefix (ivsg.mock_prefix: KV slots without compute) sent with
  turn 0 only, so a later turn whose context was evicted computes it again. Its first shared_prefix[source] tokens (the
  file's: the system prompt and tool schemas) are the same in every session of the source, the rest its own;
- turn j: P_j = min(prompt_j - prefix_valid_j, max_new_tokens) new tokens, O_j = min(output_j, max_output_tokens)
  output tokens, then idle_j = min(idle_after_s_j, max_idle_s) of tool time (0 after the last turn); the next turn's
  prompt is this one's prompt, its output (the ids the engine returned) and P_{j+1} new ids, so its cached context is
  K_{j+1} = K_j + P_j + O_j (prefix_valid's "full" reuse, 98.8% of the file's turns; a reset or a compaction is
  replayed as full reuse too, its new tokens capped);
- the session ends before its first turn whose K_j exceeds max_cached_tokens (100K, past the regime's 64K).

A run's schedule (`draw`), for a seed, a rate λ and a horizon: the pool's sessions in an order shuffled by the seed
(reshuffled once exhausted), at arrival times t_i / λ, t_i the seed's unit-rate Poisson process. The same seed gives
the same sessions, in the same order, at every λ (only their spacing scales), and the same token ids: runs of one seed
are paired across arms and loads. Session i is pinned to replica i mod d (routing: round_robin).
"""
import argparse
import gzip
import hashlib
import json
import random
import statistics
from dataclasses import dataclass
from pathlib import Path

import yaml

REPOSITORY = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(__file__).resolve().parent / "e3.yaml"
TOKEN_ID_SEED = 3        # the first word of every token-id generator key (E1, E2: 0)
SHARED_KIND, PRIVATE_KIND, TURN_KIND = 1, 2, 3


@dataclass(frozen=True)
class Turn:
    new_tokens: int          # P
    output_tokens: int       # O
    idle_s: float            # tool time after it (0 after the last)
    cached_tokens: int       # K: the context before its new tokens
    raw_new_tokens: int      # prompt - prefix_valid in the file, before the cap
    raw_output_tokens: int
    src_row: int             # TraceLab's JSONL row


@dataclass(frozen=True)
class Session:
    pool_index: int          # its index in the sessions file
    source: str              # claude or codex
    src_session: str         # TraceLab's session id
    episode: int
    segment: int
    subagent: bool
    shared_prefix_tokens: int
    turns: tuple[Turn, ...]
    dropped_turns: int       # the file's turns past the context cap


@dataclass(frozen=True)
class Scheduled:
    position: int            # i: its arrival order in the run
    arrival_s: float
    rank: int                # its replica
    session: Session


def read_config(path: Path = DEFAULT_CONFIG) -> dict:
    return yaml.safe_load(path.read_text())


def sessions_path(workload: dict) -> Path:
    path = Path(workload["sessions_file"])
    return path if path.is_absolute() else REPOSITORY / path


def read_sessions_file(workload: dict) -> dict:
    """The sessions file, its sha256 checked against workload.sessions_sha256."""
    data = sessions_path(workload).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    assert digest == workload["sessions_sha256"], (sessions_path(workload), digest, "!=", workload["sessions_sha256"])
    content = json.loads(gzip.decompress(data))
    assert content["format"] == "sessions/1", content["format"]
    return content


def transform(content: dict, index: int, workload: dict) -> Session:
    """The file's session `index` as E3 replays it (module docstring)."""
    sessions, turns = content["sessions"], content["turns"]
    source = sessions["source"][index]
    first, count = sessions["first_turn"][index], sessions["n_turns"][index]
    cached, kept = workload["warm_prefix_tokens"], []
    for row in range(first, first + count):
        if cached > workload["max_cached_tokens"]:
            break
        raw_new = turns["prompt"][row] - turns["prefix_valid"][row]
        new = max(1, min(raw_new, workload["max_new_tokens"]))
        output = max(1, min(turns["output"][row], workload["max_output_tokens"]))
        idle = min(float(turns["idle_after_s"][row]), workload["max_idle_s"])
        kept.append(Turn(new, output, idle, cached, raw_new, turns["output"][row], turns["src_row"][row]))
        cached += new + output
    last = kept[-1]
    kept[-1] = Turn(last.new_tokens, last.output_tokens, 0.0, last.cached_tokens, last.raw_new_tokens,
                    last.raw_output_tokens, last.src_row)
    shared = min(content["shared_prefix"][source], workload["warm_prefix_tokens"] - 2)
    return Session(index, source, str(sessions["src_session"][index]), sessions["episode"][index],
                   sessions["segment"][index], bool(sessions["subagent"][index]), shared, tuple(kept),
                   count - len(kept))


def load_pool(workload: dict) -> list[Session]:
    """Every session of workload.sources, transformed, in file order."""
    content = read_sessions_file(workload)
    sources = set(workload["sources"])
    return [transform(content, index, workload) for index, source in enumerate(content["sessions"]["source"])
            if source in sources]


def draw(pool: list[Session], seed: int, rate: float, horizon_s: float, n_ranks: int) -> list[Scheduled]:
    """The sessions arriving in [0, horizon_s) at λ = rate (module docstring)."""
    assert rate > 0 and horizon_s > 0, (rate, horizon_s)
    arrivals = random.Random(f"e3-arrivals-{seed}")
    scheduled, unit_time, cycle, order = [], 0.0, 0, []
    while True:
        unit_time += arrivals.expovariate(1.0)
        if unit_time / rate >= horizon_s:
            return scheduled
        if not order:
            order = list(range(len(pool)))
            random.Random(f"e3-order-{seed}-{cycle}").shuffle(order)
            order.reverse()   # popped from the end: the shuffled order
            cycle += 1
        position = len(scheduled)
        scheduled.append(Scheduled(position, unit_time / rate, position % n_ranks, pool[order.pop()]))


def reference_issue_s(scheduled: Scheduled, ttft_s: float, tpot_s: float) -> list[float]:
    """Each turn's issue time on the reference schedule (e3.yaml pacing.warmup_mode): the arrival, then each next turn
    ttft_s + (O - 1) tpot_s plus the tool time after the previous one's."""
    times = [scheduled.arrival_s]
    for turn in scheduled.session.turns[:-1]:
        times.append(times[-1] + ttft_s + (turn.output_tokens - 1) * tpot_s + turn.idle_s)
    return times


def token_ids(key: tuple[int, ...], n_tokens: int, token_id_range: tuple[int, int]) -> list[int]:
    """n_tokens random ids of token_id_range (half-open), deterministic in key."""
    import numpy
    low, high = token_id_range
    return numpy.random.default_rng((TOKEN_ID_SEED, *key)).integers(low, high, n_tokens).tolist()


def shared_prefix_ids(source_index: int, n_tokens: int, token_id_range: tuple[int, int]) -> list[int]:
    """The source's shared prefix (its system prompt and tool schemas), the same in every run."""
    return token_ids((SHARED_KIND, source_index), n_tokens, token_id_range)


def private_prefix_ids(seed: int, position: int, n_tokens: int, token_id_range: tuple[int, int]) -> list[int]:
    """The session's own part of its warm prefix. Its first two ids encode the position, so no two sessions of a run
    share more than their source's shared prefix."""
    low, high = token_id_range
    span = high - low
    assert n_tokens >= 2 and position < span * span, (n_tokens, position)
    ids = token_ids((PRIVATE_KIND, seed, position), n_tokens, token_id_range)
    ids[:2] = low + position % span, low + position // span
    return ids


def turn_ids(seed: int, position: int, turn: int, n_tokens: int, token_id_range: tuple[int, int]) -> list[int]:
    """The new ids of a session's turn."""
    return token_ids((TURN_KIND, seed, position, turn), n_tokens, token_id_range)


def describe_pool(pool: list[Session], workload: dict) -> str:
    turns = [turn for session in pool for turn in session.turns]

    def quantiles(values: list[float]) -> str:
        ordered = sorted(values)
        return " / ".join(f"{ordered[min(len(ordered) - 1, int(q * len(ordered)))]:,.4g}"
                          for q in (0.1, 0.5, 0.9, 0.99))

    return "\n".join([
        f"pool: {len(pool):,} sessions ({', '.join(workload['sources'])}), {len(turns):,} turns, "
        f"{sum(s.dropped_turns for s in pool):,} of the file's turns past the {workload['max_cached_tokens']:,}-token "
        f"context cap; warm prefix {workload['warm_prefix_tokens']:,}",
        f"turns per session p10 / p50 / p90 / p99: {quantiles([len(s.turns) for s in pool])}, mean "
        f"{statistics.mean(len(s.turns) for s in pool):.1f}",
        f"P (new tokens) p10 / p50 / p90 / p99: {quantiles([t.new_tokens for t in turns])}, mean "
        f"{statistics.mean(t.new_tokens for t in turns):,.0f}; capped at {workload['max_new_tokens']:,}: "
        f"{sum(t.raw_new_tokens > workload['max_new_tokens'] for t in turns) / len(turns):.1%} of turns",
        f"K (cached) p10 / p50 / p90 / p99: {quantiles([t.cached_tokens for t in turns])}",
        f"O (output) p10 / p50 / p90 / p99: {quantiles([t.output_tokens for t in turns])}, mean "
        f"{statistics.mean(t.output_tokens for t in turns):,.0f}; capped at {workload['max_output_tokens']:,}: "
        f"{sum(t.raw_output_tokens > workload['max_output_tokens'] for t in turns) / len(turns):.1%}",
        f"tool time p10 / p50 / p90 / p99 (s): {quantiles([t.idle_s for t in turns])}"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rate", type=float, default=0.4)
    parser.add_argument("--horizon-s", type=float, default=660.0)
    arguments = parser.parse_args()
    workload = read_config(arguments.config)["workload"]
    pool = load_pool(workload)
    print(describe_pool(pool, workload))
    drawn = draw(pool, arguments.seed, arguments.rate, arguments.horizon_s, 4)
    print(f"draw (seed {arguments.seed}, λ {arguments.rate}/s, {arguments.horizon_s:.0f} s): {len(drawn)} sessions, "
          f"{sum(len(s.session.turns) for s in drawn):,} turns, "
          f"{sum(t.new_tokens + t.output_tokens for s in drawn for t in s.session.turns):,} new + output tokens; "
          f"first: {[(round(s.arrival_s, 1), s.session.source, len(s.session.turns)) for s in drawn[:5]]}")
