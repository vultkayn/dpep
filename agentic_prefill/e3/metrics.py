"""E3's metrics on a run's turn records (run.py's turns/<run>.jsonl.gz), shared by run.py (the pilot's λ search, its log
line) and summarize.py. CPU only; numpy for the bootstrap.

A turn's times are the client's (host monotonic clock): issue, then each output token's arrival (token_us, from the
issue). Per turn: TTFT = first token - issue; TPOT = (last - first) / (n - 1) for n >= 2 tokens; e2e = last token -
issue (the protocol's turn latency); normalized latency = e2e / n; its gaps (TBT) between consecutive tokens, their
99th percentile and maximum. A measured turn (issued in the window) that did not end with all its O tokens is
censored: it misses every target and adds no latency sample. A turn meets a target (e3.yaml analysis.targets) if it is
not censored, TTFT <= ttft_base_s + ttft_per_token_ms P (P its planned new tokens) and its gaps' 99th percentile <=
gap_factor T_dec; attainment is the share of measured turns that meet it. Percentiles are linear between the closest
ranks (e2/summarize.py percentile).
"""
import bisect
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from agentic_prefill.e2.summarize import percentile
from agentic_prefill.e3.sessions import Session

US = 1e-6
PAGE_SLACK_TOKENS = 64   # a turn's context counts as cached when SGLang's hit is within this of K - 1 (the last
                         # output token has no KV; a page size above 1 rounds the hit down); a workload's
                         # hit_slack_tokens, in its turns' records, replaces it (a hybrid model's, e3_qwen35.yaml)


def turn_gaps_s(turn: dict) -> list[float]:
    token_us = turn["token_us"]
    return [(later - earlier) * US for earlier, later in zip(token_us, token_us[1:])]


def censored(turn: dict) -> bool:
    return turn["status"] != "completed" or len(turn["token_us"]) < turn["output_tokens"]


def turn_metrics(turn: dict) -> dict:
    """A turn's TTFT, TPOT, e2e and normalized latency (s), its gaps' 99th percentile and maximum (s); None where it
    has too few tokens."""
    token_us, n = turn["token_us"], len(turn["token_us"])
    gaps = turn_gaps_s(turn)
    return {"ttft_s": token_us[0] * US if n else None,
            "tpot_s": (token_us[-1] - token_us[0]) * US / (n - 1) if n >= 2 else None,
            "e2e_s": token_us[-1] * US if n else None,
            "norm_s": token_us[-1] * US / n if n else None,
            "gap_p99_s": percentile(gaps, 99) if gaps else 0.0,
            "gap_max_s": max(gaps) if gaps else 0.0}


def ttft_slo_s(target: dict, new_tokens: int) -> float:
    return target["ttft_base_s"] + target["ttft_per_token_ms"] * 1e-3 * new_tokens


def meets(turn: dict, metrics: dict, target: dict, t_dec_s: float) -> bool:
    return (not censored(turn) and metrics["ttft_s"] <= ttft_slo_s(target, turn["new_tokens"])
            and metrics["gap_p99_s"] <= target["gap_factor"] * t_dec_s)


def context_hit(turn: dict) -> bool | None:
    """Whether the engine found the turn's whole context cached (meta_info cached_tokens >= K - 1 - slack, the
    record's hit_slack_tokens, PAGE_SLACK_TOKENS in older ones); None before any response."""
    if turn.get("cached_hit") is None:
        return None
    return turn["cached_hit"] >= turn["cached_tokens"] - 1 - turn.get("hit_slack_tokens", PAGE_SLACK_TOKENS)


def five(values: list[float]) -> dict:
    """mean / p50 / p75 / p99 (the latency format), None if empty."""
    if not values:
        return {"mean": None, "p50": None, "p75": None, "p99": None}
    return {"mean": statistics.fmean(values), "p50": percentile(values, 50), "p75": percentile(values, 75),
            "p99": percentile(values, 99)}


def run_metrics(turns: list[dict], run: dict, targets: list[dict], t_dec_s: float) -> dict:
    """The run's metrics over its measured turns (module docstring), and its whole-window throughput: output tokens
    that arrived in the window per second, whatever turn they belong to."""
    measured = [turn for turn in turns if turn["phase"] == "measured"]
    rows = [(turn, turn_metrics(turn)) for turn in measured]
    done = [(turn, metrics) for turn, metrics in rows if not censored(turn)]
    gaps = [gap for turn, _ in done for gap in turn_gaps_s(turn)]
    window = (run["warmup_s"] * 1e6, (run["warmup_s"] + run["measured_s"]) * 1e6)
    tokens_in_window = sum(1 for turn in turns for token in turn["token_us"]
                           if window[0] <= turn["issue_us"] + token < window[1])
    later_turns = [turn for turn in measured if turn["turn"] > 0 and context_hit(turn) is not None]
    queue_ms = [turn["queue_time_s"] * 1e3 for turn in measured if turn.get("queue_time_s") is not None]
    result = {
        "turns": len(measured), "sessions": len({turn["session"] for turn in measured}),
        "censored": len(measured) - len(done),
        "ttft_s": five([m["ttft_s"] for _, m in done]), "tpot_s": five([m["tpot_s"] for _, m in done
                                                                         if m["tpot_s"] is not None]),
        "norm_s": five([m["norm_s"] for _, m in done]), "e2e_s": five([m["e2e_s"] for _, m in done]),
        "tbt_s": five(gaps),
        "ttft_p90_s": percentile([m["ttft_s"] for _, m in done], 90),
        "gap_p99_s": percentile(gaps, 99), "gap_p999_s": percentile(gaps, 99.9),
        "turn_gap_max_p50_s": percentile([m["gap_max_s"] for _, m in done], 50),
        "turn_gap_max_p99_s": percentile([m["gap_max_s"] for _, m in done], 99),
        "attainment": {target["name"]: (sum(meets(turn, m, target, t_dec_s) for turn, m in rows) / len(rows)
                                        if rows else None) for target in targets},
        "output_tokens_per_s": tokens_in_window / run["measured_s"],
        "new_tokens_per_s": sum(turn["new_tokens"] for turn in measured) / run["measured_s"],
        "hit_share": (sum(context_hit(turn) for turn in later_turns) / len(later_turns)) if later_turns else None,
        "retractions": sum(turn.get("retractions") or 0 for turn in turns),
        "queue_ms": five(queue_ms),
        "t_dec_s": t_dec_s,
    }
    return result


# ----------------------------------------------------------------------------------------------- the delayers' holds


# The release at SGLang's max_delay_passes, at ATOM's ttft_max_ticks, at sarathi-tcp-slo's TTFT objective.
DELAY_CAP_REASONS = {"wait_timeout", "ttft", "deadline"}


def prefill_holds(decisions: list[dict]) -> list[dict]:
    """The holds in a delayer's decisions (the step log's delayer_decision records of one replica, every replica's being
    the same, one per scheduling pass, in order): each run of consecutive held passes, {start_ns, the first one's
    decision; end_ns, the decision that ended it; passes, the held ones; interval_passes, those of ATOM's decode interval,
    which its tick cap does not count; reason, the ending decision's: what released
    the prefill, or "" if no replica had one left}. A hold the log ends in is left out."""
    holds, start_ns, passes, interval_passes = [], None, 0, 0
    for decision in decisions:
        if not decision["allow"]:
            start_ns = decision["time_ns"] if start_ns is None else start_ns
            passes += 1
            interval_passes += decision["reason"] == "interval"
        elif start_ns is not None:
            holds.append({"start_ns": start_ns, "end_ns": decision["time_ns"], "passes": passes,
                          "interval_passes": interval_passes, "reason": decision["reason"]})
            start_ns, passes, interval_passes = None, 0, 0
    return holds


def overlap_ms(holds: list[dict], ends_ns: list[int], start_ns: float, end_ns: float) -> float:
    """The time of [start_ns, end_ns) spent in holds (disjoint, in order; ends_ns their ends), in ms."""
    total_ns = 0
    for hold in holds[bisect.bisect_right(ends_ns, start_ns):]:
        if hold["start_ns"] >= end_ns:
            break
        total_ns += min(hold["end_ns"], end_ns) - max(hold["start_ns"], start_ns)
    return total_ns / 1e6


def turn_holds_ms(holds: list[dict], turns: list[dict], run: dict,
                  first_chunk_ns: dict[str, int] | None) -> dict[str, float]:
    """rid → the time held between the turn's issue and its first token (delay_metrics' turn_held_ms), over the measured
    turns that completed."""
    ends_ns = [hold["end_ns"] for hold in holds]
    held = {}
    for turn in turns:
        if turn["phase"] != "measured" or censored(turn):
            continue
        issue_ns = run["start_ns"] + turn["issue_us"] * 1000
        until_ns = issue_ns + turn["token_us"][0] * 1000
        if first_chunk_ns is not None:
            if turn["rid"] not in first_chunk_ns:
                continue
            until_ns = min(until_ns, first_chunk_ns[turn["rid"]])
        held[turn["rid"]] = overlap_ms(holds, ends_ns, issue_ns, until_ns)
    return held


def delay_metrics(decisions: list[dict], turns: list[dict], run: dict, first_chunk_ns: dict[str, int] | None) -> dict:
    """The realized delay of a run's delayer, over the holds begun in its measured window [warmup_end_ns,
    measured_end_ns): decisions, the window's passes; holds; hold_passes and hold_ms (five) per hold; ms_per_held_pass,
    Σ ms / Σ passes; interval_share, the held passes that were ATOM's decode interval's; held_share of the window's time; released, {reason: holds}; cap_share, the holds that reached the
    policy's cap.
    turn_held_ms (five): per measured turn that completed, the time held between its issue and its first token, that is
    the delay the policy put in its TTFT (an upper bound: a replica without room would have kept it waiting anyway).
    first_chunk_ns, {rid: launch of its first chunk}, for SGLang's delayer: it holds admissions only, and a prefill
    whose first chunk ran goes on whatever the decision, so its turn counts holds up to that launch. None for ATOM's and
    sarathi-tcp-slo, which hold the next chunks too."""
    start_ns, end_ns = run["warmup_end_ns"], run["measured_end_ns"]
    in_window = sum(start_ns <= decision["time_ns"] < end_ns for decision in decisions)
    every_hold = prefill_holds(decisions)
    ends_ns = [hold["end_ns"] for hold in every_hold]
    holds = [hold for hold in every_hold if start_ns <= hold["start_ns"] < end_ns]
    passes = [hold["passes"] for hold in holds]
    hold_ms = [(hold["end_ns"] - hold["start_ns"]) / 1e6 for hold in holds]
    return {"decisions": in_window, "holds": len(holds), "hold_passes": five(passes), "hold_ms": five(hold_ms),
            "ms_per_held_pass": sum(hold_ms) / sum(passes) if holds else None,
            "interval_share": sum(hold["interval_passes"] for hold in holds) / sum(passes) if holds else None,
            "held_share": overlap_ms(every_hold, ends_ns, start_ns, end_ns) * 1e6 / (end_ns - start_ns),
            "released": dict(Counter(hold["reason"] or "none left" for hold in holds).most_common()),
            "cap_share": sum(hold["reason"] in DELAY_CAP_REASONS for hold in holds) / len(holds) if holds else None,
            "turn_held_ms": five(list(turn_holds_ms(every_hold, turns, run, first_chunk_ns).values()))}


# ----------------------------------------------------------------------------------------------- the load


OVERLOAD = {"pile_up": 0.25, "backlog": 10, "sample_s": 10.0}   # e3.yaml analysis.overload, where a config has none


def least_squares_slope(values: list[float]) -> float:
    """The slope of values against their index; 0 for fewer than 2."""
    n = len(values)
    if n < 2:
        return 0.0
    middle, mean = (n - 1) / 2, statistics.fmean(values)
    return sum((index - middle) * (value - mean) for index, value in enumerate(values)) / (n * (n * n - 1) / 12)


def session_spans(turns: list[dict], sessions: dict[int, Session]) -> dict[int, tuple[float, float]]:
    """session → (its arrival, its last planned turn's end; inf if the replay stopped before that), in s from the run's
    start. sessions: pool_index → sessions.Session, as E3 replays it."""
    spans = {}
    for turn in turns:
        end = math.inf
        if turn["turn"] == len(sessions[turn["pool_index"]].turns) - 1 and not censored(turn):
            end = (turn["issue_us"] + turn["token_us"][-1]) * US
        arrival, known = spans.get(turn["session"], (turn["arrival_s"], math.inf))
        spans[turn["session"]] = (arrival, min(end, known))
    return spans


def active_sessions(spans: dict[int, tuple[float, float]], start_s: float, end_s: float, sample_s: float) -> list[int]:
    """The active sessions (arrived, not ended) every sample_s of [start_s, end_s)."""
    return [sum(arrival <= start_s + index * sample_s < end for arrival, end in spans.values())
            for index in range(int((end_s - start_s) / sample_s + 1e-9))]


def constant_pace_spans(turns: list[dict], sessions: dict[int, Session],
                        before_s: float) -> dict[int, tuple[float, float]]:
    """session_spans if every turn had the median TTFT and TPOT of the turns that ended in the run's first before_s (of
    the whole run if none did): what the run's draw of sessions does by itself to the active sessions."""
    ended = [turn for turn in turns if not censored(turn)]
    early = [turn for turn in ended if (turn["issue_us"] + turn["token_us"][-1]) * US < before_s] or ended
    if not early:
        return {}
    values = [turn_metrics(turn) for turn in early]
    ttft_s = statistics.median(value["ttft_s"] for value in values)
    tpot_s = statistics.median([value["tpot_s"] for value in values if value["tpot_s"] is not None] or [0.0])
    spans = {}
    for turn in turns:
        if turn["session"] not in spans:
            planned = sessions[turn["pool_index"]].turns
            spans[turn["session"]] = (turn["arrival_s"], turn["arrival_s"] + sum(
                ttft_s + (one.output_tokens - 1) * tpot_s + one.idle_s for one in planned))
    return spans


def waiting_requests(engine_dir: Path, at_ns: int) -> int | None:
    """The requests waiting for admission on every replica at at_ns: the step log's, at the last forward each replica
    had finished by then. None without a step log."""
    last = {}
    for path in Path(engine_dir).glob("plugin_logs/steplog/rank*.jsonl"):
        with path.open() as source:
            for line in source:
                if '"record": "step"' not in line:
                    continue
                row = json.loads(line)
                if row["result_ns"] > at_ns:
                    break
                last[path.name] = row.get("waiting_requests") or 0
    return sum(last.values()) if last else None


def load_metrics(turns: list[dict], run: dict, sessions: dict[int, Session], backlog: int | None,
                 overload: dict | None = None) -> dict:
    """Whether the engine held the run's load, without a latency target. It did not if either holds (limits: e3.yaml
    analysis.overload):
    - pile_up, the share of the sessions started that pile up: the slope of the active sessions over the measured window,
      minus that of the same sessions at a constant pace, the run's own during its warm-up (constant_pace_spans), over λ.
      ~0 when the turns keep their pace, whatever the sessions drawn; raw_pile_up, the slope alone over λ, is the
      simulator's (thunderagent-replay's experiments/session_capacity.py), which needs hours for the draw to average out;
    - backlog, the requests waiting for admission when the window closes.
    active_start, active_end: the mean active sessions over the window's first and last third."""
    limits = overload or OVERLOAD
    start_s, end_s, sample_s = run["warmup_s"], run["warmup_s"] + run["measured_s"], limits["sample_s"]
    samples = active_sessions(session_spans(turns, sessions), start_s, end_s, sample_s)
    paced = active_sessions(constant_pace_spans(turns, sessions, start_s), start_s, end_s, sample_s)
    per_session = 1 / (sample_s * run["rate"])   # samples' slope, sessions a sample → share of the sessions started
    raw_pile_up = least_squares_slope(samples) * per_session
    pile_up = raw_pile_up - least_squares_slope(paced) * per_session
    third = max(1, len(samples) // 3)
    return {"active_start": statistics.fmean(samples[:third]) if samples else None,
            "active_end": statistics.fmean(samples[-third:]) if samples else None,
            "pile_up": pile_up, "raw_pile_up": raw_pile_up, "backlog": backlog,
            "overloaded": pile_up > limits["pile_up"] or (backlog or 0) > limits["backlog"]}


# ----------------------------------------------------------------------------------------------- the λ search


def search_state(history: list[tuple[float, float]], search: dict, attainment: float) -> dict:
    """The pilot's search after history, [(λ, value)] in run order, a λ met if its value reaches `attainment` (e3.yaml
    pilot's loads search): the value is 1 for a λ the engine held and 0 for an overloaded one (criterion overload), or
    the strict target's attainment (E4's pilot): next, the next λ to run or None when done; bracket, (lo, hi) once a λ
    was met and a higher one was not; outcome: running, bracketed, below_min (no λ met it down to min_rate), above_max (every λ met it up
    to max_rate)."""
    if not history:
        return {"next": search["start"], "bracket": None, "outcome": "running"}
    met = [rate for rate, value in history if value >= attainment]
    missed = [rate for rate, value in history if value < attainment]
    if not missed:
        rate = max(met) * search["factor"]
        return ({"next": None, "bracket": None, "outcome": "above_max"} if rate > search["max_rate"] * (1 + 1e-9)
                else {"next": rate, "bracket": None, "outcome": "running"})
    lowest_missed = min(missed)
    below = [rate for rate in met if rate < lowest_missed]
    if not below:
        rate = lowest_missed / search["factor"]
        return ({"next": None, "bracket": None, "outcome": "below_min"} if rate < search["min_rate"] * (1 - 1e-9)
                else {"next": rate, "bracket": None, "outcome": "running"})
    bracket = (max(below), lowest_missed)

    def bracketed(points: list[tuple[float, float]]) -> bool:
        misses = [rate for rate, value in points if value < attainment]
        return bool(misses) and any(value >= attainment and rate < min(misses) for rate, value in points)

    first_bracketed = next(index for index in range(len(history)) if bracketed(history[:index + 1]))
    bisections = len(history) - 1 - first_bracketed
    if bisections < search["bisection_steps"]:
        return {"next": math.sqrt(bracket[0] * bracket[1]), "bracket": bracket, "outcome": "running"}
    return {"next": None, "bracket": bracket, "outcome": "bracketed"}


def crossing_rate(points: list[tuple[float, float]], attainment: float) -> float | None:
    """Where attainment against λ, points [(λ, attainment)], last crosses `attainment` going up in λ: log-linear
    between the highest λ that meets it below the lowest that misses it and that one; None without such a pair (all
    meet: Γ above the range; none: below)."""
    met = [(rate, value) for rate, value in points if value is not None and value >= attainment]
    missed = [(rate, value) for rate, value in points if value is not None and value < attainment]
    if not met or not missed:
        return None
    hi_rate, hi_value = min(missed)
    below = [(rate, value) for rate, value in met if rate < hi_rate]
    if not below:
        return None
    lo_rate, lo_value = max(below)
    fraction = (lo_value - attainment) / (lo_value - hi_value) if lo_value != hi_value else 0.5
    return math.exp(math.log(lo_rate) + fraction * (math.log(hi_rate) - math.log(lo_rate)))


# ----------------------------------------------------------------------------------------------- paired bootstrap


BOOTSTRAP_STATISTICS = ("attainment", "ttft_p90_s", "gap_p99_s")


def bootstrap_samples(turns: list[dict], sessions: list[int], target: dict, t_dec_s: float) -> dict:
    """A run's measured turns as the bootstrap's arrays, each value with its session's index in sessions:
    attainment (each turn: 1 if it meets target, else 0), ttft_p90_s (each completed turn's TTFT), gap_p99_s (every gap
    of the completed turns), each sorted by value."""
    import numpy
    index = {session: position for position, session in enumerate(sessions)}
    samples = {name: ([], []) for name in BOOTSTRAP_STATISTICS}
    for turn in turns:
        if turn["phase"] != "measured":
            continue
        position, metrics = index[turn["session"]], turn_metrics(turn)
        samples["attainment"][0].append(float(meets(turn, metrics, target, t_dec_s)))
        samples["attainment"][1].append(position)
        if not censored(turn):
            samples["ttft_p90_s"][0].append(metrics["ttft_s"])
            samples["ttft_p90_s"][1].append(position)
            gaps = turn_gaps_s(turn)
            samples["gap_p99_s"][0].extend(gaps)
            samples["gap_p99_s"][1].extend([position] * len(gaps))
    arrays = {}
    for name, (values, owners) in samples.items():
        values, owners = numpy.asarray(values, dtype=float), numpy.asarray(owners, dtype=int)
        order = numpy.argsort(values, kind="stable")
        arrays[name] = (values[order], owners[order])
    return arrays


def weighted_statistic(name: str, values, owners, counts) -> float | None:
    """The statistic over values whose sessions are drawn counts[session] times: the weighted mean (attainment) or
    the weighted inverted-CDF percentile (90th for TTFT, 99th for gaps)."""
    import numpy
    weights = counts[owners]
    total = weights.sum()
    if total == 0:
        return None
    if name == "attainment":
        return float((values * weights).sum() / total)
    q = 0.90 if name == "ttft_p90_s" else 0.99
    return float(values[numpy.searchsorted(numpy.cumsum(weights), q * total)])


def paired_bootstrap(turns_a: list[dict], turns_b: list[dict], target: dict, t_dec_s: float, resamples: int,
                     seed: int) -> dict[str, tuple[float, float, float] | None]:
    """Per statistic of BOOTSTRAP_STATISTICS, (b - a, its 95% interval's low and high) by a paired bootstrap over
    sessions: the sessions measured in either run (one seed draws the same sessions), resampled with replacement, the
    same draw for both runs; the percentiles are inverted-CDF ones here. None where a statistic is undefined."""
    import numpy
    sessions = sorted({turn["session"] for turn in [*turns_a, *turns_b] if turn["phase"] == "measured"})
    if not sessions:
        return {name: None for name in BOOTSTRAP_STATISTICS}
    a = bootstrap_samples(turns_a, sessions, target, t_dec_s)
    b = bootstrap_samples(turns_b, sessions, target, t_dec_s)
    rng = numpy.random.default_rng(seed)
    draws = [numpy.bincount(rng.integers(0, len(sessions), len(sessions)), minlength=len(sessions))
             for _ in range(resamples)]
    ones = numpy.ones(len(sessions), dtype=int)
    result = {}
    for name in BOOTSTRAP_STATISTICS:
        point_a, point_b = weighted_statistic(name, *a[name], ones), weighted_statistic(name, *b[name], ones)
        if point_a is None or point_b is None:
            result[name] = None
            continue
        differences = [value_b - value_a for counts in draws
                       if (value_a := weighted_statistic(name, *a[name], counts)) is not None
                       and (value_b := weighted_statistic(name, *b[name], counts)) is not None]
        result[name] = ((point_b - point_a, percentile(differences, 2.5), percentile(differences, 97.5))
                        if differences else None)
    return result
