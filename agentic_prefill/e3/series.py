"""E3's latencies and trajectory metrics over a run's time, from its turn log (run.py's turns/<run>.jsonl.gz).
summarize.py writes them beside summary.txt: requests.csv, a row per turn (turn_rows), and series.csv, a row per run and
time (curves). CPU only; needs numpy. Times in s from the run's start (the client's clock), named _s; durations in ms.

A turn is a request, and a thought of its session's trajectory (trajectories.py: p, p*, P, P*). Here every turn issued
before the measured window closes counts, the warm-up's too, so that a curve shows how the run got where it is; and P is
summed from each session's first thought, also for the sessions that arrived in the warm-up (thoughts.csv leaves those
blank: it keeps the window's trajectories only). A warm-up turn is served like any other: only its issue follows the
reference schedule.

The curves are taken at POINTS times s over trailing windows (s - w, s], w = WINDOW_SHARE of the run (its warm-up and its
window: 60 s of 20 min; the simulator's recent_* views take 1% of runs of hours), nothing where fewer than MIN_SAMPLES
samples fall in the window:
- by the turns' issue: tpot and e2e, the median over the turns issued in the window that completed. A turn is placed
  where it entered the system, so a slow one shows when its trouble began, not when it got out;
- by the tokens' arrival: gap_mean and gap_p99, over the gaps between a turn's consecutive tokens that ended in the
  window, a gap a sample: the TPOT that the decodes see at that moment (the simulator's recent_tpot), where a turn's own
  TPOT spreads a stall over its whole decode;
- by the turns' completion, as the simulator's recent_trajectory_* views: p and p / p* (recent_trajectory_thoughts), P
  and P / P*, the thought included (recent_trajectory_cumulative), medians; the thoughts completed, and their
  trajectories;
- payload: dP / dP*, the time that every turn in the system spent in the window over the best effort it was delivered
  there: f with its first token, mu with each later one. The turns still running or waiting count, which no completed
  turn shows yet (the simulator's accrued_payload);
- p_vs_reference, P_vs_reference: by completion, the medians of p and P over the same thought's in the reference arm's
  run (same c, rate and seed: the same sessions), over the thoughts that both completed. Neither a fit nor mu enters.
"""
from collections import defaultdict

import numpy

from agentic_prefill.e3 import metrics
from agentic_prefill.e3 import trajectories

WINDOW_SHARE = 0.05
POINTS = 240
MIN_SAMPLES = 5
US = metrics.US


def turn_rows(turns: list[dict], end_s: float, stop_s: float, effort: trajectories.BestEffort) -> list[dict]:
    """A row per turn issued before end_s, sorted by issue: session, turn, phase, issue_s, its new, cached and output
    tokens, then, if it completed, done_s, ttft, tpot (None: one output token), e2e (its thought's p), f, p_star, and its
    trajectory's P and P_star with it (f and the stars None: no fit); else so_far, the time it had spent when it was cut
    off (stop_s: the run's stop), a lower bound of its e2e."""
    sessions = defaultdict(list)
    for turn in turns:
        sessions[turn["session"]].append(turn)
    rows = []
    for session, members in sessions.items():
        members.sort(key=lambda turn: turn["turn"])
        thoughts = trajectories.trajectory(members, effort)
        for position, turn in enumerate(members):
            if turn["issue_us"] is None or turn["issue_us"] * US >= end_s:
                continue
            row = {"session": session, "turn": turn["turn"], "phase": turn["phase"],
                   "issue_s": turn["issue_us"] * US, "new": turn["new_tokens"], "cached": turn["cached_tokens"],
                   "output": turn["output_tokens"]}
            if position < len(thoughts):
                thought, values = thoughts[position], metrics.turn_metrics(turn)
                known = thought["p_star"] is not None
                row |= {"done_s": row["issue_s"] + values["e2e_s"], "ttft": thought["ttft"], "e2e": thought["p"],
                        "tpot": None if values["tpot_s"] is None else values["tpot_s"] * 1e3,
                        "f": thought["f"], "p_star": thought["p_star"], "P": thought["P"] + thought["p"],
                        "P_star": thought["P_star"] + thought["p_star"] if known else None}
            else:
                cut_s = stop_s if turn.get("end_us") is None else turn["end_us"] * US
                row["so_far"] = max(0.0, cut_s - row["issue_s"]) * 1e3
            rows.append(row)
    return sorted(rows, key=lambda row: (row["issue_s"], row["session"]))


def sample_times(end_s: float) -> tuple[numpy.ndarray, float]:
    """The curves' times, and their trailing window."""
    window_s = WINDOW_SHARE * end_s
    return numpy.linspace(window_s, end_s, POINTS), window_s


def trailing(times, values, at: numpy.ndarray, window_s: float, statistic,
             least: int = MIN_SAMPLES) -> numpy.ndarray:
    """statistic of the values whose time is in (s - window_s, s], for each s of at; NaN for fewer than `least`."""
    times, values = numpy.asarray(times, float), numpy.asarray(values, float)
    order = numpy.argsort(times, kind="stable")
    times, values = times[order], values[order]
    low, high = (numpy.searchsorted(times, edge, "right") for edge in (at - window_s, at))
    return numpy.array([statistic(values[a:b]) if b - a >= least else numpy.nan for a, b in zip(low, high)])


def curves(turns: list[dict], rows: list[dict], effort: trajectories.BestEffort, at: numpy.ndarray,
           window_s: float) -> dict[str, numpy.ndarray]:
    """The module docstring's curves at the times `at`, by name; those of p* are absent without a fit."""
    done = [row for row in rows if "done_s" in row]
    decoded = [row for row in done if row["tpot"] is not None]
    finished = [row["done_s"] for row in done]
    result = {
        "tpot": trailing([row["issue_s"] for row in decoded], [row["tpot"] for row in decoded], at, window_s, numpy.median),
        "e2e": trailing([row["issue_s"] for row in done], [row["e2e"] for row in done], at, window_s, numpy.median),
        "p": trailing(finished, [row["e2e"] for row in done], at, window_s, numpy.median),
        "P": trailing(finished, [row["P"] for row in done], at, window_s, numpy.median),
        "thoughts": trailing(finished, finished, at, window_s, len, 0),
        "trajectories": trailing(finished, [row["session"] for row in done], at, window_s,
                                 lambda sessions: len(numpy.unique(sessions)), 0)}

    arrivals = [turn["issue_us"] * US + numpy.asarray(turn["token_us"], float) * US for turn in turns
                if turn["issue_us"] is not None and turn["token_us"]]
    later = numpy.concatenate([times[1:] for times in arrivals]) if arrivals else numpy.empty(0)
    gaps = numpy.concatenate([numpy.diff(times) for times in arrivals]) * 1e3 if arrivals else numpy.empty(0)
    result["gap_mean"] = trailing(later, gaps, at, window_s, numpy.mean)
    result["gap_p99"] = trailing(later, gaps, at, window_s, lambda values: numpy.percentile(values, 99))

    if effort.coefficients is not None:
        result["p_ratio"] = trailing(finished, [row["e2e"] / row["p_star"] for row in done], at, window_s, numpy.median)
        result["P_ratio"] = trailing(finished, [row["P"] / row["P_star"] for row in done], at, window_s, numpy.median)
        result["payload"] = payload_ratio(turns, later, effort, at, window_s)
    return result


def payload_ratio(turns: list[dict], later_tokens_s: numpy.ndarray, effort: trajectories.BestEffort, at: numpy.ndarray,
                  window_s: float) -> numpy.ndarray:
    """dP / dP* (module docstring) over (s - window_s, s]; NaN where nothing was delivered."""
    turns = [turn for turn in turns if turn["issue_us"] is not None]
    issue = numpy.array([turn["issue_us"] * US for turn in turns])
    end = numpy.array([(turn["issue_us"] + turn["token_us"][-1]) * US if not metrics.censored(turn)
                       else numpy.inf if turn.get("end_us") is None else turn["end_us"] * US for turn in turns])
    first = numpy.array([(turn["issue_us"] + turn["token_us"][0]) * US if turn["token_us"] else numpy.inf
                         for turn in turns])
    f = numpy.array([effort.prefill_ms(turn["new_tokens"], turn["cached_tokens"]) for turn in turns])
    tokens = numpy.sort(later_tokens_s)

    def spent(s: float) -> float:
        return float(numpy.clip(numpy.minimum(end, s) - issue, 0, None).sum()) * 1e3

    def delivered(s: float) -> float:
        return float(f[first <= s].sum()) + effort.mu_ms * int(numpy.searchsorted(tokens, s, "right"))

    added = [(spent(s) - spent(s - window_s), delivered(s) - delivered(s - window_s)) for s in at]
    return numpy.array([time / best if best > 0 else numpy.nan for time, best in added])


def against(rows: list[dict], reference: list[dict]) -> list[dict]:
    """Per thought that both runs completed (the same session and turn: the same request), its completion in the first and
    its ratios to the reference's: {done_s, session, p, P}. P over the same thoughts, its own included. No fit, no mu."""
    other = {(row["session"], row["turn"]): row for row in reference if "done_s" in row}
    return [{"done_s": row["done_s"], "session": row["session"], "p": row["e2e"] / other[key]["e2e"],
             "P": row["P"] / other[key]["P"]}
            for row in rows if "done_s" in row and (key := (row["session"], row["turn"])) in other]


def tables(runs: list[tuple[dict, dict, list[dict]]], effort: trajectories.BestEffort,
           reference_arm: str) -> dict[str, list[dict]]:
    """The rows of requests.csv and series.csv. runs: (its names {arm, c, rate, seed}, its run record, its turns)."""
    rows = {}
    for names, record, turns in runs:
        rows[tuple(names.values())] = turn_rows(turns, record["warmup_s"] + record["measured_s"],
                                                (record["stop_ns"] - record["start_ns"]) / 1e9, effort)
    series = []
    for names, record, turns in runs:
        at, window_s = sample_times(record["warmup_s"] + record["measured_s"])
        own = rows[tuple(names.values())]
        lines = curves(turns, own, effort, at, window_s)
        base = rows.get((f"{reference_arm}-c{names['c']}", *list(names.values())[1:]))
        if base is not None:
            pairs = against(own, base)
            for key in ("p", "P"):
                lines[f"{key}_vs_reference"] = trailing([pair["done_s"] for pair in pairs], [pair[key] for pair in pairs],
                                                        at, window_s, numpy.median)
        series += [{**names, "time_s": round(float(s), 3), "window_s": window_s,
                    "measured": bool(s >= record["warmup_s"]),
                    **{key: None if numpy.isnan(values[index]) else float(values[index])
                       for key, values in lines.items()}} for index, s in enumerate(at)]
    return {"requests": [{**names, **row} for names, _, _ in runs for row in rows[tuple(names.values())]],
            "series": series}
