"""E4's metrics of one run (H4), from its turn records (run.py), and its servers' logs: the prefill servers' pd_log and
every server's step log. CPU only; numpy. Every time is the host's monotonic clock, shared by the client and the servers.

The prefill pool's work (`prefill_requests`): a request reaches its prefill server at the time of its arrival record, with w
tokens to compute: its prompt less what the cache held when its first chunk was launched; each chunk leaves the queue when
its forward's result is processed. Q_P(t), in tokens, is what has arrived at the pool and is not computed yet, the requests
being computed included; in requests, the number of requests with tokens left. Both are exact step functions of t, sampled
every sample_s over the measured window (`queue_statistics`):
- cv = standard deviation / mean; cv_detrended, the same around the window's linear trend (the closed loop's sessions
  still accumulate after the warm-up, and a trend is not a fluctuation); drift = mean over the window's second half /
  its first half;
- p99/p50 (None if the median is 0), empty, the share of samples at 0, and the autocorrelation at the lags asked.

Did the pool hold the load (`growth`, `offered_load`): growth, Q_P at the window's end less at its start, over the tokens
that reached the pool in it (0 if the pool keeps up, 1 - 1/load for an open stream past its capacity). The offered load, the
tokens that reached the pool in the window over those its servers would compute in it at their pace while they have work
left (waits for the decode server's KV included, so the decode pool's capacity too): from 1 on the queue has no steady state
and its CV depends on the window's length. An open stream, the Poisson control included, then piles up; the closed loop does
not, as its sessions wait for their answers. So the ratio of their CVs says nothing of H4 there (`verdict`: past capacity).

Arrivals (`dispersion`): N(w), the tokens reaching the pool in a window of length w; D(w) = Var N(w) / E N(w), over windows
sliding by min(w, 1 s). Independent Poisson arrivals of work X have D(w) = E[X²] / E[X] at every w, which depends on the sizes
alone: D_rel(w) = D(w) / (E[X²] / E[X]) is 1 for them, above 1 for clustered arrivals.

Demand (`ratio_statistics`): r*(w), the prefill share of the GPUs that would match a window's demand, is s_P N(w) /
(s_P N(w) + s_D M(w)), M(w) the output tokens asked for by the requests arriving in it, s_P and s_D the GPU seconds per token
computed and per token decoded (unit_costs' over the campaign). A static share r misses a window if |r - r*| > tolerance r*.
Windows without arrivals have no r*.

Chance (`control_noise`): the CV of a few minutes of a queue is itself random, the more so the higher the load. The standard
deviation of the CV ratio of two Poisson controls of the same requests, from redrawing their arrivals through a model of the
pool: each server first come, first served at the run's measured tokens per busy second. A closed/poisson ratio within about
twice this of 1 is what two controls would give.

The round trip (`round_trip`): per later turn of a session, recomputed = the tokens computed beyond its P new ones (the
previous output, and whatever was evicted), which a colocated server's cache would hold; sent, the bytes of its KV moved to
the decode server, none when colocated.
"""
import json
import math
import random
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from agentic_prefill.e2.summarize import percentile

NS = 1_000_000_000
GIB_IN_MIB = 1024
STAGES = {   # a request's stages on its prefill server: from one stamp of pd_log's done record to another
    "bootstrap": ("bootstrap_entry_ns", "wait_entry_ns"),       # its decode server allocating its KV
    "waiting": ("wait_entry_ns", "forward_entry_ns"),
    "prefill": ("forward_entry_ns", "prefill_finished_ns"),
    "transfer": ("prefill_finished_ns", "transfer_finished_ns"),
}


@dataclass
class PrefillRequest:
    """One request at its prefill server."""
    rid: str
    server: int
    arrival_ns: int
    prompt_tokens: int
    work_tokens: int                             # to compute: the prompt less its cache hit
    output_tokens: int
    turn: dict
    chunks: list = field(default_factory=list)   # (its result's time, tokens), in order
    done: dict | None = None                     # pd_log's done record


def read_log(path: Path) -> list[dict]:
    """A plugin log's records; the last line of a killed server may be cut."""
    records = []
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def prefill_requests(turns: list[dict], pd_logs: list[list[dict]], step_logs: list[list[dict]]) -> list[PrefillRequest]:
    """Every request of the run that reached its prefill server, by arrival. pd_logs, step_logs: one per prefill server.
    Its cache hit is its first chunk's prefix; one aborted before any chunk counts its expected hit."""
    by_rid = {turn["rid"]: turn for turn in turns}
    requests: dict[str, PrefillRequest] = {}
    for server, log in enumerate(pd_logs):
        for record in log:
            turn = by_rid.get(record.get("rid"))
            if turn is None:
                continue
            if record["record"] == "arrival":
                prompt = record["prompt_tokens"]
                requests[record["rid"]] = PrefillRequest(record["rid"], server, record["time_ns"], prompt,
                                                         prompt - turn["expected_hit"], turn["output_tokens"], turn)
            elif record["record"] == "done" and record["rid"] in requests:
                requests[record["rid"]].done = record
    for log in step_logs:
        for row in log:
            if row.get("record") != "step":
                continue
            for chunk in row["chunks"]:
                request = requests.get(chunk["rid"])
                if request is not None:
                    if not request.chunks:
                        request.work_tokens = request.prompt_tokens - chunk["prefix_tokens"]
                    request.chunks.append((row["result_ns"], chunk["chunk_tokens"]))
    return sorted(requests.values(), key=lambda request: request.arrival_ns)


# ----------------------------------------------------------------------------------------------- Q_P(t)


def queue_series(requests: list[PrefillRequest], start_ns: int, end_ns: int, sample_s: float):
    """Q_P(t) at start_ns, start_ns + sample_s, ... < end_ns: (tokens, requests), two arrays."""
    import numpy
    events = []   # (time, tokens, requests)
    for request in requests:
        events.append((request.arrival_ns, request.work_tokens, 1))
        left = request.work_tokens
        for result_ns, tokens in request.chunks:
            left -= tokens
            events.append((result_ns, -tokens, -1 if left <= 0 else 0))
    events.sort()
    samples = numpy.arange(start_ns, end_ns, round(sample_s * NS), dtype=numpy.int64)
    if not events:
        return numpy.zeros(len(samples)), numpy.zeros(len(samples))
    times, tokens, counts = (numpy.array(column, dtype=numpy.int64) for column in zip(*events))
    at = numpy.searchsorted(times, samples, side="right")
    return tuple(numpy.concatenate([[0], numpy.cumsum(column)])[at].astype(float) for column in (tokens, counts))


def autocorrelation(series, lag: int) -> float | None:
    """The series' autocorrelation at a lag in samples; None for a constant series or a lag past half its length."""
    if lag <= 0 or 2 * lag > len(series):
        return None
    centred = series - series.mean()
    variance = float((centred ** 2).mean())
    return float((centred[:-lag] * centred[lag:]).mean()) / variance if variance > 0 else None


def queue_statistics(series, sample_s: float, lags_s: list[float]) -> dict:
    """A sampled queue's statistics (module docstring); the ratios are None for a queue always empty."""
    import numpy
    mean, half = float(series.mean()), len(series) // 2
    positions = numpy.arange(len(series))
    trend = numpy.polyval(numpy.polyfit(positions, series, 1), positions) if len(series) > 2 else mean
    p50, p99 = (float(numpy.percentile(series, q)) for q in (50, 99))
    first, second = float(series[:half].mean()) if half else 0.0, float(series[half:].mean())
    return {"mean": mean, "cv": float(series.std()) / mean if mean > 0 else None,
            "cv_detrended": float((series - trend).std()) / mean if mean > 0 else None,
            "p50": p50, "p99": p99, "p99_over_p50": p99 / p50 if p50 > 0 else None,
            "empty": float((series <= 0).mean()), "drift": second / first if first > 0 else None,
            "autocorrelation": {f"{lag:g}": autocorrelation(series, round(lag / sample_s)) for lag in lags_s}}


def growth(requests: list[PrefillRequest], series, start_ns: int, end_ns: int) -> dict:
    """growth (module docstring), from the window's Q_P(t) in tokens; demand, the tokens reaching the pool per second in the
    window's second half over its first half. None without arrivals."""
    middle_ns = (start_ns + end_ns) // 2
    halves = [sum(request.work_tokens for request in requests if begin <= request.arrival_ns < end)
              for begin, end in ((start_ns, middle_ns), (middle_ns, end_ns))]
    arrived = sum(halves)
    return {"growth": float(series[-1] - series[0]) / arrived if arrived else None,
            "demand": halves[1] / halves[0] if halves[0] else None}


def offered_load(requests: list[PrefillRequest], start_ns: int, end_ns: int) -> float | None:
    """The window's offered load (module docstring); None if nothing was computed in it. A server without work in it is left
    out of the capacity."""
    by_server = {}
    for request in requests:   # by arrival
        by_server.setdefault(request.server, []).append(request)
    arrived, capacity = 0, 0.0
    for members in by_server.values():
        computed, occupied_ns, until_ns = 0, 0, start_ns
        for request in members:
            arrived += request.work_tokens if start_ns <= request.arrival_ns < end_ns else 0
            computed += sum(tokens for result_ns, tokens in request.chunks if start_ns <= result_ns < end_ns)
            done = sum(tokens for _, tokens in request.chunks) >= request.work_tokens
            leaves_ns = min(request.chunks[-1][0] if done and request.chunks else end_ns, end_ns)   # aborted: never
            occupied_ns += max(0, leaves_ns - max(request.arrival_ns, until_ns))
            until_ns = max(until_ns, leaves_ns)
        if occupied_ns:
            capacity += computed * (end_ns - start_ns) / occupied_ns
    return arrived / capacity if capacity else None


def control_noise(requests: list[PrefillRequest], bounds_ns: tuple[int, int, int], tokens_per_s: float, sample_s: float,
                  draws: int, seed: int) -> float | None:
    """The standard deviation of ln(CV / CV') between two Poisson controls (module docstring), about that of their ratio.
    bounds_ns: the run's start, its warm-up's end and its window's end; the requests of each part are redrawn within it, in
    their order, as run.py's control draws them. None if a drawn queue stays empty."""
    rng, logs = random.Random(f"e4-noise-{seed}"), []
    parts = [(begin, end, [request for request in requests if begin <= request.arrival_ns < end])
             for begin, end in zip(bounds_ns, bounds_ns[1:])]
    for _ in range(draws):
        free_ns, drawn = {}, []
        for begin, end, members in parts:
            for request, arrival_ns in zip(members, sorted(rng.randrange(begin, end) for _ in members)):
                finish_ns = max(arrival_ns, free_ns.get(request.server, 0)) + round(request.work_tokens / tokens_per_s * NS)
                free_ns[request.server] = finish_ns
                drawn.append(PrefillRequest(request.rid, request.server, arrival_ns, request.prompt_tokens,
                                            request.work_tokens, request.output_tokens, request.turn,
                                            [(finish_ns, request.work_tokens)]))
        series, _ = queue_series(drawn, bounds_ns[1], bounds_ns[2], sample_s)
        if series.mean() <= 0:
            return None
        logs.append(math.log(float(series.std() / series.mean())))
    return statistics.stdev(logs) * math.sqrt(2)


def stage_means(requests: list[PrefillRequest], start_ns: int, end_ns: int) -> dict:
    """The mean number of requests in each stage over the window (STAGES), from the requests with a done record."""
    totals = dict.fromkeys(STAGES, 0)
    for request in requests:
        for stage, (begin, end) in STAGES.items():
            if request.done and request.done[begin] and request.done[end]:
                totals[stage] += max(0, min(request.done[end], end_ns) - max(request.done[begin], start_ns))
    return {stage: total / (end_ns - start_ns) for stage, total in totals.items()}


# ----------------------------------------------------------------------------------------------- arrivals and demand


def window_sums(requests: list[PrefillRequest], start_ns: int, end_ns: int, width_s: float):
    """(work tokens, output tokens) of the requests arriving in each window of width_s within [start_ns, end_ns), the
    windows sliding by min(width_s, 1 s): two arrays, empty if the width does not fit."""
    import numpy
    width, step = round(width_s * NS), round(min(width_s, 1.0) * NS)
    starts = numpy.arange(start_ns, end_ns - width + 1, step, dtype=numpy.int64)
    times = numpy.array([request.arrival_ns for request in requests], dtype=numpy.int64)
    sums = []
    for values in ([request.work_tokens for request in requests], [request.output_tokens for request in requests]):
        cumulative = numpy.concatenate([[0], numpy.cumsum(numpy.array(values, dtype=numpy.int64))])
        sums.append((cumulative[numpy.searchsorted(times, starts + width)]
                     - cumulative[numpy.searchsorted(times, starts)]).astype(float))
    return tuple(sums)


def dispersion(requests: list[PrefillRequest], start_ns: int, end_ns: int, widths_s: list[float]) -> dict:
    """Per w: D(w), in tokens, and D_rel(w) (module docstring); None where no window fits or nothing arrived."""
    sizes = [request.work_tokens for request in requests if start_ns <= request.arrival_ns < end_ns]
    independent = sum(size ** 2 for size in sizes) / sum(sizes) if sum(sizes) else None
    result = {}
    for width in widths_s:
        work, _ = window_sums(requests, start_ns, end_ns, width)
        value = float(work.var() / work.mean()) if len(work) > 1 and work.mean() > 0 else None
        result[f"{width:g}"] = {"D": value, "D_rel": value / independent if value is not None and independent else None,
                                "windows": len(work)}
    return result


def ratio_statistics(requests: list[PrefillRequest], start_ns: int, end_ns: int, widths_s: list[float],
                     prefill_cost_s: float, decode_cost_s: float, static_share: float, tolerance: float) -> dict:
    """Per w: r*(w)'s p10, p50 and p90; own_miss, the share of windows the cluster's share static_share misses; best_share
    and best_miss, the static share (of 0.01 to 0.99) that misses the fewest, and what it still misses."""
    import numpy
    result = {}
    for width in widths_s:
        work, output = window_sums(requests, start_ns, end_ns, width)
        prefill, total = prefill_cost_s * work, prefill_cost_s * work + decode_cost_s * output
        wanted = prefill[total > 0] / total[total > 0]
        if not len(wanted):
            result[f"{width:g}"] = None
            continue
        shares = numpy.arange(1, 100) / 100
        misses = (numpy.abs(shares[:, None] - wanted[None, :]) > tolerance * wanted[None, :]).mean(axis=1)
        best = int(misses.argmin())
        result[f"{width:g}"] = {
            "p10": float(numpy.percentile(wanted, 10)), "p50": float(numpy.percentile(wanted, 50)),
            "p90": float(numpy.percentile(wanted, 90)), "windows": len(wanted),
            "own_miss": float((numpy.abs(static_share - wanted) > tolerance * wanted).mean()),
            "best_share": float(shares[best]), "best_miss": float(misses[best])}
    return result


def server_load(step_log: list[dict], start_ns: int, end_ns: int) -> dict:
    """A replica's load over the forwards launched in the window: busy, the share of it with a forward on the GPU (the device
    timer's); prefill_tokens and decode_tokens, computed in them; batch, the mean decodes per forward that had any."""
    gpu_ms = {row["forward_ct"]: row["gpu_ms"] for row in step_log if row.get("record") == "device_time"}
    rows = [row for row in step_log if row.get("record") == "step" and start_ns <= row["launch_ns"] < end_ns]
    decoding = [row["decodes"] for row in rows if row["decodes"]]
    return {"busy": sum(gpu_ms.get(row["forward_ct"], 0.0) for row in rows) * 1e6 / (end_ns - start_ns),
            "prefill_tokens": sum(chunk["chunk_tokens"] for row in rows for chunk in row["chunks"]),
            "decode_tokens": sum(decoding), "batch": statistics.fmean(decoding) if decoding else 0.0}


def unit_costs(loads: list[dict]) -> dict:
    """s_P and s_D, GPU seconds per token (module docstring), from every run's pool loads, each {prefill_gpu_s,
    prefill_tokens, decode_gpu_s, decode_tokens}: s_P over all of them, as a prefill token's cost barely depends on the
    load; s_D the least of the runs', the largest batches', since a decode pool short of requests is busy all the same."""
    prefill_tokens = sum(load["prefill_tokens"] for load in loads)
    decode = [load["decode_gpu_s"] / load["decode_tokens"] for load in loads if load["decode_tokens"]]
    return {"prefill_s": sum(load["prefill_gpu_s"] for load in loads) / prefill_tokens if prefill_tokens else None,
            "decode_s": min(decode) if decode else None}


# ----------------------------------------------------------------------------------------------- the round trip


def round_trip(requests: list[PrefillRequest]) -> dict:
    """The later turns' extra cost (module docstring), over the measured turns whose KV was sent: n; new, recomputed and
    previous_output tokens per turn (means); recomputed_share, of all the tokens computed; sent_gib, the bytes sent per turn
    (mean, p99); decode_held, the share of the prompt the decode server had kept; transfer_ms, from the end of the prefill
    to the KV's arrival (p50, p99), and gib_s_rank, the median rate per GPU."""
    later = [request for request in requests if request.turn["phase"] == "measured" and request.turn["turn"] > 0
             and request.done and request.done["status"] == "sent"]
    if not later:
        return {"n": 0}
    computed = [request.done["prompt_tokens"] - request.done["cached_tokens"] for request in later]
    recomputed = [max(0, work - request.turn["new_tokens"]) for work, request in zip(computed, later)]
    sent = [request.done["transfer_mb_rank"] * request.done["attn_tp_size"] / GIB_IN_MIB for request in later]
    tail_ms = [(request.done["transfer_finished_ns"] - request.done["prefill_finished_ns"]) / 1e6 for request in later
               if request.done["transfer_finished_ns"] and request.done["prefill_finished_ns"]]
    return {"n": len(later), "new": statistics.fmean(request.turn["new_tokens"] for request in later),
            "recomputed": statistics.fmean(recomputed), "recomputed_share": sum(recomputed) / max(1, sum(computed)),
            "previous_output": statistics.fmean(request.turn["previous_output_tokens"] for request in later),
            "sent_gib": statistics.fmean(sent), "sent_gib_p99": percentile(sent, 99),
            "decode_held": sum(request.done["decode_prefix_tokens"] for request in later)
            / sum(request.done["prompt_tokens"] for request in later),
            "transfer_ms_p50": percentile(tail_ms, 50), "transfer_ms_p99": percentile(tail_ms, 99),
            "gib_s_rank": percentile([request.done["transfer_gb_s_rank"] for request in later], 50)}


def past_capacity(load: float | None) -> bool:
    return load is not None and load >= 1


def verdict(closed_cv: float | None, control_cv: float | None, within: float,
            control_load: float | None = None) -> tuple[float | None, str]:
    """The closed loop's CV over the Poisson control's, and what it says of H4: supported above 1 + within, falsified within
    it, opposite below 1 - within; nothing where the control's offered load is past capacity (module docstring)."""
    if closed_cv is None or not control_cv:
        return None, "no queue"
    ratio = closed_cv / control_cv
    if past_capacity(control_load):
        return ratio, "past capacity"
    if math.isclose(ratio, 1.0, abs_tol=within):
        return ratio, "falsified"
    return ratio, "supported" if ratio > 1 else "opposite"
