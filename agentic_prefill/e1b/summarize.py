"""E1b's summary (PROTOCOL.md E1b): how a chunk on one replica propagates to the others' iterations, from every rank's
step log (whole runs) and the traced windows (sampled), with run.py's records. Standard library and yaml only:
    python3 -m agentic_prefill.e1b.summarize <results_dir>/<campaign>
Writes chunks.csv, injections.csv, cells.csv, barrier.csv, fits.csv, moe.csv, moe_forwards.csv and summary.txt into the
campaign directory and prints summary.txt. A window run.py did not reduce yet (a stopped driver) is reduced first, if its traces are there
(windows.py).

Every run, whatever its number m of aligned prefills, goes into moe.csv and moe_forwards.csv: the MoE phase, its router,
the pre-barrier latency and the end-to-end latency against c and m (moe_phase.py's docstring). The rest of this
docstring, the other files and the other tables are the propagation from one replica to the others: the m = 1 runs.

Sample, stated in summary.txt: the step log's part over every chunk forward of every untraced injection, on every
rank, and T_dec over each run's clean decode-only forwards (whole runs, n given); the barrier split over the traced
injection of each run, its chunk forwards inside its window, on each rank but the active one (sampled forwards, n
given), the profiler running.

Definitions, in ms; d replicas, the active rank a, the others o:
- interval_r(f) = result_ns_r[f] - result_ns_r[f-1], gpu_r(f) its device time (e1/summarize.py's).
- T_dec,r of a run: the median interval_r over its clean decode-only forwards: f in (settled_forward_ct,
  last_forward_ct] where no rank runs a chunk and rank r runs its B_r decodes, at f, f-1 and f-2, f outside the
  trace window and the trace_settle_iterations after it (the profiler, the trace's write).
- A chunk forward f on rank r: Δ_r(f) = interval_r(f) - T_dec,r if rank r decodes in f, else interval_r(f) (separate
  batching on the active rank: its decodes wait the whole forward), and Δ_gpu,r(f) likewise with GPU times; Δ_other(f)
  the mean of Δ_o(f) over the other ranks, Δ_other_max(f) their max.
- The launch: SGLang launches a forward before it processes the result of the one before, so a slow launch (an eager
  chunk forward's) lengthens the interval before its own (e1/summarize.py). On every rank: one that cannot replay a graph
  makes all of them run eagerly (dp_attn.py, the minimum of the ranks' votes). So an interval holds the next forward's
  launch and not its own, the first chunk's falls on the decode-only forward before it, and the last chunk's interval has
  none: Δ_launch,r = interval_r(f_first - 1) - T_dec,r, about 0 for a graph's. Hence two clocks:
  - a chunk's own added time, whatever compares one chunk forward with another or between ranks (the medians, their
    ratio, the fits, the barrier split): GPU time, Δ_gpu, if the step log has it for all the forwards compared, on all
    ranks (it holds the waits at the collectives); else the wall interval, misplaced launches included. `clock` says which;
  - what a prefill costs and what a decode waits (W, TTFT, the maxima, TBT): wall time, Δ_launch included.
- pad_share(f) = 1 - Σ_r local_tokens_r / Σ_r padded_tokens_r: the padding share of the rows the MoE gathers (E2's
  padding_share); the step log's graph_mode and padding_mode per rank.
- Per injection (injections.csv): W_active = Δ_launch,a + Σ_f Δ_a(f), W_other = the mean Δ_launch,o + Σ_f Δ_other(f), Δ
  max (Δ_launch included) and median (its own clock) of both, TTFT = Δ_launch,a + result_a[last chunk] - result_a[first
  chunk - 1] (its e2e and normalized latency too: one output token, no TPOT), and TBT, each rank's population gaps during
  it, from the forward before its first chunk on (e1/summarize.py population_gaps): pooled over the other ranks, and the
  active rank's apart.
- Per cell (engine, P, K), over its untraced injections (cells.csv): T_dec_active (median over runs), T_dec_other
  (over runs and other ranks); Δ_active and Δ_other: median over the chunk forwards, max: median over the injections
  of their largest; other_over_active = Δ_other / Δ_active (medians); W_active, W_other (medians over injections),
  W_other / T_dec_other (the decode time an injection costs each other replica, in its decode iterations); TTFT mean,
  p50, p75, p99; TBT of the other ranks and of the active one, mean, p50, p75, p99, max; the other ranks' gaps over
  S_gap = gap_target_factor T_dec_other (count / total); the other ranks' and the active rank's graph modes over the
  chunk forwards (count of each), the padding modes; pad_share median over the chunk forwards and over the clean
  decode-only forwards.
- Barrier split (barrier.csv: one row per traced chunk forward f and other rank o, from windows.py's
  trace_costs.jsonl): o's components at f, analysis/traces.py's, own = worker_cost_ms (its work before each layer's
  gather, τ_o), wait = gather_wait_ms + combine_wait_ms (at the collectives, for the slowest rank), moe = moe_ms,
  transfer = transfer_ms, each less o's median over the window's baseline (its decode-only forwards after the
  window's first, which lacks the LM head of the forward before it, and before the injection's first chunk):
    wait: waiting for compute;
    graph: Δown, lost CUDA graphs: o's own work for its same decodes, run without its decode graph (graph_mode:
      prefill_graph, the decodes as 1-token extends, or eager), with in MAX_LEN its padded rows' own work
      (padded_tokens - local_tokens of o, given);
    padding: min(pad_share(f) (moe + transfer)(f), max(Δmoe + Δtransfer, 0)): the padded rows' share of the expert
      phase and of the collectives' transfer, linear in rows, an upper bound of their cost for any cost concave in
      rows (a cost per row that does not grow with the rows; the baseline's padded rows, pad_share_decode, cost
      >= 0), and at most Δmoe + Δtransfer, the real rows being more than the baseline's;
    expert: Δmoe + Δtransfer - padding: the chunk's expert work and its transfer, which expert parallelism spreads
      over every GPU (a lower bound, padding being an upper one; >= 0 unless Δmoe + Δtransfer < 0, noise);
    other: Δ_traced - (wait + graph + Δmoe + Δtransfer), Δ_traced = gpu_o(f) - its baseline median, both traced:
      the work after the last layer (LM head, sampling), unattributed. Without GPU times (clock) Δ_traced is from the
      intervals, the baseline's last left out as it holds the launch, and other has the host time between the forwards.
  On the active rank: own_a(f), the chunk forward's pre-barrier latency (its chunk and its decodes), Δown_a, and
  I(f) = max_r own_r / mean_r own_r. Per cell (cells.csv trace_*): the medians over its rows, their n; the shares
  of Δ_traced; trace_overhead, trace_delta_traced_ms over the untraced injections' delta_other_median_ms (None if their
  clocks differ): how much
  the profiler inflates a chunk's Δ on the other replicas (both against decode-only forwards under the same profiler
  state; the same chunk indices).
- Fits (fits.csv), per (layout, batching), E1's chunk fit (e1/summarize.py least_squares): Δ = a + γ c + δ c (K_j +
  c/2) + η K_j, one point per cell and chunk index, y = the median over its untraced injections, of Δ_active and of
  Δ_other, in one clock per fit.
- summary.txt ends with the runs not measured, the failures (e1/summarize.py campaign_lines), the windows not reduced
  and the runs not summarized.
"""
import argparse
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from agentic_prefill.e1 import summarize as e1_summary
from agentic_prefill.e1b import moe_phase
from agentic_prefill.e1b import plan as e1b_plan
from agentic_prefill.e1b import windows
from agentic_prefill.e2.summarize import format_number, percentile, write_csv

RankLog = e1_summary.ActiveRank   # a rank's step rows and GPU times by forward_ct (any rank's)
median_or_none = e1_summary.median_or_none
COST_TERMS, COST_COLUMNS = e1_summary.COST_TERMS, e1_summary.COST_COLUMNS
BATCHING_ORDER = e1_summary.BATCHING_ORDER
TARGETS = ("active", "other")    # the fits' targets: Δ_active, Δ_other
GPU_CLOCK, WALL_CLOCK = "GPU time", "wall time"   # of a chunk's own added time
SPLIT = ("wait", "graph", "padding", "expert", "other")   # the barrier split's parts, summary.txt's order
SAMPLE_STEPS = "every chunk forward of every untraced injection, every rank"
SAMPLE_TRACES = "the traced injection of each run: its chunk forwards inside the window, each other rank"


def mean_or_none(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def distribution(prefix: str, values: list[float], with_max: bool = True) -> dict:
    """{prefix}_n, _mean, _p50, _p75, _p99 (and _max) of values, None where empty."""
    row = {f"{prefix}_n": len(values), f"{prefix}_mean": mean_or_none(values), f"{prefix}_p50": percentile(values, 50),
           f"{prefix}_p75": percentile(values, 75), f"{prefix}_p99": percentile(values, 99)}
    if with_max:
        row[f"{prefix}_max"] = max(values) if values else None
    return row


def own_clock(chunks: list[dict]) -> str:
    """The clock of these chunk forwards' own added time (module docstring)."""
    return (GPU_CLOCK if all(chunk[f"delta_{target}_gpu_ms"] is not None for chunk in chunks for target in TARGETS)
            else WALL_CLOCK)


def own_delta(chunk: dict, target: str, clock: str) -> float:
    return chunk[f"delta_{target}_gpu_ms" if clock == GPU_CLOCK else f"delta_{target}_ms"]


def counts_text(values: list) -> str:
    """'mode:count ...' by count, then name, a graph mode without its _graph; None counted as '?'."""
    counter = Counter("?" if value is None else value.removesuffix("_graph") for value in values)
    return " ".join(f"{name}:{count}" for name, count in sorted(counter.items(), key=lambda item: (-item[1], item[0])))


# ----------------------------------------------------------------------------------------------- the step log


def read_logs(engine_dir: Path, ranks: int) -> list[RankLog]:
    return [RankLog.read(engine_dir, rank) for rank in range(ranks)]


def pad_share(logs: list[RankLog], forward: int) -> float | None:
    """The padding share of the forward's gathered rows (module docstring); None without the fields."""
    rows = [log.rows[forward] for log in logs]
    padded = [row.get("padded_tokens") for row in rows]
    local = [row.get("local_tokens") for row in rows]
    if any(value is None for value in padded + local) or not sum(padded):
        return None
    return 1 - sum(local) / sum(padded)


def excluded_forwards(window: dict | None, trace_settle: int) -> range:
    """The forwards a run's T_dec leaves out: its trace window and the trace_settle_iterations after it."""
    return range(window["first_forward_ct"], window["last_forward_ct"] + trace_settle + 1) if window else range(0)


def run_t_decs(run: dict, logs: list[RankLog], window: dict | None, trace_settle: int) -> list[dict]:
    """Per rank, T_dec over the run's clean decode-only forwards (module docstring) and over its baseline's alone."""
    decodes, settled = run["decodes"], run["settled_forward_ct"]
    base, last = run["base_forward_ct"], run["last_forward_ct"]
    for log in logs:
        log.check(settled - 1, last, run["name"])
    excluded = excluded_forwards(window, trace_settle)
    no_chunk = {forward: not any(log.has_chunk(forward) for log in logs) for forward in range(settled - 1, last + 1)}
    t_decs = []
    for rank, log in enumerate(logs):
        def decode_only(forward: int) -> bool:
            return no_chunk[forward] and log.decodes(forward) == decodes

        clean = [forward for forward in range(settled + 1, last + 1) if forward not in excluded
                 and decode_only(forward) and decode_only(forward - 1) and decode_only(forward - 2)]
        assert clean, f"{run['name']}: no clean decode-only forward on rank {rank}"
        baseline = [forward for forward in clean if forward < base]
        gpu = [log.gpu_ms(forward) for forward in clean if log.gpu_ms(forward) is not None]
        t_decs.append({"T_dec_ms": statistics.median(log.interval_ms(forward) for forward in clean),
                       "T_dec_gpu_ms": median_or_none(gpu), "T_dec_n": len(clean),
                       "T_dec_baseline_ms": median_or_none([log.interval_ms(forward) for forward in baseline]),
                       "T_dec_baseline_n": len(baseline), "clean": clean})
    return t_decs


# ----------------------------------------------------------------------------------------------- per injection


@dataclass
class Injection:
    row: dict                    # injections.csv's
    chunks: list[dict]           # per chunk forward: j, forward_ct, K_j, c_j, delta_active_ms, delta_active_gpu_ms, ...
    rank_rows: list[dict]        # chunks.csv's: per chunk forward and rank
    gaps_other: list[float]      # TBT, ms, pooled over the other ranks
    gaps_active: list[float]
    other_graph_modes: list      # the other ranks' graph_mode over its chunk forwards
    active_graph_modes: list
    padding_modes: list
    traced: bool


def cell_fields(engine_record: dict, run: dict) -> dict:
    return {"engine": run["engine"], "layout": engine_record["layout"], "d": engine_record["attn_dp_size"],
            "t": engine_record["tp_size"] // engine_record["attn_dp_size"], "batching": run["batching"],
            "c": run["chunk_tokens"], "B_r": run["decodes"], "K_d": run["decode_context_tokens"],
            "P": run["new_tokens"], "K": run["cached_tokens"]}


def summarize_injection(record: dict, run: dict, engine_record: dict, logs: list[RankLog], t_decs: list[dict],
                        engine_dir: str) -> Injection:
    """injections.csv's row of one injection, its chunk forwards, and chunks.csv's rows (module docstring)."""
    active = run["active_rank"]
    others = [rank for rank in range(len(logs)) if rank != active]
    fields = cell_fields(engine_record, run)
    chunks, rank_rows = [], []
    for index, (forward, prefix, size) in enumerate(record["chunks"]):
        deltas, deltas_gpu = [], []
        for rank, log in enumerate(logs):
            interval, gpu, row = log.interval_ms(forward), log.gpu_ms(forward), log.rows[forward]
            decoding = log.decodes(forward) > 0
            t_dec = t_decs[rank]
            delta = interval - t_dec["T_dec_ms"] if decoding else interval
            delta_gpu = (None if gpu is None or (decoding and t_dec["T_dec_gpu_ms"] is None)
                         else gpu - t_dec["T_dec_gpu_ms"] if decoding else gpu)
            deltas.append(delta)
            deltas_gpu.append(delta_gpu)
            rank_rows.append({"engine_dir": engine_dir, **fields, "run": run["name"], "injection": record["index"],
                              "traced": record.get("traced", False), "j": index, "forward_ct": forward, "K_j": prefix,
                              "c_j": size, "rank": rank, "role": "active" if rank == active else "other",
                              "decodes": log.decodes(forward), "interval_ms": interval, "T_dec_ms": t_dec["T_dec_ms"],
                              "delta_ms": delta, "gpu_ms": gpu, "delta_gpu_ms": delta_gpu,
                              "forward_mode": row.get("forward_mode"), "graph_mode": row.get("graph_mode"),
                              "padding_mode": row.get("padding_mode"), "local_tokens": row.get("local_tokens"),
                              "padded_tokens": row.get("padded_tokens")})
        others_gpu = [deltas_gpu[rank] for rank in others]
        chunks.append({"j": index, "forward_ct": forward, "K_j": prefix, "c_j": size, "delta_active_ms": deltas[active],
                       "delta_other_ms": statistics.fmean(deltas[rank] for rank in others),
                       "delta_other_max_ms": max(deltas[rank] for rank in others),
                       "delta_active_gpu_ms": deltas_gpu[active],
                       "delta_other_gpu_ms": None if None in others_gpu else statistics.fmean(others_gpu),
                       "pad_share": pad_share(logs, forward)})
    first, last = chunks[0]["forward_ct"], chunks[-1]["forward_ct"]
    for log in logs:
        log.check(first - 2, last, run["name"])
    launches = [log.interval_ms(first - 1) - t_dec["T_dec_ms"] for log, t_dec in zip(logs, t_decs)]
    launch_other = statistics.fmean(launches[rank] for rank in others)
    gaps_other = [gap for rank in others for gap in e1_summary.population_gaps(logs[rank], run, first - 1, last)]
    gaps_active = e1_summary.population_gaps(logs[active], run, first - 1, last)
    clock = own_clock(chunks)
    t_dec_other = statistics.fmean(t_decs[rank]["T_dec_ms"] for rank in others)
    row = {"engine_dir": engine_dir, **fields, "run": run["name"], "index": record["index"], "rid": record["rid"],
           "traced": record.get("traced", False), "n_chunks": len(chunks), "first_forward_ct": first,
           "last_forward_ct": last, "target_forward_ct": record["target_forward_ct"],
           "late_forwards": record["late_forwards"], "expected_chunks": record["expected_chunks"],
           "T_dec_active_ms": t_decs[active]["T_dec_ms"], "T_dec_other_ms": t_dec_other,
           "delta_launch_active_ms": launches[active], "delta_launch_other_ms": launch_other,
           "W_active_ms": launches[active] + sum(chunk["delta_active_ms"] for chunk in chunks),
           "W_other_ms": launch_other + sum(chunk["delta_other_ms"] for chunk in chunks),
           "delta_active_max_ms": max(launches[active], *(chunk["delta_active_ms"] for chunk in chunks)),
           "delta_other_max_ms": max(*(launches[rank] for rank in others),
                                     *(chunk["delta_other_max_ms"] for chunk in chunks)),
           "clock": clock, **{f"delta_{target}_median_ms": statistics.median(own_delta(chunk, target, clock)
                                                                             for chunk in chunks) for target in TARGETS},
           "ttft_ms": launches[active] + logs[active].span_ms(first - 1, last),
           "tbt_other_n": len(gaps_other), "tbt_other_max_ms": max(gaps_other) if gaps_other else None,
           "tbt_active_n": len(gaps_active), "tbt_active_max_ms": max(gaps_active) if gaps_active else None}
    rows_at = [[logs[rank].rows[chunk["forward_ct"]] for chunk in chunks] for rank in range(len(logs))]
    return Injection(row, chunks, rank_rows, gaps_other, gaps_active,
                     [row.get("graph_mode") for rank in others for row in rows_at[rank]],
                     [row.get("graph_mode") for row in rows_at[active]],
                     [row.get("padding_mode") for row in rows_at[active]], record.get("traced", False))


# ----------------------------------------------------------------------------------------------- the barrier split


def window_baseline(window: dict, first_chunk: int, costs: dict[int, dict], logs: list[RankLog],
                    decodes: int) -> list[int]:
    """The window's baseline forwards (module docstring) that have a trace row: decode-only on every rank, before
    first_chunk, the traced injection's first chunk forward."""
    return [forward for forward in range(window["first_forward_ct"] + 1, first_chunk) if forward in costs
            and all(not log.has_chunk(forward) and log.decodes(forward) == decodes for log in logs)]


def components(rank_costs: dict) -> dict:
    return {"own": rank_costs["worker_cost_ms"], "wait": rank_costs["gather_wait_ms"] + rank_costs["combine_wait_ms"],
            "moe": rank_costs["moe_ms"], "transfer": rank_costs["transfer_ms"]}


def barrier_rows(record: dict, run: dict, window: dict, engine_record: dict, logs: list[RankLog],
                 costs: dict[int, dict], engine_dir: str) -> list[dict]:
    """barrier.csv's rows of the traced injection (module docstring): one per chunk forward with a trace row, and
    other rank. Fails if the window has no baseline forward."""
    active = run["active_rank"]
    ranks = range(len(logs))
    baseline = window_baseline(window, record["chunks"][0][0], costs, logs, run["decodes"])
    assert baseline, f"{run['name']}: no decode-only forward before the traced injection in its window"
    compared = [*baseline, *(forward for forward, _, _ in record["chunks"] if forward in costs)]
    timed = all(log.gpu_ms(forward) is not None for log in logs for forward in compared)
    duration_ms = RankLog.gpu_ms if timed else RankLog.interval_ms
    timed_baseline = baseline if timed else moe_phase.without_a_launch(baseline)
    base = []
    for rank in ranks:
        parts = [components(costs[forward]["ranks"][rank]) for forward in baseline]
        base.append({**{name: statistics.median(part[name] for part in parts) for name in parts[0]},
                     "duration": statistics.median(duration_ms(logs[rank], forward) for forward in timed_baseline)})
    fields = cell_fields(engine_record, run)
    rows = []
    for index, (forward, prefix, size) in enumerate(record["chunks"]):
        if forward not in costs:
            continue
        rank_costs = costs[forward]["ranks"]
        own = [rank_costs[rank]["worker_cost_ms"] for rank in ranks]
        share = pad_share(logs, forward)
        for rank in ranks:
            if rank == active:
                continue
            now, then, step = components(rank_costs[rank]), base[rank], logs[rank].rows[forward]
            delta = {name: now[name] - then[name] for name in now}
            delta_traced = duration_ms(logs[rank], forward) - then["duration"]
            expert_delta = delta["moe"] + delta["transfer"]
            padding = (None if share is None
                       else min(share * (now["moe"] + now["transfer"]), max(expert_delta, 0.0)))
            rows.append({
                "engine_dir": engine_dir, **fields, "run": run["name"], "profile_id": window["profile_id"],
                "rid": record["rid"], "j": index, "forward_ct": forward, "K_j": prefix, "c_j": size, "rank": rank,
                "graph_mode": step.get("graph_mode"), "padding_mode": step.get("padding_mode"),
                "local_tokens": step.get("local_tokens"), "padded_tokens": step.get("padded_tokens"),
                "pad_share": share, "clock": GPU_CLOCK if timed else WALL_CLOCK, "delta_traced_ms": delta_traced,
                "wait_ms": delta["wait"],
                "graph_ms": delta["own"], "padding_ms": padding,
                "expert_ms": expert_delta - (padding or 0.0),
                "other_ms": delta_traced - sum(delta.values()), "moe_delta_ms": delta["moe"],
                "transfer_delta_ms": delta["transfer"], "own_ms": now["own"], "wait_raw_ms": now["wait"],
                "moe_ms": now["moe"], "transfer_ms": now["transfer"], "own_active_ms": own[active],
                "delta_own_active_ms": own[active] - base[active]["own"],
                "imbalance": max(own) / statistics.fmean(own) if statistics.fmean(own) else None,
                "baseline_n": len(baseline), "sample": SAMPLE_TRACES})
    return rows


# ----------------------------------------------------------------------------------------------- per cell


@dataclass
class Cell:
    row: dict                                            # cells.csv's
    injections: list[Injection] = field(default_factory=list)   # untraced
    traced: list[Injection] = field(default_factory=list)
    barrier: list[dict] = field(default_factory=list)

    @property
    def group(self) -> tuple[str, str, int]:
        return self.row["layout"], self.row["batching"], self.row["B_r"]


def cell_key(row: dict) -> tuple:
    return (row["d"], BATCHING_ORDER.get(row["batching"], 9), row["batching"], row["c"], row["P"], row["K"],
            row["engine"])


def median_of(rows: list[dict], key: str) -> float | None:
    return median_or_none([row[key] for row in rows if row[key] is not None])


def summarize_cells(injections: list[Injection], barrier: list[dict], t_decs: dict, decode_shares: dict,
                    gap_factor: float) -> list[Cell]:
    """cells.csv's rows (module docstring). t_decs: (engine_dir, run) → run_t_decs'; decode_shares: (engine_dir,
    run) → pad_share of its clean decode-only forwards (rank 0's clean set)."""
    by_cell = defaultdict(lambda: Cell({}))
    for injection in injections:
        cell = by_cell[tuple(injection.row[key] for key in ("engine", "P", "K"))]
        (cell.traced if injection.traced else cell.injections).append(injection)
    for row in barrier:
        by_cell[(row["engine"], row["P"], row["K"])].barrier.append(row)
    cells = []
    for cell in by_cell.values():
        members = cell.injections
        sample = (members or cell.traced)[0].row
        row = {key: sample[key] for key in ("engine", "layout", "d", "t", "batching", "c", "B_r", "K_d", "P", "K")}
        runs = sorted({(member.row["engine_dir"], member.row["run"]) for member in members})
        if members:
            t_dec_active = statistics.median(t_decs[run][member_active(member)]["T_dec_ms"]
                                             for run, member in run_members(members))
            t_dec_other = statistics.median(t_dec["T_dec_ms"] for run, member in run_members(members)
                                            for rank, t_dec in enumerate(t_decs[run]) if rank != member_active(member))
            chunks = [chunk for member in members for chunk in member.chunks]
            clock = own_clock(chunks)
            active_median, other_median = (statistics.median(own_delta(chunk, target, clock) for chunk in chunks)
                                           for target in TARGETS)
            w_other = statistics.median(member.row["W_other_ms"] for member in members)
            gaps_other = [gap for member in members for gap in member.gaps_other]
            gaps_active = [gap for member in members for gap in member.gaps_active]
            s_gap = gap_factor * t_dec_other
            shares = [chunk["pad_share"] for chunk in chunks if chunk["pad_share"] is not None]
            decode = [share for run in runs for share in decode_shares[run]]
            ttft = [member.row["ttft_ms"] for member in members]
            row |= {"runs": len(runs), "injections": len(members), "chunk_forwards": len(chunks),
                    "T_dec_active_ms": t_dec_active, "T_dec_other_ms": t_dec_other, "clock": clock,
                    "delta_active_median_ms": active_median, "delta_other_median_ms": other_median,
                    **{key: statistics.median(member.row[key] for member in members)
                       for key in ("delta_launch_active_ms", "delta_launch_other_ms")},
                    "delta_active_max_ms": statistics.median(member.row["delta_active_max_ms"] for member in members),
                    "delta_other_max_ms": statistics.median(member.row["delta_other_max_ms"] for member in members),
                    "other_over_active": other_median / active_median if active_median else None,
                    "W_active_ms": statistics.median(member.row["W_active_ms"] for member in members),
                    "W_other_ms": w_other, "W_other_over_T_dec": w_other / t_dec_other if t_dec_other else None,
                    **distribution("ttft_ms", ttft, with_max=False), **distribution("tbt_other_ms", gaps_other),
                    **distribution("tbt_active_ms", gaps_active), "S_gap_ms": s_gap,
                    "gaps_over_S_gap_other": sum(gap > s_gap for gap in gaps_other),
                    "other_graph_modes": counts_text([mode for member in members for mode in member.other_graph_modes]),
                    "active_graph_modes": counts_text([mode for member in members
                                                       for mode in member.active_graph_modes]),
                    "padding_modes": counts_text([mode for member in members for mode in member.padding_modes]),
                    "pad_share_chunk": median_or_none(shares), "pad_share_decode": median_or_none(decode),
                    "late_injections": sum(member.row["late_forwards"] > 0 for member in members),
                    "expected_chunks": all(member.row["expected_chunks"] for member in members),
                    "sample": SAMPLE_STEPS}
        else:
            row |= {"runs": 0, "injections": 0, "chunk_forwards": 0}
        barrier = cell.barrier
        row["trace_points"] = len(barrier)
        row["trace_forwards"] = len({(point["engine_dir"], point["forward_ct"]) for point in barrier})
        for key in ("delta_traced_ms", "wait_ms", "graph_ms", "padding_ms", "expert_ms", "other_ms", "own_active_ms",
                    "delta_own_active_ms", "imbalance"):
            row[f"trace_{key}"] = median_of(barrier, key)
        delta = row["trace_delta_traced_ms"]
        for part in SPLIT:
            value = row[f"trace_{part}_ms"]
            row[f"trace_{part}_share"] = value / delta if value is not None and delta else None
        row["trace_clock"] = "/".join(sorted({point["clock"] for point in barrier})) or None
        row["trace_overhead"] = (delta / row["delta_other_median_ms"]
                                 if delta is not None and row.get("delta_other_median_ms")
                                 and row["trace_clock"] == row["clock"] else None)
        cell.row = row
        cells.append(cell)
    return sorted(cells, key=lambda cell: cell_key(cell.row))


def member_active(member: Injection) -> int:
    return next(rank_row["rank"] for rank_row in member.rank_rows if rank_row["role"] == "active")


def run_members(members: list[Injection]) -> list[tuple[tuple[str, str], Injection]]:
    """One member per run: (engine_dir, run) and an injection of it."""
    seen = {}
    for member in members:
        seen.setdefault((member.row["engine_dir"], member.row["run"]), member)
    return sorted(seen.items(), key=lambda item: item[0])


# ----------------------------------------------------------------------------------------------- the fits


def fit_points(cells: list[Cell], target: str, clock: str) -> tuple[list[list[float]], list[float]]:
    """E1's chunk fit's points (module docstring) of Δ_active or Δ_other, in that clock."""
    features, targets = [], []
    for cell in cells:
        if not cell.injections:
            continue
        for index in range(max(len(injection.chunks) for injection in cell.injections)):
            members = [injection.chunks[index] for injection in cell.injections if len(injection.chunks) > index]
            features.append(e1_summary.chunk_features(members[0]["c_j"], members[0]["K_j"]))
            targets.append(statistics.median(own_delta(chunk, target, clock) for chunk in members))
    return features, targets


def group_cells(cells: list[Cell]) -> dict[tuple, list[Cell]]:
    groups = defaultdict(list)
    for cell in cells:
        groups[cell.group].append(cell)
    return dict(sorted(groups.items(), key=lambda item: (cells_d(item[1]), BATCHING_ORDER.get(item[0][1], 9),
                                                          *item[0])))


def cells_d(cells: list[Cell]) -> int:
    return cells[0].row["d"]


def cost_fits(cells: list[Cell]) -> dict[tuple, dict]:
    """(group, target) → least_squares' result and its clock, per group (layout, batching, B_r) and target."""
    fits = {}
    for group, members in group_cells(cells).items():
        clock = own_clock([chunk for cell in members for injection in cell.injections for chunk in injection.chunks])
        for target in TARGETS:
            fits[group, target] = {**e1_summary.least_squares(*fit_points(members, target, clock), COST_TERMS),
                                   "clock": clock}
    return fits


def fit_rows(fits: dict) -> list[dict]:
    rows = []
    for ((layout, batching, decodes), target), fit in fits.items():
        row = {"layout": layout, "batching": batching, "B_r": decodes, "target": target, "clock": fit["clock"],
               "points": fit["points"],
               "status": "fitted" if "coefficients" in fit else "skipped", "reason": fit.get("reason"),
               "R2": fit.get("R2"), "rel_error_median": fit.get("rel_error_median"),
               "rel_error_max": fit.get("rel_error_max")}
        for name in COST_TERMS:
            column, scale, _ = COST_COLUMNS[name]
            value = fit.get("coefficients", {}).get(name)
            row[column] = value * scale if value is not None else None
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------------------------- the campaign


@dataclass
class Summary:
    campaign_dir: Path
    config: dict                 # the campaign's resolved e1b.yaml
    planned: list[tuple[str, str]]   # the plan's measured runs: (engine, run)
    runs: list[dict]             # the run records summarized
    t_decs: dict[tuple[str, str], list[dict]]
    injections: list[Injection]
    barrier: list[dict]
    cells: list[Cell]
    fits: dict
    windows: dict                # counts: windows, reduced, failed, not_reduced; errors: Counter of error lines
    problems: list[str]          # runs or windows recorded and not summarized, with the reason
    recorded: set[tuple[str, str]]
    measured_by_dir: dict[str, set[str]]
    moe_samples: moe_phase.Samples
    moe_cells: list[dict]        # moe.csv's


def summarize_campaign(campaign_dir: Path, reduce_windows: bool = True) -> Summary:
    """Every measured run with a run record (module docstring); a run whose step rows do not fit its records is
    reported in problems, not summarized, and so is a traced window that does not. reduce_windows: first reduce the
    trace windows left, which deletes their traces (unless keep_traces); else they count as not reduced."""
    raw_config = e1b_plan.read_config(campaign_dir / "e1b.yaml")
    config = e1b_plan.campaign_config(raw_config, campaign_dir.name)
    campaign_plan = e1b_plan.plan(raw_config, campaign_dir.name)
    planned = [(name, run.name) for name, runs in campaign_plan.runs.items() for run in runs if not run.warmup]
    engine_yaml = campaign_dir / "engine.yaml"
    moe_layers = yaml.safe_load(engine_yaml.read_text())["moe_layers"] if engine_yaml.exists() else None
    trace_settle = config["pacing"]["trace_settle_iterations"]
    runs, t_decs, injections, barrier, problems = [], {}, [], [], []
    recorded, measured_by_dir, decode_shares = set(), {}, {}
    window_counts, window_errors = Counter(), Counter()
    moe_samples, decode_ms = moe_phase.Samples(), []
    for records_path in sorted(campaign_dir.glob(f"*/{windows.RECORDS_FILE}")):
        engine_dir_path = records_path.parent
        engine_dir = engine_dir_path.name
        if reduce_windows and moe_layers is not None:
            windows.reduce_windows(engine_dir_path, moe_layers, config["keep_traces"], only_with_traces=True)
        records = windows.read_jsonl(records_path)
        measured = [record for record in records if record["record"] == "run" and record["kind"] != "warmup"]
        measured_by_dir[engine_dir] = {run["name"] for run in measured}
        recorded |= {(run["engine"], run["name"]) for run in measured}
        if not measured:
            continue
        engine_record = next(record for record in records if record["record"] == "engine")
        logs = read_logs(engine_dir_path, engine_record["attn_dp_size"])
        cost_rows = windows.read_jsonl(engine_dir_path / windows.TRACE_COSTS_FILE)
        costs = defaultdict(dict)
        for row in cost_rows:
            if "error" in row:
                window_errors[row["error"].splitlines()[0][:160]] += 1
            else:
                costs[row["profile_id"]][row["forward_ct"]] = row
        failed_windows = {row["profile_id"] for row in cost_rows if "error" in row}
        for run in measured:
            events = [record for record in records if record["record"] == "injection" and record["run"] == run["name"]]
            window = next((record for record in records if record["record"] == "profile_window"
                           and record["run"] == run["name"]), None)
            try:
                run_t = run_t_decs(run, logs, window, trace_settle)
                run_injections = [summarize_injection(record, run, engine_record, logs, run_t, engine_dir)
                                  for record in events] if run.get("aligned_prefills", 1) == 1 else []
            except (AssertionError, KeyError) as error:   # reported in the summary, not guessed
                problems.append(f"{engine_dir} {run['name']}: not summarized: {type(error).__name__}: {error}")
                continue
            runs.append({**run, "engine_dir": engine_dir})
            t_decs[(engine_dir, run["name"])] = run_t
            decode_shares[(engine_dir, run["name"])] = [
                share for share in (pad_share(logs, forward) for forward in run_t[0]["clean"]) if share is not None]
            injections += run_injections
            fields = cell_fields(engine_record, run)
            decode_ms.append({**fields, "m": 0, "clock": WALL_CLOCK,
                              "iteration_ms": statistics.fmean(t_dec["T_dec_ms"] for t_dec in run_t)})
            window_costs = costs.get(window["profile_id"], {}) if window else {}
            try:
                first_chunk = min((record["chunks"][0][0] for record in events if record.get("traced")), default=None)
                baseline = (window_baseline(window, first_chunk, window_costs, logs, run["decodes"])
                            if window_costs else [])
                moe_samples.extend(moe_phase.run_samples(run, fields, events, logs, run_t, window, window_costs,
                                                         baseline, engine_dir))
            except (AssertionError, KeyError, IndexError) as error:
                problems.append(f"{engine_dir} {run['name']}: MoE phase not summarized: {type(error).__name__}: {error}")
            if window is None:
                continue
            window_counts["windows"] += 1
            if window["profile_id"] in failed_windows:
                window_counts["failed"] += 1
            elif window["profile_id"] not in costs:
                window_counts["not_reduced"] += 1
            else:
                window_counts["reduced"] += 1
                if run.get("aligned_prefills", 1) > 1:
                    continue   # the split is one active replica's against the others
                traced = next(record for record in events if record["index"] == window["injection"])
                try:
                    barrier += barrier_rows(traced, run, window, engine_record, logs, costs[window["profile_id"]],
                                            engine_dir)
                except (AssertionError, KeyError, IndexError, ZeroDivisionError) as error:
                    problems.append(f"{engine_dir} {window['profile_id']}: barrier split not summarized: "
                                    f"{type(error).__name__}: {error}")
    cells = summarize_cells(injections, barrier, t_decs, decode_shares, config["analysis"]["gap_target_factor"])
    return Summary(campaign_dir, config, planned, runs, t_decs, injections, barrier, cells, cost_fits(cells),
                   {"counts": dict(window_counts), "errors": window_errors}, problems, recorded, measured_by_dir,
                   moe_samples, moe_phase.cell_rows(moe_samples, decode_ms))


# ----------------------------------------------------------------------------------------------- summary.txt


def cell_label(row: dict) -> str:
    return f"{row['layout']} {row['batching']} c{row['c']} P{row['P']} K{row['K']}"


def describe(summary: Summary) -> str:
    """summary.txt (module docstring)."""
    config = summary.config
    checkout_path = summary.campaign_dir / "checkout.txt"
    checkout = checkout_path.read_text().strip() if checkout_path.exists() else "?"
    untraced = [injection for injection in summary.injections if not injection.traced]
    n_rank_chunks = sum(len(injection.rank_rows) for injection in untraced)
    n_chunks = sum(len(injection.chunks) for injection in untraced)
    n_clean = sum(t_dec["T_dec_n"] for run_t in summary.t_decs.values() for t_dec in run_t)
    population = config["population"]
    lines = [f"E1b {config['campaign']} (checkout {checkout}): {len(summary.runs)} of {len(summary.planned)} planned "
             f"measured runs summarized, {len({run['engine'] for run in summary.runs})} engines; "
             f"{e1b_plan.receivers(config)}, every replica decodes {population['decodes_per_gpu']} "
             f"per GPU at K_d {population['context_tokens']}"]
    lines += moe_phase.describe(summary.moe_samples, summary.moe_cells, e1_summary.table)
    aligned = max(config["grid"]["aligned_prefills"]) > 1
    lines += ["", "the propagation from the replica that prefills to the others"
                  + (", over the m = 1 runs only" if aligned else "") + ":",
             f"sample, step log (whole runs): {SAMPLE_STEPS} (n = {n_chunks} chunk forwards, {n_rank_chunks} "
             f"(forward, rank) points, {len(untraced)} injections); T_dec per run and rank over its clean "
             f"decode-only forwards (n = {n_clean})",
             f"sample, barrier split (traces, sampled): {SAMPLE_TRACES} (n = {len(summary.barrier)} (forward, rank) "
             f"points, {len({(row['engine_dir'], row['forward_ct']) for row in summary.barrier})} chunk forwards, "
             f"{summary.windows['counts'].get('reduced', 0)} windows), the profiler running. Times in ms"]
    if summary.cells:
        lines += ["", "propagation per cell (step log; act = the active replica, oth = the mean over the others). Δ: a "
                      "chunk forward's GPU time less a decode-only one's, medians over the chunk forwards, and their "
                      "ratio. Wall time, as the decodes wait it, medians over the injections: launch, the first chunk's, "
                      "in the forward before it; Δ_oth_max, the longest iteration's added time; W_oth = launch + Σ Δ:"]
        wall = [cell_label(cell.row) for cell in summary.cells if cell.row.get("clock") == WALL_CLOCK]
        if wall:
            lines.append(f"  no GPU times in the step log for {len(wall)} cells, their Δ and oth/act in wall time, where "
                         f"a chunk holds the next one's launch and not its own: {', '.join(wall)}")
        columns = ["layout", "batching", "c", "P", "K", "n_inj", "n_chk", "T_dec", "Δ_act", "Δ_oth", "oth/act",
                   "launch_act", "launch_oth", "Δ_oth_max", "W_oth", "W_oth/T_dec", "gaps>S_gap", "late"]
        rows = []
        for cell in summary.cells:
            row = cell.row
            if not row["injections"]:
                continue
            rows.append([row["layout"], row["batching"], row["c"], row["P"], row["K"], row["injections"],
                         row["chunk_forwards"],
                         row["T_dec_other_ms"], row["delta_active_median_ms"], row["delta_other_median_ms"],
                         row["other_over_active"], row["delta_launch_active_ms"], row["delta_launch_other_ms"],
                         row["delta_other_max_ms"], row["W_other_ms"],
                         row["W_other_over_T_dec"], f"{row['gaps_over_S_gap_other']}/{row['tbt_other_ms_n']}",
                         row["late_injections"]])
        lines += e1_summary.table(columns, rows)
        lines += ["", "latency per cell (TTFT = e2e = normalized latency: one output token, no TPOT; TBT: the "
                      "population's gaps during an injection, the other replicas pooled, and the active one):"]
        columns = ["layout", "batching", "c", "K", "TTFT_mean", "p50", "p75", "p99", "TBT_oth_mean", "p50", "p75", "p99", "max",
                   "TBT_act_mean", "p50", "p75", "p99", "max"]
        lines += e1_summary.table(columns, [
            [cell.row["layout"], cell.row["batching"], cell.row["c"], cell.row["K"],
             *[cell.row[f"ttft_ms_{key}"] for key in ("mean", "p50", "p75", "p99")],
             *[cell.row[f"tbt_other_ms_{key}"] for key in ("mean", "p50", "p75", "p99", "max")],
             *[cell.row[f"tbt_active_ms_{key}"] for key in ("mean", "p50", "p75", "p99", "max")]]
            for cell in summary.cells if cell.row["injections"]])
        lines += ["", "graph and padding modes over the chunk forwards (step log: the other ranks', the active "
                      "rank's; pad: the padded share of the gathered rows, chunk forwards | decode-only forwards):"]
        for cell in summary.cells:
            row = cell.row
            if row["injections"]:
                lines.append(f"  {cell_label(row)}: other {row['other_graph_modes']}; active "
                             f"{row['active_graph_modes']}; padding {row['padding_modes']}; pad "
                             f"{format_number(row['pad_share_chunk'])} | {format_number(row['pad_share_decode'])}")
    traced_cells = [cell for cell in summary.cells if cell.row["trace_points"]]
    if traced_cells:
        lines += ["", "barrier split per cell (traces, sampled; each other rank's change against its decode-only "
                      "forwards in the window, medians over (chunk forward, rank), Δ_traced in GPU time"
                      + (" or, without it, wall time" if any(cell.row["trace_clock"] != GPU_CLOCK
                                                             for cell in traced_cells) else "")
                      + "; pad: an upper bound, expert: a "
                      "lower one; own_act: the active rank's pre-barrier latency, I: max/mean own work):"]
        columns = ["layout", "batching", "c", "K", "n", "Δ_traced", "wait", "graph", "pad", "expert", "other", "own_act",
                   "Δown_act", "I", "overhead"]
        lines += e1_summary.table(columns, [
            [cell.row["layout"], cell.row["batching"], cell.row["c"], cell.row["K"], cell.row["trace_points"],
             cell.row["trace_delta_traced_ms"], *[cell.row[f"trace_{part}_ms"] for part in SPLIT],
             cell.row["trace_own_active_ms"], cell.row["trace_delta_own_active_ms"], cell.row["trace_imbalance"],
             cell.row["trace_overhead"]] for cell in traced_cells])
    if summary.fits:
        lines += ["", "fits, per chunk Δ = a + γ c + δ c (K_j + c/2) + η K_j (one point per cell and chunk index, y = "
                      "the median over its untraced injections):"]
        labels = {"gamma": "γ", "delta": "δ", "eta": "η"}
        for ((layout, batching, decodes), target), fit in summary.fits.items():
            lines.append(f"  {layout} {batching} B{decodes} Δ_{target}, {fit['clock']}: " + (
                f"{e1_summary.fit_quality(fit, len(COST_TERMS))}: "
                f"{e1_summary.coefficient_text(fit, COST_TERMS, labels)}"
                if "coefficients" in fit else f"skipped: {fit['reason']}"))
    end = e1_summary.campaign_lines(summary)
    counts = summary.windows["counts"]
    if counts.get("failed") or counts.get("not_reduced"):
        end.append(f"trace windows: {counts.get('windows', 0)}, reduced {counts.get('reduced', 0)}, failed "
                   f"{counts.get('failed', 0)} (traces kept), not reduced {counts.get('not_reduced', 0)} (no traces)")
        end += [f"  {count} x {error}" for error, count in summary.windows["errors"].most_common()]
    end += [f"not summarized: {problem}" for problem in summary.problems]
    if end:
        lines += ["", *end]
    return "\n".join(lines) + "\n"


def write_outputs(summary: Summary) -> str:
    """The CSVs and summary.txt into the campaign directory; returns summary.txt."""
    out = summary.campaign_dir
    write_csv(out / "chunks.csv", [row for injection in summary.injections for row in injection.rank_rows])
    write_csv(out / "injections.csv", [injection.row for injection in summary.injections])
    write_csv(out / "cells.csv", [cell.row for cell in summary.cells])
    write_csv(out / "barrier.csv", summary.barrier)
    write_csv(out / "fits.csv", fit_rows(summary.fits))
    write_csv(out / "moe.csv", summary.moe_cells)
    write_csv(out / "moe_forwards.csv", summary.moe_samples.forwards)
    text = describe(summary)
    (out / "summary.txt").write_text(text)
    return text


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("campaign_dir", type=Path, help="<results_dir>/<campaign>, run.py's")
    arguments = parser.parse_args(argv)
    print(write_outputs(summarize_campaign(arguments.campaign_dir.resolve())), end="")


if __name__ == "__main__":
    main()
