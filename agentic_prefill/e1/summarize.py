"""E1's summary (PROTOCOL.md E1, H1, H1b): the cost of a prefill chunk against its cached context, from the active
replica's step log and run.py's records (its docstring). Standard library and yaml (plan.py's) only:
    python3 -m agentic_prefill.e1.summarize <results_dir>/<campaign>
Writes chunks.csv, injections.csv, cells.csv, phantoms.csv, fits.csv, h1.csv and summary.txt into the campaign
directory and prints summary.txt. The config is the campaign's copied e1.yaml; measured runs only (not the warm-ups);
the active replica's step rows only (the others hold no request). Rows without forward_mode, graph_mode or the device
timer's GPU times are read as such (None), not failed.

Sample, stated in summary.txt: every chunk forward of every measured injection (n given); T_dec over each run's clean
decode-only forwards (n given); every measured decode forward of every phantom (n given); the step log's whole runs,
not sampled or traced forwards.

Definitions, on the active rank, in ms:
- interval(f) = result_ns[f] - result_ns[f-1]; gpu(f) = its device_time gpu_ms (None if absent).
- A run's clean decode-only forwards: f in (settled_forward_ct, last_forward_ct] whose row has no chunk and decodes
  == B, and f-1 and f-2 likewise (so not the two forwards after an event). T_dec = their median interval, T_dec_gpu
  their median GPU time, n their count; T_dec_baseline over the baseline's alone (settled_forward_ct + 1 ..
  base_forward_ct - 1), a drift check.
- Chunk j of an injection, at forward f_j, prefix K_j and size c_j (its record's chunks): if f_j's row has decodes > 0
  (mixed: the decodes ride along) Δ_j = interval(f_j) - T_dec, else (separate: the decodes wait the whole forward)
  Δ_j = interval(f_j); Δ_gpu_j likewise with GPU times (chunks.csv).
- SGLang's overlap loop launches a forward before it processes the result of the one before, so a slow launch (an eager
  chunk forward's: ~100 ms on Qwen3.5) lengthens the interval of the forward before: the first chunk's falls on f_first
  - 1, a decode-only forward. Δ_launch = interval(f_first - 1) - T_dec, about 0 when the launch is short (a graph's).
  Inside an injection it moves part of Δ_j to Δ_{j-1}: their sum holds, and a chunk's own cost is its Δ_gpu_j.
- Per injection (injections.csv): n chunks, W = Δ_launch + Σ Δ_j, TTFT = Δ_launch + result_ns[f_last] -
  result_ns[f_first - 1] (also its e2e latency and normalized latency: one output token, so no TPOT), Δ max (Δ_launch
  included) and median; chunk_graph_share, its chunk forwards that replayed a prefill graph (the others ran eagerly);
  the population's gaps between tokens (TBT) during it: between consecutive forwards with decodes > 0, those ending in
  [f_first - 1, the first such forward after f_last], and their max; late_forwards and expected_chunks (its record's).
- Per cell (engine, B, K_d, P, K) (cells.csv): the medians over its injections of W, Δ max and Δ median; TTFT mean,
  p50, p75, p99; TBT pooled over its injections: mean, p50, p75, p99, max; T_dec (median over its runs); counts; late
  injections; whether every injection's chunks were plan.chunk_split's; W / T_dec, a stand-in for PPD's averaged-TPOT
  comparison (the decode time an injection adds, in decode iterations).
- Phantoms (phantoms.csv): forwards in [admission_forward_ct + 1 + phantom_settle_iterations, last_decode_forward_ct]
  whose row has decodes == B + 1; Δ_phantom = their median interval - the run's T_dec, n their count. Per (B, K_d, K)
  the median over the phantoms; Δ_phantom = a_p + η_p K fitted per (B, K_d) over those medians, given 2 or more K.
- Cost model of a chunk: Δ = a + γ c + δ c (K_j + c/2) + η K_j: a fixed per chunk, γ per new token, δ per (query,
  key) pair, η per cached token read. Fitted per group (batching, B, K_d), P pooled, by least squares (columns scaled
  to unit norm, normal equations, Gaussian elimination with partial pivoting; skipped, the reason given, with fewer
  points than parameters or a singular system) (fits.csv). The W fit, the primary: one point per cell, y = its median
  W, the features summed over its first measured injection's chunks, [n, Σ c_j, Σ c_j (K_j + c_j/2), Σ K_j]. The chunk
  fit: one point per cell and chunk index j (Δ_launch left out), y = the median Δ_j over its injections, [1, c_j,
  c_j (K_j + c_j/2), K_j].
  Reported: R², |relative error| median and max (over y != 0), n points; a [ms], γ [µs/token], δ [ns/token pair], η
  [ns/cached token]. None of them can be negative physically: a fit that has one misses a cost that depends on c (eager
  launches), and its split between the terms says nothing.
- The chunk sizes that H1 and H1b predict (predicted_sizes): from the smallest to the largest full chunk that the group
  measured, min(c, P) over its cells, in steps of 16. The fit is not used outside them.
- H1 (h1.csv, test H1), per mixed group, (P, K) and ε of analysis.epsilons, T_dec the median of the group's cells':
  measured: among the c measured at (P, K), the feasible ones (the cell's median Δ max <= ε T_dec), the least TTFT p50
  and its c; predicted, with the W fit (the chunk fit if the W fit was skipped): for each predicted size c, the chunks
  plan.chunk_split(P, c), K_j cumulative from K, Δ_j predicted; c feasible if 0 <= Δ_j <= ε T_dec for every j, TTFT =
  n T_dec + Σ Δ_j; the least over the feasible c and its c. predicted_negative_c: the c left out of it for a Δ_j < 0
  alone, which a chunk cannot have, and which might have met both bounds (with those Δ_j at 0). S_first(P) =
  analysis.ttft_slo_base_s + ttft_slo_per_token_ms P. bound = W (1 + ε)/ε, which no feasible c's TTFT is under
  (PROTOCOL.md H1), W the least of the cells' at (P, K): no chunk size is taken to need less than the cheapest measured.
  fit_bound, by the fit and without its fixed cost: (δ P (K + P/2) + γ P)(1 + ε)/ε, at least 0; none if a < 0 or η < 0,
  the terms that it leaves out.
  Verdict (h1_outcome), from the measured sizes, a larger chunk adding more to its iteration and a smaller one taking
  more of them. With a feasible measured c: "H1 fails" if its TTFT <= S_first; if it is late, a smaller c is too, and the
  fit decides for the larger ones ("no verdict" without a fit or with a predicted_negative_c). Without one, the larger c
  are not feasible either: "H1 holds" if bound > S_first, else "open", as a c below the smallest measured may meet both.
  What makes H1 hold, the K = 0 control tells (the same P and ε, at_K0 its outcome), as a chunk's own cost (its fixed
  part: launch, graph; its new tokens) is in both: that cost if H1 holds there too, else the context, H1's claim. "K = 0
  open" beside it: without the context the bound is not passed, but no measured c meets both either.
  In a separate group the decodes wait for every chunk's whole forward (Δ_j = the whole forward > T_dec), so no c meets
  ε < 1.
- H1b (h1.csv, test H1b), per mixed group, in one clock (budget_clock): a forward's GPU time, its own, if the step log
  has all of them; else its interval, which holds the launch of the next forward and not its own. T_dec in that clock,
  S_gap = analysis.gap_target_factor T_dec. τ* measured: the largest measured c whose K = 0 cells have every chunk
  forward <= S_gap; τ* predicted: the largest predicted size with T_dec + Δ_pred(c, K_j = 0) <= S_gap. Per measured K >=
  32768: measured, the chunk forwards of c = τ* measured at that K that are > S_gap (count / total); predicted, whether
  T_dec + Δ_pred(τ* predicted, K) > S_gap. "not measured" where the data is missing.
- summary.txt ends with the runs not measured (the plan's, per engine) and the failures (failures.jsonl, the
  campaign's whole history): those resolved since (the run measured since; for a failure at no run or at the
  warm-up, a later start of its engine measured runs), one line per engine, status and run; each standing one with
  its engine start, status, run, the driver's error and server.log's lines on it (run.py's).
"""
import argparse
import math
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from agentic_prefill.e1 import plan as e1_plan
from agentic_prefill.e2.summarize import format_number, percentile, read_jsonl, write_csv
from client import engine

RECORDS_FILE = "records.jsonl"   # run.py's
NS_PER_MS = 1e6
PREDICTION_STEP = 16             # H1, H1b: the chunk sizes predicted are multiples of this
H1B_MIN_CONTEXT = 32768          # H1b: K >= 32k (PROTOCOL.md)
SINGULAR_PIVOT = 1e-10           # a pivot below this, the columns scaled to unit norm: a singular system
NOT_MEASURED_NAMES = 6           # the runs not measured named per engine up to this many, else counted
BATCHING_ORDER = {"mixed": 0, "separate": 1}
COST_TERMS = ("a", "gamma", "delta", "eta")
COST_COLUMNS = {"a": ("a_ms", 1.0, "ms"), "gamma": ("gamma_us_per_token", 1e3, "µs/token"),   # from ms per unit
                "delta": ("delta_ns_per_token_pair", 1e6, "ns/token pair"),
                "eta": ("eta_ns_per_cached_token", 1e6, "ns/cached token")}
COST_LABELS = {"gamma": "γ", "delta": "δ", "eta": "η"}
PHANTOM_TERMS = ("a", "eta")
CLOCKS = {"gpu_ms": "GPU time", "interval_ms": "wall time"}   # budget_clock's
H1_FAILS, H1_HOLDS = "H1 fails", "H1 holds"
H1_FROM_CONTEXT = "H1 holds, from the context"
H1_WITHOUT_CONTEXT = "H1 holds, at K = 0 too: not from the context"
SAMPLE = "every chunk forward of every measured injection"


def read_optional_jsonl(path: Path) -> list[dict]:
    return read_jsonl(path) if path.exists() else []


# ----------------------------------------------------------------------------------------------- the step log


class ActiveRank:
    """The active replica's step rows (ivsg.steplog) and GPU times, by forward_ct, in one engine start."""

    def __init__(self, rows: dict[int, dict], gpu_ms: dict[int, float]):
        self.rows, self.gpu = rows, gpu_ms

    @classmethod
    def read(cls, engine_dir: Path, rank: int) -> "ActiveRank":
        rows, gpu_ms = {}, {}
        for record in read_optional_jsonl(engine_dir / engine.PLUGIN_LOGS_SUBDIR / "steplog" / f"rank{rank}.jsonl"):
            if record.get("record") == "step":
                rows[record["forward_ct"]] = record
            elif record.get("record") == "device_time":
                gpu_ms.setdefault(record["forward_ct"], record["gpu_ms"])
        return cls(rows, gpu_ms)

    def span_ms(self, earlier: int, later: int) -> float:
        return (self.rows[later]["result_ns"] - self.rows[earlier]["result_ns"]) / NS_PER_MS

    def interval_ms(self, forward: int) -> float:
        return self.span_ms(forward - 1, forward)

    def gpu_ms(self, forward: int) -> float | None:
        return self.gpu.get(forward)

    def decodes(self, forward: int) -> int:
        return self.rows[forward].get("decodes") or 0

    def has_chunk(self, forward: int) -> bool:
        return bool(self.rows[forward].get("chunks"))

    def check(self, first: int, last: int, run_name: str) -> None:
        missing = [forward for forward in range(first, last + 1) if forward not in self.rows]
        assert not missing, f"{run_name}: the active rank logged no row for forwards {missing[:5]}"


def median_or_none(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def run_t_dec(run: dict, log: ActiveRank) -> dict:
    """T_dec of a run over its clean decode-only forwards, and over the baseline's alone (module docstring)."""
    decodes, settled = run["decodes"], run["settled_forward_ct"]
    base, last = run["base_forward_ct"], run["last_forward_ct"]
    log.check(settled - 1, last, run["name"])

    def decode_only(forward: int) -> bool:
        return not log.has_chunk(forward) and log.decodes(forward) == decodes

    clean = [forward for forward in range(settled + 1, last + 1)
             if decode_only(forward) and decode_only(forward - 1) and decode_only(forward - 2)]
    assert clean, f"{run['name']}: no clean decode-only forward"
    baseline = [forward for forward in clean if forward < base]
    gpu = [log.gpu_ms(forward) for forward in clean if log.gpu_ms(forward) is not None]
    return {"T_dec_ms": statistics.median(log.interval_ms(forward) for forward in clean),
            "T_dec_gpu_ms": median_or_none(gpu), "T_dec_n": len(clean),
            "T_dec_baseline_ms": median_or_none([log.interval_ms(forward) for forward in baseline]),
            "T_dec_baseline_n": len(baseline)}


def population_gaps(log: ActiveRank, run: dict, first: int, last: int) -> list[float]:
    """The population's gaps between tokens during an event's forwards first..last (module docstring)."""
    previous = next((forward for forward in range(first - 1, run["settled_forward_ct"] - 2, -1)
                     if log.decodes(forward) > 0), None)
    end = next((forward for forward in range(last + 1, run["last_forward_ct"] + 1) if log.decodes(forward) > 0),
               run["last_forward_ct"])
    gaps = []
    for forward in range(first, end + 1):
        if log.decodes(forward) > 0:
            if previous is not None:
                gaps.append(log.span_ms(previous, forward))
            previous = forward
    return gaps


# ----------------------------------------------------------------------------------------------- per event


@dataclass
class Injection:
    row: dict                    # injections.csv's
    chunks: list[dict]           # chunks.csv's, in order
    gaps: list[float]            # TBT, ms


def cell_fields(run: dict) -> dict:
    return {"engine": run["engine"], "batching": run["batching"], "c": run["chunk_tokens"], "B": run["decodes"],
            "K_d": run["decode_context_tokens"], "P": run["new_tokens"], "K": run["cached_tokens"]}


def summarize_injection(record: dict, run: dict, log: ActiveRank, t_dec: dict, engine_dir: str) -> Injection:
    """injections.csv's row of one injection and chunks.csv's of its chunks (module docstring)."""
    chunks = []
    for index, (forward, prefix, size) in enumerate(record["chunks"]):
        interval, gpu, row = log.interval_ms(forward), log.gpu_ms(forward), log.rows[forward]
        mixed = log.decodes(forward) > 0
        delta = interval - t_dec["T_dec_ms"] if mixed else interval
        delta_gpu = (None if gpu is None or (mixed and t_dec["T_dec_gpu_ms"] is None)
                     else gpu - t_dec["T_dec_gpu_ms"] if mixed else gpu)
        chunks.append({"engine_dir": engine_dir, **cell_fields(run), "run": run["name"], "injection": record["index"],
                       "rid": record["rid"], "j": index, "forward_ct": forward, "K_j": prefix, "c_j": size,
                       "decodes": log.decodes(forward), "decodes_ride_along": mixed, "interval_ms": interval,
                       "gpu_ms": gpu, "T_dec_ms": t_dec["T_dec_ms"], "delta_ms": delta, "delta_gpu_ms": delta_gpu,
                       "forward_mode": row.get("forward_mode"), "graph_mode": row.get("graph_mode"),
                       "padded_tokens": row.get("padded_tokens")})
    first, last = chunks[0]["forward_ct"], chunks[-1]["forward_ct"]
    log.check(first - 2, last, run["name"])
    deltas = [chunk["delta_ms"] for chunk in chunks]
    launch = log.interval_ms(first - 1) - t_dec["T_dec_ms"]
    graph_modes = [chunk["graph_mode"] for chunk in chunks]
    deltas_gpu = [chunk["delta_gpu_ms"] for chunk in chunks]
    gaps = population_gaps(log, run, first - 1, last)
    row = {"engine_dir": engine_dir, **cell_fields(run), "run": run["name"], "index": record["index"],
           "rid": record["rid"], "n_chunks": len(chunks), "first_forward_ct": first, "last_forward_ct": last,
           "target_forward_ct": record["target_forward_ct"], "late_forwards": record["late_forwards"],
           "expected_chunks": record["expected_chunks"],
           "chunks_decodes_ride_along": sum(chunk["decodes_ride_along"] for chunk in chunks),
           "T_dec_ms": t_dec["T_dec_ms"], "W_ms": launch + sum(deltas), "delta_launch_ms": launch,
           "W_gpu_ms": sum(deltas_gpu) if all(value is not None for value in deltas_gpu) else None,
           "delta_max_ms": max(launch, *deltas), "delta_median_ms": statistics.median(deltas),
           "chunk_graph_share": (sum(mode == "prefill_graph" for mode in graph_modes) / len(graph_modes)
                                 if all(mode is not None for mode in graph_modes) else None),
           "ttft_ms": launch + log.span_ms(first - 1, last), "tbt_n": len(gaps),
           "tbt_max_ms": max(gaps) if gaps else None,
           "sample": SAMPLE}
    return Injection(row, chunks, gaps)


def summarize_phantom(record: dict, run: dict, log: ActiveRank, t_dec: dict, settle: int, engine_dir: str) -> dict:
    """phantoms.csv's row of one phantom decode (module docstring)."""
    first, last = record["admission_forward_ct"] + 1 + settle, record["last_decode_forward_ct"]
    log.check(first - 1, last, run["name"])
    forwards = [forward for forward in range(first, last + 1) if log.decodes(forward) == run["decodes"] + 1]
    intervals = [log.interval_ms(forward) for forward in forwards]
    gpu = [log.gpu_ms(forward) for forward in forwards if log.gpu_ms(forward) is not None]
    median = median_or_none(intervals)
    gpu_median = median_or_none(gpu) if len(gpu) == len(forwards) else None
    return {"engine_dir": engine_dir, "engine": run["engine"], "B": run["decodes"],
            "K_d": run["decode_context_tokens"], "K": run["cached_tokens"], "run": run["name"],
            "index": record["index"], "rid": record["rid"], "admission_forward_ct": record["admission_forward_ct"],
            "last_decode_forward_ct": last, "late_forwards": record["late_forwards"], "n_forwards": len(forwards),
            "interval_median_ms": median, "T_dec_ms": t_dec["T_dec_ms"],
            "delta_ms": median - t_dec["T_dec_ms"] if median is not None else None,
            "gpu_median_ms": gpu_median,
            "delta_gpu_ms": (gpu_median - t_dec["T_dec_gpu_ms"]
                             if gpu_median is not None and t_dec["T_dec_gpu_ms"] is not None else None),
            "sample": "every decode forward of the phantom after its settle"}


# ----------------------------------------------------------------------------------------------- per cell


@dataclass
class Cell:
    row: dict                                            # cells.csv's
    injections: list[Injection] = field(default_factory=list)

    @property
    def group(self) -> tuple[str, int, int]:
        return self.row["batching"], self.row["B"], self.row["K_d"]


def cell_key(row: dict) -> tuple:
    return (BATCHING_ORDER.get(row["batching"], 9), row["batching"], row["B"], row["K_d"], row["c"], row["P"],
            row["K"], row["engine"])


def summarize_cells(injections: list[Injection], t_decs: dict[tuple[str, str], dict]) -> list[Cell]:
    """cells.csv's rows (module docstring); t_decs: (engine_dir, run) → run_t_dec's."""
    by_cell = defaultdict(list)
    for injection in injections:
        by_cell[tuple(injection.row[key] for key in ("engine", "B", "K_d", "P", "K"))].append(injection)
    cells = []
    for members in by_cell.values():
        first = members[0].row
        runs = sorted({(member.row["engine_dir"], member.row["run"]) for member in members})
        t_dec = statistics.median(t_decs[run]["T_dec_ms"] for run in runs)
        gpu = [t_decs[run]["T_dec_gpu_ms"] for run in runs if t_decs[run]["T_dec_gpu_ms"] is not None]
        baseline = [t_decs[run]["T_dec_baseline_ms"] for run in runs if t_decs[run]["T_dec_baseline_ms"] is not None]
        ttft = [member.row["ttft_ms"] for member in members]
        gaps = [gap for member in members for gap in member.gaps]
        w = statistics.median(member.row["W_ms"] for member in members)
        graph = [member.row["chunk_graph_share"] for member in members if member.row["chunk_graph_share"] is not None]
        w_gpu = [member.row["W_gpu_ms"] for member in members if member.row["W_gpu_ms"] is not None]
        row = {**{key: first[key] for key in ("engine", "batching", "c", "B", "K_d", "P", "K")},
               "runs": len(runs), "injections": len(members),
               "chunk_forwards": sum(member.row["n_chunks"] for member in members),
               "T_dec_ms": t_dec, "T_dec_gpu_ms": median_or_none(gpu),
               "T_dec_n": sum(t_decs[run]["T_dec_n"] for run in runs), "T_dec_baseline_ms": median_or_none(baseline),
               "W_ms": w, "W_gpu_ms": statistics.median(w_gpu) if len(w_gpu) == len(members) else None,
               "delta_max_ms": statistics.median(member.row["delta_max_ms"] for member in members),
               "delta_median_ms": statistics.median(member.row["delta_median_ms"] for member in members),
               "W_over_T_dec": w / t_dec if t_dec else None,
               "delta_launch_ms": statistics.median(member.row["delta_launch_ms"] for member in members),
               "chunk_graph_share": statistics.fmean(graph) if len(graph) == len(members) else None,
               "ttft_ms_mean": statistics.fmean(ttft), "ttft_ms_p50": percentile(ttft, 50),
               "ttft_ms_p75": percentile(ttft, 75), "ttft_ms_p99": percentile(ttft, 99),
               "tbt_n": len(gaps), "tbt_ms_mean": statistics.fmean(gaps) if gaps else None,
               "tbt_ms_p50": percentile(gaps, 50), "tbt_ms_p75": percentile(gaps, 75),
               "tbt_ms_p99": percentile(gaps, 99), "tbt_ms_max": max(gaps) if gaps else None,
               "late_injections": sum(member.row["late_forwards"] > 0 for member in members),
               "expected_chunks": all(member.row["expected_chunks"] for member in members), "sample": SAMPLE}
        cells.append(Cell(row, members))
    return sorted(cells, key=lambda cell: cell_key(cell.row))


# ----------------------------------------------------------------------------------------------- the fits


def chunk_features(size: int, prefix: int) -> list[float]:
    """A chunk's features in the cost model: [1, c, c (K_j + c/2), K_j]."""
    return [1.0, float(size), size * (prefix + size / 2), float(prefix)]


def summed_features(chunks: list[tuple[int, int]]) -> list[float]:
    """The W fit's features of a chunk list [(K_j, c_j)]: [n, Σ c_j, Σ c_j (K_j + c_j/2), Σ K_j]."""
    return [sum(column) for column in zip(*(chunk_features(size, prefix) for prefix, size in chunks))]


def predict(coefficients: dict, features: list[float]) -> float:
    return sum(coefficients[name] * value for name, value in zip(COST_TERMS, features))


def predict_delta(coefficients: dict, size: int, prefix: int) -> float:
    """Δ_pred of one chunk of size c after K_j cached tokens, in ms."""
    return predict(coefficients, chunk_features(size, prefix))


def least_squares(features: list[list[float]], targets: list[float], names: tuple[str, ...]) -> dict:
    """y ≈ X β by least squares: the columns scaled to unit norm, the normal equations solved by Gaussian
    elimination with partial pivoting. Returns {points, coefficients, R2, rel_error_median, rel_error_max}, or
    {points, reason} when there are fewer points than parameters or the system is singular."""
    n_points, n_parameters = len(features), len(names)
    if n_points < n_parameters:
        return {"points": n_points, "reason": f"{n_points} points < {n_parameters} parameters"}
    scales = [math.sqrt(sum(row[k] ** 2 for row in features)) for k in range(n_parameters)]
    if zero := [names[k] for k in range(n_parameters) if scales[k] == 0]:
        return {"points": n_points, "reason": f"singular: no point informs {', '.join(zero)}"}
    scaled = [[row[k] / scales[k] for k in range(n_parameters)] for row in features]
    system = [[sum(row[i] * row[k] for row in scaled) for k in range(n_parameters)]
              + [sum(row[i] * y for row, y in zip(scaled, targets))] for i in range(n_parameters)]
    for column in range(n_parameters):
        pivot = max(range(column, n_parameters), key=lambda index: abs(system[index][column]))
        if abs(system[pivot][column]) < SINGULAR_PIVOT:
            return {"points": n_points, "reason": f"singular: the points do not separate {names[column]} "
                                                  "from the other parameters"}
        system[column], system[pivot] = system[pivot], system[column]
        for index in range(column + 1, n_parameters):
            factor = system[index][column] / system[column][column]
            system[index] = [value - factor * pivot_value for value, pivot_value in zip(system[index], system[column])]
    solution = [0.0] * n_parameters
    for index in reversed(range(n_parameters)):
        solution[index] = (system[index][-1] - sum(system[index][k] * solution[k]
                                                   for k in range(index + 1, n_parameters))) / system[index][index]
    coefficients = {name: value / scale for name, value, scale in zip(names, solution, scales)}
    fitted = [sum(coefficients[name] * value for name, value in zip(names, row)) for row in features]
    mean = statistics.fmean(targets)
    total = sum((y - mean) ** 2 for y in targets)
    residual = sum((y - f) ** 2 for y, f in zip(targets, fitted))
    errors = [abs(f - y) / abs(y) for y, f in zip(targets, fitted) if y != 0]
    return {"points": n_points, "coefficients": coefficients, "R2": 1 - residual / total if total else None,
            "rel_error_median": median_or_none(errors), "rel_error_max": max(errors) if errors else None}


def cost_fit_points(cells: list[Cell], kind: str) -> tuple[list[list[float]], list[float]]:
    """The W fit's points (one per cell) or the chunk fit's (one per cell and chunk index), module docstring."""
    features, targets = [], []
    for cell in cells:
        if kind == "W":
            first = cell.injections[0].chunks
            features.append(summed_features([(chunk["K_j"], chunk["c_j"]) for chunk in first]))
            targets.append(cell.row["W_ms"])
            continue
        for index in range(max(len(injection.chunks) for injection in cell.injections)):
            members = [injection.chunks[index] for injection in cell.injections if len(injection.chunks) > index]
            features.append(chunk_features(members[0]["c_j"], members[0]["K_j"]))
            targets.append(statistics.median(chunk["delta_ms"] for chunk in members))
    return features, targets


def group_label(group: tuple) -> str:
    batching, decodes, decode_context = group
    return f"{batching} B{decodes} Kd{decode_context}"


def fit_row(group: tuple, kind: str, fit: dict, names: tuple[str, ...]) -> dict:
    """fits.csv's row of one fit, its coefficients in the module docstring's units."""
    row = {"batching": group[0], "B": group[1], "K_d": group[2], "fit": kind, "points": fit["points"],
           "status": "fitted" if "coefficients" in fit else "skipped", "reason": fit.get("reason"),
           "R2": fit.get("R2"), "rel_error_median": fit.get("rel_error_median"),
           "rel_error_max": fit.get("rel_error_max")}
    for name in COST_TERMS:
        column, scale, _ = COST_COLUMNS[name]
        value = fit.get("coefficients", {}).get(name) if name in names else None
        row[column] = value * scale if value is not None else None
    return row


def group_cells(cells: list[Cell]) -> dict[tuple, list[Cell]]:
    groups = defaultdict(list)
    for cell in cells:
        groups[cell.group].append(cell)
    return dict(sorted(groups.items(), key=lambda item: (BATCHING_ORDER.get(item[0][0], 9), *item[0])))


def cost_fits(cells: list[Cell]) -> dict[tuple, dict]:
    """(group, kind) → least_squares' result, kind W or chunk, per group (batching, B, K_d)."""
    fits = {}
    for group, members in group_cells(cells).items():
        for kind in ("W", "chunk"):
            fits[(group, kind)] = least_squares(*cost_fit_points(members, kind), COST_TERMS)
    return fits


def phantom_medians(phantoms: list[dict]) -> list[dict]:
    """Per (B, K_d, K): the median Δ_phantom over the phantoms, their count and forwards."""
    by_key = defaultdict(list)
    for row in phantoms:
        if row["delta_ms"] is not None:
            by_key[(row["B"], row["K_d"], row["K"])].append(row)
    return [{"B": decodes, "K_d": decode_context, "K": cached, "phantoms": len(rows),
             "forwards": sum(row["n_forwards"] for row in rows),
             "delta_ms": statistics.median(row["delta_ms"] for row in rows)}
            for (decodes, decode_context, cached), rows in sorted(by_key.items())]


def phantom_fits(medians: list[dict]) -> dict[tuple, dict]:
    """(B, K_d) → the fit of Δ_phantom = a_p + η_p K over the per-K medians, or its reason for none."""
    by_group = defaultdict(list)
    for row in medians:
        by_group[(row["B"], row["K_d"])].append(row)
    fits = {}
    for group, rows in by_group.items():
        if len(rows) < 2:
            fits[group] = {"points": len(rows), "reason": f"{len(rows)} K measured, 2 needed"}
        else:
            fits[group] = least_squares([[1.0, float(row["K"])] for row in rows], [row["delta_ms"] for row in rows],
                                        PHANTOM_TERMS)
    return fits


# ----------------------------------------------------------------------------------------------- H1, H1b


def round_up(value: int, step: int) -> int:
    return -(-value // step) * step


def prefill_deltas(coefficients: dict, new_tokens: int, cached_tokens: int, chunk_tokens: int) -> list[float]:
    """Δ_pred of each chunk of plan.chunk_split(P, c), K_j cumulative from K."""
    deltas, prefix = [], cached_tokens
    for size in e1_plan.chunk_split(new_tokens, chunk_tokens):
        deltas.append(predict_delta(coefficients, size, prefix))
        prefix += size
    return deltas


def predicted_sizes(cells: list[Cell]) -> list[int]:
    """The chunk sizes that the group's fit may predict (module docstring)."""
    measured = {min(cell.row["c"], cell.row["P"]) for cell in cells}
    return sorted(measured | set(range(round_up(min(measured), PREDICTION_STEP), max(measured) + 1, PREDICTION_STEP)))


def predicted_least_ttft(coefficients: dict, new_tokens: int, cached_tokens: int, epsilon: float, t_dec: float,
                         sizes: list[int], s_first: float) -> tuple[tuple[float, int] | None, list[int]]:
    """H1's prediction over the chunk sizes given: ((least TTFT, its c) or None, predicted_negative_c), module
    docstring."""
    best, negative = None, []
    for chunk_tokens in sorted({min(size, new_tokens) for size in sizes}):
        deltas = prefill_deltas(coefficients, new_tokens, cached_tokens, chunk_tokens)
        if max(deltas) > epsilon * t_dec:
            continue
        ttft = len(deltas) * t_dec + sum(max(delta, 0.0) for delta in deltas)
        if min(deltas) < 0:
            if ttft <= s_first:
                negative.append(chunk_tokens)
        elif best is None or ttft < best[0]:
            best = (ttft, chunk_tokens)
    return best, negative


def measured_bound(cells: list[Cell], epsilon: float) -> float:
    """H1's bound in ms, from the least W measured over the chunk sizes at one (P, K) (module docstring)."""
    return min(cell.row["W_ms"] for cell in cells) * (1 + epsilon) / epsilon


def h1_fit_bound(coefficients: dict, new_tokens: int, cached_tokens: int, epsilon: float) -> float | None:
    """(δ P (K + P/2) + γ P)(1 + ε)/ε in ms, at least 0; None if a or η, left out of it, is negative. γ < 0 stays in:
    without it δ, which makes up for it in the fit, would overstate the work."""
    if coefficients["a"] < 0 or coefficients["eta"] < 0:
        return None
    work = (coefficients["delta"] * new_tokens * (cached_tokens + new_tokens / 2) + coefficients["gamma"] * new_tokens)
    return max(work, 0.0) * (1 + epsilon) / epsilon


def prediction_fit(fits: dict, group: tuple) -> tuple[str | None, dict | None]:
    """The fit H1 and H1b predict with: the W fit, else the chunk fit; (None, None) without either."""
    for kind in ("W", "chunk"):
        if "coefficients" in fits.get((group, kind), {}):
            return kind, fits[(group, kind)]["coefficients"]
    return None, None


def h1_outcome(row: dict) -> str:
    """What an H1 row says by itself, without its K = 0 control (module docstring): H1_FAILS, H1_HOLDS, open or no
    verdict."""
    s_first = row["S_first_ms"]
    if row["measured_least_ttft_p50_ms"] is None:   # no measured c is feasible
        return H1_HOLDS if row["bound_ms"] > s_first else f"open: c < {row['measured_c'].split()[0]} not measured"
    if row["measured_least_ttft_p50_ms"] <= s_first:
        return H1_FAILS
    if row["fit"] is None:
        return "no verdict: no fit"
    if row["predicted_least_ttft_ms"] is not None and row["predicted_least_ttft_ms"] <= s_first:
        return H1_FAILS
    return "no verdict: the fit gives a negative added time" if row["predicted_negative_c"] else H1_HOLDS


def h1_rows(cells: list[Cell], fits: dict, analysis: dict) -> list[dict]:
    """h1.csv's H1 rows (module docstring): per mixed group, (P, K) and ε."""
    rows = []
    for group, members in group_cells(cells).items():
        if group[0] != "mixed":
            continue
        t_dec = statistics.median(cell.row["T_dec_ms"] for cell in members)
        kind, coefficients = prediction_fit(fits, group)
        sizes = predicted_sizes(members)
        at_zero = {}   # (P, ε) → the outcome of the K = 0 control, which sorts first
        for new_tokens, cached in sorted({(cell.row["P"], cell.row["K"]) for cell in members}):
            at = sorted((cell for cell in members if (cell.row["P"], cell.row["K"]) == (new_tokens, cached)),
                        key=lambda cell: cell.row["c"])
            s_first = analysis["ttft_slo_base_s"] * 1000 + analysis["ttft_slo_per_token_ms"] * new_tokens
            for epsilon in analysis["epsilons"]:
                feasible = [cell for cell in at if cell.row["delta_max_ms"] <= epsilon * t_dec]
                best = min(feasible, key=lambda cell: cell.row["ttft_ms_p50"]) if feasible else None
                row = {"test": "H1", "batching": group[0], "B": group[1], "K_d": group[2], "P": new_tokens,
                       "K": cached, "epsilon": epsilon, "T_dec_ms": t_dec, "S_first_ms": s_first,
                       "measured_c": " ".join(str(cell.row["c"]) for cell in at),
                       "measured_feasible_c": " ".join(str(cell.row["c"]) for cell in feasible),
                       "measured_least_ttft_p50_ms": best.row["ttft_ms_p50"] if best else None,
                       "measured_least_ttft_c": best.row["c"] if best else None, "fit": kind,
                       "predicted_sizes": f"{sizes[0]}..{sizes[-1]}", "predicted_least_ttft_ms": None,
                       "predicted_c": None, "predicted_negative_c": None, "bound_ms": measured_bound(at, epsilon),
                       "fit_bound_ms": None}
                if coefficients is not None:
                    predicted, negative = predicted_least_ttft(coefficients, new_tokens, cached, epsilon, t_dec, sizes,
                                                               s_first)
                    row["predicted_least_ttft_ms"], row["predicted_c"] = predicted if predicted else (None, None)
                    row["predicted_negative_c"] = f"{negative[0]}..{negative[-1]}" if negative else None
                    row["fit_bound_ms"] = h1_fit_bound(coefficients, new_tokens, cached, epsilon)
                outcome = h1_outcome(row)
                if cached == 0:
                    at_zero[(new_tokens, epsilon)] = outcome
                row["at_K0"] = control = at_zero.get((new_tokens, epsilon), "not measured")
                row["verdict"] = (outcome if outcome != H1_HOLDS else H1_WITHOUT_CONTEXT if control == H1_HOLDS
                                  else H1_FROM_CONTEXT if control == H1_FAILS
                                  else f"{H1_FROM_CONTEXT} (K = 0 open)" if control.startswith("open")
                                  else f"H1 holds, cause unknown (K = 0 {control})")
                rows.append(row)
    return rows


def budget_clock(cells: list[Cell]) -> tuple[str, str]:
    """H1b's clock over a mixed group: the keys of a chunk forward's time and of T_dec in it (module docstring)."""
    if all(cell.row["T_dec_gpu_ms"] is not None and cell.row["W_gpu_ms"] is not None for cell in cells):
        return "gpu_ms", "T_dec_gpu_ms"
    return "interval_ms", "T_dec_ms"


def measured_budget(cells: list[Cell], gap_ms: float, key: str) -> int | None:
    """H1b's rule, at one K: the largest measured c whose every chunk forward takes gap_ms at most (key: budget_clock's);
    None if none does."""
    meets = defaultdict(lambda: True)
    for cell in cells:
        meets[cell.row["c"]] &= all(chunk[key] <= gap_ms for injection in cell.injections
                                    for chunk in injection.chunks)
    return max((c for c, met in meets.items() if met), default=None)


def predicted_budget(coefficients: dict, t_dec: float, gap_ms: float, cached: int, sizes: list[int]) -> int | None:
    """The same by the fit, over the chunk sizes given."""
    return max((c for c in sizes if t_dec + predict_delta(coefficients, c, cached) <= gap_ms), default=None)


def h1b_rows(cells: list[Cell], fits: dict, analysis: dict) -> list[dict]:
    """h1.csv's H1b rows (module docstring): per mixed group and measured K >= 32k (one row with K None if none)."""
    rows = []
    for group, members in group_cells(cells).items():
        if group[0] != "mixed":
            continue
        key, t_dec_key = budget_clock(members)
        t_dec = statistics.median(cell.row[t_dec_key] for cell in members)
        s_gap = analysis["gap_target_factor"] * t_dec
        kind, coefficients = prediction_fit(fits, group)
        sizes = predicted_sizes(members)
        at_zero = [cell for cell in members if cell.row["K"] == 0]
        tau_measured = measured_budget(at_zero, s_gap, key)
        tau_predicted = predicted_budget(coefficients, t_dec, s_gap, 0, sizes) if coefficients is not None else None
        base = {"test": "H1b", "batching": group[0], "B": group[1], "K_d": group[2], "clock": CLOCKS[key],
                "T_dec_ms": t_dec, "S_gap_ms": s_gap,
                "measured_c_at_K0": " ".join(map(str, sorted({cell.row["c"] for cell in at_zero}))),
                "tau_measured": tau_measured, "fit": kind, "predicted_sizes": f"{sizes[0]}..{sizes[-1]}",
                "tau_predicted": tau_predicted}
        long_contexts = sorted({cell.row["K"] for cell in members if cell.row["K"] >= H1B_MIN_CONTEXT})
        for cached in long_contexts or [None]:
            row = {**base, "K": cached, "violations": None, "chunk_forwards": None, "predicted_violation": None}
            times = [chunk[key] for cell in members if (cell.row["c"], cell.row["K"]) == (tau_measured, cached)
                     for injection in cell.injections for chunk in injection.chunks]
            if times:
                row["violations"], row["chunk_forwards"] = sum(time > s_gap for time in times), len(times)
            if cached is not None and tau_predicted is not None:
                row["predicted_violation"] = t_dec + predict_delta(coefficients, tau_predicted, cached) > s_gap
            rows.append(row)
    return rows


# ----------------------------------------------------------------------------------------------- the campaign


def engine_dirs(campaign_dir: Path, name: str) -> list[Path]:
    """The engine's starts, <name>-<attempt>, in attempt order (run.py's)."""
    starts = [path for path in campaign_dir.glob(f"{name}-*") if path.name[len(name) + 1:].isdigit()]
    return sorted(starts, key=lambda path: int(path.name[len(name) + 1:]))


@dataclass
class Summary:
    campaign_dir: Path
    config: dict                 # the campaign's resolved e1.yaml
    planned: list[tuple[str, str]]   # the plan's measured runs: (engine, run)
    runs: list[dict]             # the run records summarized
    t_decs: dict[tuple[str, str], dict]
    chunks: list[dict]
    injections: list[Injection]
    cells: list[Cell]
    phantoms: list[dict]
    phantom_medians: list[dict]
    fits: dict
    phantom_fits: dict
    h1: list[dict]
    h1b: list[dict]
    problems: list[str]          # runs recorded and not summarized, with the reason
    recorded: set[tuple[str, str]]          # (engine, run) of every measured run with a run record
    measured_by_dir: dict[str, set[str]]    # engine start → its measured runs with a run record


def summarize_campaign(campaign_dir: Path) -> Summary:
    """Every measured run with a run record (module docstring); a run whose step rows do not fit its records is
    reported in problems, not summarized."""
    raw_config = e1_plan.read_config(campaign_dir / "e1.yaml")
    config = e1_plan.campaign_config(raw_config, campaign_dir.name)
    campaign_plan = e1_plan.plan(raw_config, campaign_dir.name)
    planned = [(name, run.name) for name, runs in campaign_plan.runs.items() for run in runs if not run.warmup]
    settle = config["pacing"]["phantom_settle_iterations"]
    runs, t_decs, injections, phantoms, problems, recorded, measured_by_dir = [], {}, [], [], [], set(), {}
    for records_path in sorted(campaign_dir.glob(f"*/{RECORDS_FILE}")):
        engine_dir = records_path.parent.name
        records = read_jsonl(records_path)
        measured = [record for record in records if record["record"] == "run" and record["kind"] != "warmup"]
        measured_by_dir[engine_dir] = {run["name"] for run in measured}
        recorded |= {(run["engine"], run["name"]) for run in measured}
        if not measured:
            continue
        log = ActiveRank.read(records_path.parent, measured[0]["active_rank"])
        for run in measured:
            events = [record for record in records
                      if record["record"] in ("injection", "phantom") and record["run"] == run["name"]]
            try:
                t_dec = run_t_dec(run, log)
                run_injections = [summarize_injection(record, run, log, t_dec, engine_dir)
                                  for record in events if record["record"] == "injection"]
                run_phantoms = [summarize_phantom(record, run, log, t_dec, settle, engine_dir)
                                for record in events if record["record"] == "phantom"]
            except (AssertionError, KeyError) as error:   # reported in the summary, not guessed
                problems.append(f"{engine_dir} {run['name']}: not summarized: {type(error).__name__}: {error}")
                continue
            runs.append({**run, "engine_dir": engine_dir})
            t_decs[(engine_dir, run["name"])] = t_dec
            injections += run_injections
            phantoms += run_phantoms
    cells = summarize_cells(injections, t_decs)
    fits = cost_fits(cells)
    medians = phantom_medians(phantoms)
    return Summary(campaign_dir, config, planned, runs, t_decs,
                   [chunk for injection in injections for chunk in injection.chunks], injections, cells, phantoms,
                   medians, fits, phantom_fits(medians), h1_rows(cells, fits, config["analysis"]),
                   h1b_rows(cells, fits, config["analysis"]), problems, recorded, measured_by_dir)


def fit_rows(summary: Summary) -> list[dict]:
    """fits.csv's rows: the cost fits per group, then the phantom fits."""
    rows = [fit_row(group, kind, fit, COST_TERMS) for (group, kind), fit in summary.fits.items()]
    rows += [fit_row(("phantom", decodes, decode_context), "phantom", fit, PHANTOM_TERMS)
             for (decodes, decode_context), fit in sorted(summary.phantom_fits.items())]
    return rows


def failure_resolved(campaign_dir: Path, record: dict, recorded: set[tuple[str, str]],
                     measured_by_dir: dict[str, set[str]]) -> bool:
    """Whether a failure no longer stands (module docstring)."""
    if record.get("run") and record["run"] != "warmup":
        return (record["engine"], record["run"]) in recorded
    later = [path for path in engine_dirs(campaign_dir, record["engine"])
             if int(path.name[len(record["engine"]) + 1:]) > record["attempt"]]
    return any(measured_by_dir.get(path.name) for path in later)


def campaign_lines(summary: Summary) -> list[str]:
    """The summary's end: the runs not measured, the failures resolved since and those standing."""
    lines = []
    missing = defaultdict(list)
    for engine_name, run in summary.planned:
        if (engine_name, run) not in summary.recorded:
            missing[engine_name].append(run)
    if missing:
        planned_per_engine = defaultdict(int)
        for engine_name, _ in summary.planned:
            planned_per_engine[engine_name] += 1
        lines.append("not measured: " + "; ".join(
            f"{engine_name} {', '.join(runs)}" if len(runs) <= NOT_MEASURED_NAMES
            else f"{engine_name} {len(runs)} of {planned_per_engine[engine_name]} runs"
            for engine_name, runs in missing.items()))
    finished = {(step["engine"], step["run"]) for step in read_optional_jsonl(summary.campaign_dir / "steps.jsonl")
                if step["status"] == "finished"}
    if unrecorded := sorted(finished - summary.recorded):
        lines.append("finished in steps.jsonl without a run record: "
                     + ", ".join(f"{engine_name} {run}" for engine_name, run in unrecorded))
    failures = read_optional_jsonl(summary.campaign_dir / "failures.jsonl")
    standing, resolved = [], {}
    for record in failures:
        if failure_resolved(summary.campaign_dir, record, summary.recorded, summary.measured_by_dir):
            resolved.setdefault((record["engine"], record["status"], record.get("run")), []).append(record["attempt"])
        else:
            standing.append(record)
    if failures:
        lines.append(f"failures (failures.jsonl): {len(failures)}"
                     + (f", {len(failures) - len(standing)} resolved since" if resolved else ""))
    for (engine_name, status, run), attempts in resolved.items():
        lines.append(f"  {engine_name} attempt{'s' * (len(attempts) > 1)} {', '.join(map(str, attempts))} {status}"
                     + (f" at {run}: resolved, the run measured since" if run and run != "warmup"
                        else (f" at {run}" if run else "") + ": resolved, a later engine start measured runs"))
    for record in standing:
        lines.append(f"  {Path(record['engine_dir']).name} {record['status']}"
                     + (f" at {record['run']}" if record.get("run") else "")
                     + f": {record['traceback'].strip().splitlines()[-1]}")
        lines += [f"    server.log: {line}" for line in record.get("server_log") or []]
    return lines


# ----------------------------------------------------------------------------------------------- summary.txt


def table(columns: list[str], rows: list[list]) -> list[str]:
    cells = [columns] + [[format_number(value) for value in row] for row in rows]
    widths = [max(len(row[index]) for row in cells) for index in range(len(columns))]
    return ["  " + "  ".join(value.rjust(width) for value, width in zip(row, widths)) for row in cells]


def coefficient_text(fit: dict, names: tuple[str, ...], labels: dict[str, str]) -> str:
    parts = []
    for name in names:
        _, scale, unit = COST_COLUMNS[name]
        parts.append(f"{labels.get(name, name)} {format_number(fit['coefficients'][name] * scale)} {unit}")
    return ", ".join(parts)


def negative_terms(fit: dict) -> list[str]:
    """The labels of a cost fit's negative coefficients (module docstring)."""
    return [COST_LABELS.get(name, name) for name in COST_TERMS if fit.get("coefficients", {}).get(name, 0.0) < 0]


def fit_quality(fit: dict, n_parameters: int) -> str:
    r2 = "-" if fit["R2"] is None else f"{fit['R2']:.4f}"
    errors = ("-" if fit["rel_error_median"] is None
              else f"median {fit['rel_error_median']:.1%}, max {fit['rel_error_max']:.1%}")
    exact = " (as many points as parameters: exact by construction)" if fit["points"] == n_parameters else ""
    return f"{fit['points']} points{exact}, R² {r2}, |rel. error| {errors}"


def h1_tally(summary: Summary) -> list[str]:
    """H1's verdicts over the rows with a context, counted; and what eager chunks do to them."""
    verdicts = Counter(row["verdict"] for row in summary.h1 if row["K"] > 0)
    if not verdicts:
        return []
    lines = ["  at K > 0: " + "; ".join(f"{count} {verdict}" for verdict, count in verdicts.most_common())]
    shares = [cell.row["chunk_graph_share"] for cell in summary.cells if cell.group[0] == "mixed"]
    eager = sum(share is not None and share < 1 for share in shares)
    if eager and any(verdict != H1_FAILS and not verdict.startswith(H1_FROM_CONTEXT) for verdict in verdicts):
        lines.append(f"  {eager} of {len(shares)} mixed cells ran chunks eagerly: their launch is part of a chunk's own "
                     "cost; small_graphs and qwen35_small_graphs, all on prefill graphs, take it away")
    return lines


def describe(summary: Summary) -> str:
    """summary.txt (module docstring)."""
    config = summary.config
    checkout_path = summary.campaign_dir / "checkout.txt"
    checkout = checkout_path.read_text().strip() if checkout_path.exists() else "?"
    kinds = defaultdict(int)
    for run in summary.runs:
        kinds[run["kind"]] += 1
    n_clean = sum(t_dec["T_dec_n"] for t_dec in summary.t_decs.values())
    n_phantom = sum(row["n_forwards"] for row in summary.phantoms)
    lines = [f"E1 {config['campaign']} (checkout {checkout}): {len(summary.runs)} of {len(summary.planned)} planned "
             f"measured runs summarized ({kinds['injection']} injection, {kinds['phantom']} phantom), "
             f"{len({run['engine'] for run in summary.runs})} engines, replica {config['active_rank']} active",
             f"sample: {SAMPLE} (n = {len(summary.chunks)} chunk forwards, {len(summary.injections)} injections); "
             f"T_dec per run over its clean decode-only forwards (n = {n_clean} over {len(summary.t_decs)} runs); "
             f"phantoms over their measured decode forwards (n = {n_phantom}); whole runs from the step log, not "
             "sampled or traced forwards. Times in ms; TTFT = e2e (one output token)"]
    drift = [abs(t_dec["T_dec_baseline_ms"] / t_dec["T_dec_ms"] - 1) for t_dec in summary.t_decs.values()
             if t_dec["T_dec_baseline_ms"] is not None]
    if drift:
        lines.append(f"T_dec drift, baseline alone vs whole run: |difference| median {statistics.median(drift):.1%}, "
                     f"max {max(drift):.1%} over {len(drift)} runs")
    if summary.cells:
        lines += ["", "per cell (medians over its injections; Δ_med, Δ_max an injection's median and max Δ_j, "
                      "Δ_launch the first chunk's launch, in the forward before it, W = Δ_launch + Σ Δ_j, W_gpu from "
                      "GPU times; graph: share of the chunk forwards on a prefill graph, the others eager; TBT pooled; "
                      "late: injections after their target forward):"]
        columns = ["batching", "c", "B", "K_d", "P", "K", "n_inj", "n_chunks", "T_dec", "Δ_med", "Δ_max",
                   "Δ_launch", "W", "W_gpu", "graph", "W/T_dec", "TTFT_p50", "TBT_p99", "max_gap", "late"]
        keys = ["batching", "c", "B", "K_d", "P", "K", "injections", "chunk_forwards", "T_dec_ms", "delta_median_ms",
                "delta_max_ms", "delta_launch_ms", "W_ms", "W_gpu_ms", "chunk_graph_share", "W_over_T_dec",
                "ttft_ms_p50", "tbt_ms_p99", "tbt_ms_max", "late_injections"]
        lines += table(columns, [[cell.row[key] for key in keys] for cell in summary.cells])
        unexpected = [cell.row for cell in summary.cells if not cell.row["expected_chunks"]]
        if unexpected:
            lines.append("  chunks other than plan.chunk_split(P, c) in: " + ", ".join(
                f"{row['engine']} P{row['P']} K{row['K']}" for row in unexpected))
        lines += ["", "fits, per chunk Δ = a + γ c + δ c (K_j + c/2) + η K_j (W: one point per cell, y = its median W; "
                      "chunk: one point per cell and chunk index, y = the median Δ_j):"]
        for (group, kind), fit in summary.fits.items():
            lines.append(f"  {group_label(group)} {kind}: " + (
                f"{fit_quality(fit, len(COST_TERMS))}: {coefficient_text(fit, COST_TERMS, COST_LABELS)}"
                if "coefficients" in fit else f"skipped: {fit['reason']}"))
            if negative := negative_terms(fit):
                lines.append(f"    {', '.join(negative)} < 0, not physical: the model misses a cost that depends on c "
                             "(eager launches); read its sums, not its terms")
    if summary.phantom_medians:
        lines += ["", "phantoms (Δ = a phantom's median interval over its decode forwards with B + 1 decodes, after "
                      "its settle, - T_dec; median over the phantoms per K):"]
        for (decodes, decode_context), fit in sorted(summary.phantom_fits.items()):
            medians = [row for row in summary.phantom_medians if (row["B"], row["K_d"]) == (decodes, decode_context)]
            lines.append(f"  B{decodes} Kd{decode_context}: " + "; ".join(
                f"K {row['K']} Δ {format_number(row['delta_ms'])} ({row['phantoms']} phantoms, {row['forwards']} "
                "forwards)" for row in medians))
            labels = {"a": "a_p", "eta": "η_p"}
            lines.append("    fit Δ = a_p + η_p K: " + (
                f"{fit_quality(fit, len(PHANTOM_TERMS))}: {coefficient_text(fit, PHANTOM_TERMS, labels)}"
                if "coefficients" in fit else f"skipped: {fit['reason']}"))
    analysis = config["analysis"]
    if summary.h1 or any(cell.group[0] != "mixed" for cell in summary.cells):
        lines += ["", f"H1 (T_dec the group's median; feasible: Δ_max <= ε T_dec; S_first = "
                      f"{analysis['ttft_slo_base_s']} s + {analysis['ttft_slo_per_token_ms']} ms x P; bound = the "
                      "least W measured x (1 + ε)/ε; predicted over the chunk sizes measured, no further. H1's claim is a "
                      "\"holds\" from the context; open: no measured c meets both, a smaller one may):"]
        lines += h1_tally(summary)
        for row in summary.h1:
            measured = (f"measured c {row['measured_least_ttft_c']} TTFT p50 "
                        f"{format_number(row['measured_least_ttft_p50_ms'])}"
                        if row["measured_least_ttft_c"] is not None
                        else f"measured none of c in {{{row['measured_c'].replace(' ', ', ')}}}")
            if row["fit"] is None:
                predicted = "predicted: no fit"
            elif row["predicted_c"] is None:
                predicted = f"predicted ({row['fit']} fit) no c of {row['predicted_sizes']} feasible"
            else:
                predicted = (f"predicted ({row['fit']} fit) c {row['predicted_c']} TTFT "
                             f"{format_number(row['predicted_least_ttft_ms'])}")
            if row["predicted_negative_c"]:
                predicted += f", c {row['predicted_negative_c']} left out (Δ < 0)"
            lines.append(f"  {group_label((row['batching'], row['B'], row['K_d']))} P{row['P']} K{row['K']} "
                         f"ε {row['epsilon']}: {measured}; {predicted}; bound {format_number(row['bound_ms'])}; "
                         f"S_first {format_number(row['S_first_ms'])}: {row['verdict']}")
        for group in group_cells(summary.cells):
            if group[0] != "mixed":
                lines.append(f"  {group_label(group)}: the decodes wait for every chunk's whole forward (Δ_j = "
                             "the forward > T_dec), so no c meets ε < 1")
    if summary.h1b:
        lines += ["", f"H1b (S_gap = {analysis['gap_target_factor']} T_dec; τ* measured over the K = 0 cells, "
                      "predicted over the chunk sizes measured; a forward's GPU time, or its wall interval, which holds "
                      "the next one's launch, where the step log lacks it):"]
        by_group = defaultdict(list)
        for row in summary.h1b:
            by_group[(row["batching"], row["B"], row["K_d"])].append(row)
        for group, rows in by_group.items():
            first = rows[0]
            tau_measured = (first["tau_measured"] if first["tau_measured"] is not None
                            else f"none of c in {{{first['measured_c_at_K0'].replace(' ', ', ')}}}"
                            if first["measured_c_at_K0"] else "not measured (no K = 0 cell)")
            tau_predicted = (f"{first['tau_predicted']} ({first['fit']} fit)" if first["tau_predicted"] is not None
                             else "none" if first["fit"] else "no fit")
            tau_predicted += f" of {first['predicted_sizes']}" if first["fit"] else ""
            lines.append(f"  {group_label(group)}, {first['clock']}: S_gap {format_number(first['S_gap_ms'])}; τ* "
                         f"measured {tau_measured}, predicted {tau_predicted}")
            for row in rows:
                if row["K"] is None:
                    lines.append(f"    K >= {H1B_MIN_CONTEXT}: not measured")
                    continue
                measured = (f"{row['violations']}/{row['chunk_forwards']} chunk forwards of c {first['tau_measured']} "
                            "over S_gap" if row["chunk_forwards"] is not None else "not measured")
                predicted = ("not predicted" if row["predicted_violation"] is None
                             else f"c {first['tau_predicted']} " + ("over S_gap" if row["predicted_violation"]
                                                                    else "within S_gap"))
                lines.append(f"    K {row['K']}: measured {measured}; predicted {predicted}")
    end = campaign_lines(summary) + [f"not summarized: {problem}" for problem in summary.problems]
    if end:
        lines += ["", *end]
    return "\n".join(lines) + "\n"


def write_outputs(summary: Summary) -> str:
    """The CSVs and summary.txt into the campaign directory; returns summary.txt."""
    out = summary.campaign_dir
    write_csv(out / "chunks.csv", summary.chunks)
    write_csv(out / "injections.csv", [injection.row for injection in summary.injections])
    write_csv(out / "cells.csv", [cell.row for cell in summary.cells])
    write_csv(out / "phantoms.csv", summary.phantoms)
    write_csv(out / "fits.csv", fit_rows(summary))
    write_csv(out / "h1.csv", summary.h1 + summary.h1b)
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
