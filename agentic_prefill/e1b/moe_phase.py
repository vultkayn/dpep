"""E1b's MoE phase and pre-barrier latency against the chunk size c and the number m of replicas that prefill on the same
forward (README "The MoE phase"): the traced windows' costs (windows.py) and the step logs, for every run, m = 1
included. summarize.py calls run_samples per run, then cell_rows and describe. Standard library only.

Units: ms, rows (tokens). The forwards sampled, stated in summary.txt:
- traced, sampled: the traced injection's chunk forwards inside its window, and the window's decode-only forwards
  before it (m = 0), the profiler running;
- step log, whole runs: every chunk forward of every untraced injection, and its prefills.
Only a forward on which exactly the run's m replicas prefill, each a full chunk of min(c, P) tokens, is kept: a prefill
that reached its forward late, or a prefill's last partial chunk, is neither the m nor the c of its cell.

Per traced forward (moe_forwards.csv; every time is summed over the model's MoE layers, analysis/traces.py):
- router_ms: the gate's matrix product, then the softmax and top-k that pick the experts (one kernel);
- moe_ms: the rest of the MoE phase, WITHOUT the router: the experts, the copy and norm of the gathered rows, the
  simulated routing and launch gaps. moe_phase_ms, both together, runs from the gather's end to the combine's start;
- experts_ms, inside moe_ms: from the sort of the rows by expert to the combine; simulated_routing_ms, inside moe_ms
  too: the kernel with which SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS=1 (configs/engine.yaml) overwrites the router's
  choice. It runs after the router and replaces none of it: router_ms is what serving without the variable pays.
  All these are means over the replicas, which all run the phase on the same gathered rows; router_ms, so moe_ms, and
  experts_ms are None where a layer's kernels do not show them;
- transfer_ms: the gathers and combines themselves, mean over the replicas, without the waits;
- pre_barrier_prefill_ms, pre_barrier_decode_ms: worker_cost_ms, a replica's own work in each layer up to its gather
  (attention, norms, projections; layer 0's with the LM head and sampling of the forward before), mean over the m
  replicas that prefill and over the others. SGLang routes after the gather, so neither holds the router;
  *_no_router_ms take out what the traces show of it before a gather (0 unless SGLang changes);
- rows: Σ local_tokens over the replicas, the real ones; gathered_rows: Σ padded_tokens, the rows the router and the
  experts run on. In MAX_LEN every replica is padded to the largest one's capture bucket, whatever m.
  padding_mode: the chunk forwards' only.

Per cell (moe.csv: engine, P, K, m; m = 0 pooled over a layout's engines): medians over the traced forwards; from the
step log, iteration_ms, the median over the forwards of the latency of one (result to result, mean over the
replicas; m = 0: T_dec), and e2e_ms, each prefill's latency from the result of the forward before its first chunk to
its last chunk's (its TTFT too: one output token): mean, p50, p75, p99 over the prefills.
"""
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from agentic_prefill.e2.summarize import percentile

SAMPLE_TRACES = "the traced injection's chunk forwards and the decode-only ones before it (m = 0), sampled"
SAMPLE_STEPS = "every chunk forward and prefill of the untraced injections, whole runs"
MEDIANS = ("rows", "gathered_rows", "router_ms", "moe_ms", "experts_ms", "simulated_routing_ms", "moe_phase_ms",
           "transfer_ms", "pre_barrier_prefill_ms", "pre_barrier_decode_ms", "pre_barrier_prefill_no_router_ms", "pre_barrier_decode_no_router_ms")
CELL_KEYS = ("layout", "d", "t", "batching", "c", "B_r", "K_d", "P", "K", "m")


@dataclass
class Samples:
    forwards: list[dict] = field(default_factory=list)      # moe_forwards.csv's
    iterations: list[dict] = field(default_factory=list)    # {**cell keys, iteration_ms}: the step log's
    prefills: list[dict] = field(default_factory=list)      # {**cell keys, e2e_ms}
    misaligned: int = 0                                     # injections whose prefills did not start together

    def extend(self, other: "Samples") -> None:
        self.forwards += other.forwards
        self.iterations += other.iterations
        self.prefills += other.prefills
        self.misaligned += other.misaligned


def mean_of(rank_costs: list[dict], key: str) -> float | None:
    """The mean of a cost over the ranks; None without ranks, or if one has none (an older reduction's rows)."""
    values = [costs.get(key) for costs in rank_costs]
    return statistics.fmean(values) if values and None not in values else None


def less(value: float | None, part: float | None) -> float | None:
    return None if value is None or part is None else value - part


def forward_row(cell: dict, run: dict, window: dict, engine_dir: str, forward: int, prefix: int | None, costs: dict,
                logs: list, prefilling: list[int]) -> dict:
    """moe_forwards.csv's row of one traced forward (module docstring)."""
    ranks = costs["ranks"]
    steps = [log.rows[forward] for log in logs]
    prefill = [ranks[rank] for rank in prefilling]
    decode = [ranks[rank] for rank in range(len(ranks)) if rank not in prefilling]
    router, phase = mean_of(ranks, "router_ms"), mean_of(ranks, "moe_ms")   # trace_costs.jsonl's moe_ms: the phase
    local, padded = ([step.get(key) for step in steps] for key in ("local_tokens", "padded_tokens"))
    row = {"engine_dir": engine_dir, "run": run["name"], "profile_id": window["profile_id"], "forward_ct": forward,
           **cell, "K_j": prefix, "rows": None if None in local else sum(local),
           "gathered_rows": None if None in padded else sum(padded),
           "graph_mode": steps[0].get("graph_mode"),
           # The step log gives every decode graph SGLang's default mode, whatever the graph was captured in.
           "padding_mode": None if steps[0].get("graph_mode") == "decode_graph" else steps[0].get("padding_mode"),
           "router_ms": router, "moe_ms": less(phase, router), "moe_phase_ms": phase,
           **{key: mean_of(ranks, key) for key in ("experts_ms", "simulated_routing_ms", "transfer_ms")}}
    for name, members in (("prefill", prefill), ("decode", decode)):
        own = mean_of(members, "worker_cost_ms")
        row[f"pre_barrier_{name}_ms"] = own
        row[f"pre_barrier_{name}_no_router_ms"] = less(own, mean_of(members, "pre_barrier_router_ms"))
    routed = [costs_.get("pre_barrier_router_ms") for costs_ in ranks]
    return row | {"router_before_gather": None if None in routed else any(value > 0 for value in routed),
                  "interval_traced_ms": statistics.fmean(log.interval_ms(forward) for log in logs)}


def run_samples(run: dict, fields: dict, events: list[dict], logs: list, window: dict | None,
                costs: dict[int, dict], baseline: list[int], engine_dir: str) -> Samples:
    """One run's samples (module docstring). fields: the run's cell, summarize.py's cell_fields. events: its injection
    records, m per index. costs: the window's rows of trace_costs.jsonl by forward, empty if it did not reduce.
    baseline: the window's decode-only forwards (summarize.py window_baseline)."""
    m, full = run.get("aligned_prefills", 1), min(run["chunk_tokens"], run["new_tokens"])
    cell = {key: fields[key] for key in CELL_KEYS if key != "m"} | {"m": m}
    samples = Samples()
    by_index = defaultdict(list)
    for record in events:
        by_index[record["index"]].append(record)
    for members in by_index.values():
        assert len(members) == m, (run["name"], "prefills of one injection", len(members), "expected", m)
        chunks_at = defaultdict(dict)   # forward → rank → (K_j, c_j)
        for record in members:
            for forward, prefix, size in record["chunks"]:
                chunks_at[forward][record["rank"]] = (prefix, size)
        kept = {forward: chunks for forward, chunks in sorted(chunks_at.items())
                if len(chunks) == m and all(size == full for _, size in chunks.values())}
        together = len({record["chunks"][0][0] for record in members}) == 1
        samples.misaligned += not together
        if not members[0].get("traced"):
            samples.iterations += [{**cell, "iteration_ms": statistics.fmean(log.interval_ms(forward) for log in logs)}
                                   for forward in kept]
            samples.prefills += [{**cell, "e2e_ms": logs[record["rank"]].span_ms(record["chunks"][0][0] - 1,
                                                                                record["chunks"][-1][0])}
                                 for record in members if together]
        elif costs:
            samples.forwards += [
                forward_row(cell, run, window, engine_dir, forward, next(iter(chunks.values()))[0], costs[forward],
                            logs, sorted(chunks)) for forward, chunks in kept.items() if forward in costs]
    samples.forwards += [forward_row(cell | {"m": 0}, run, window, engine_dir, forward, None, costs[forward], logs, [])
                         for forward in baseline]
    return samples


def cell_key(row: dict) -> tuple:
    """A row's cell: its engine's grid point and m; m = 0 is the layout's alone, whatever the engine's c."""
    if row["m"] == 0:
        return tuple(None if key in ("c", "P", "K") else row[key] for key in CELL_KEYS)
    return tuple(row[key] for key in CELL_KEYS)


def most_common(values: list) -> str | None:
    """The values by count, most first, joined by '/'; None if none."""
    counts = Counter(value for value in values if value is not None)
    return "/".join(value for value, _ in counts.most_common()) or None


def cell_rows(samples: Samples, decode_ms: list[dict]) -> list[dict]:
    """moe.csv's rows (module docstring). decode_ms: {**cell keys, m: 0, iteration_ms} per run, its T_dec."""
    groups = defaultdict(lambda: defaultdict(list))
    for name, rows in (("forwards", samples.forwards), ("iterations", samples.iterations + decode_ms),
                       ("prefills", samples.prefills)):
        for row in rows:
            groups[cell_key(row)][name].append(row)
    cells = []
    for key, group in groups.items():
        forwards, e2e = group["forwards"], [row["e2e_ms"] for row in group["prefills"]]
        cell = dict(zip(CELL_KEYS, key)) | {"traced_forwards": len(forwards)}
        for name in MEDIANS:
            values = [row[name] for row in forwards if row[name] is not None]
            cell[name] = statistics.median(values) if values else None
        cell |= {"no_router_split": sum(row["router_ms"] is None for row in forwards),
                 "graph_mode": most_common([row["graph_mode"] for row in forwards]),
                 "padding_mode": most_common([row["padding_mode"] for row in forwards]),
                 "iterations": len(group["iterations"]),
                 "iteration_ms": statistics.median(row["iteration_ms"] for row in group["iterations"])
                 if group["iterations"] else None,
                 "prefills": len(e2e), "e2e_ms_mean": statistics.fmean(e2e) if e2e else None,
                 **{f"e2e_ms_p{q}": percentile(e2e, q) for q in (50, 75, 99)}}
        cells.append(cell)
    return sorted(cells, key=lambda cell: (cell["d"], cell["batching"], cell["m"] > 0, cell["P"] or 0, cell["K"] or 0,
                                           cell["c"] or 0, cell["m"]))


def describe(samples: Samples, cells: list[dict], table) -> list[str]:
    """summary.txt's lines on the MoE phase. table: e1/summarize.py's."""
    if not cells:
        return []
    known = [row for row in samples.forwards if row["router_before_gather"] is not None]
    before = sum(row["router_before_gather"] for row in known)
    no_split = sum(row["router_ms"] is None for row in samples.forwards)
    lines = ["", "MoE phase, pre-barrier and end-to-end latency per cell, against c and the m replicas that prefill on "
                 "the same forward (m = 0: decode-only). Times in ms, per forward, summed over the layers:",
             f"  traces (n_tr: {SAMPLE_TRACES}; medians): rows real | gathered, what the router and the experts run "
             "on; router: gate, softmax and top-k; MoE: the rest of the phase between gather and combine, without the "
             "router; experts: the part of MoE from the sort by expert on; transfer: gathers + combines without their waits; pre_pf, pre_dec: the pre-barrier latency of a replica "
             "that prefills, and of one that only decodes",
             f"  step log ({SAMPLE_STEPS}): iter: one forward, median; e2e: one prefill, its TTFT too, over n_pf "
             "prefills"]
    if known:
        lines.append(f"  the router is {'NOT all ' if before else ''}after the barrier: router kernels before a gather "
                     f"in {before} of {len(known)} traced forwards; "
                     + ("pre_*-r: the pre-barrier latency without them" if before
                        else "the pre-barrier latency holds no router time"))
    if no_split:
        lines.append(f"  no router split in {no_split} of {len(samples.forwards)} traced forwards: windows reduced "
                     "before this split was written, or kernel names analysis/traces.py does not know "
                     "(ROUTING_KERNEL, MATRIX_PRODUCT); moe.csv's moe_phase_ms holds the router and the MoE together")
    simulated = [row["simulated_routing_ms"] for row in samples.forwards if row["simulated_routing_ms"] is not None]
    if simulated and no_split < len(samples.forwards):
        lines.append(f"  the gate's matrix product and the top-k ran in every layer of {len(samples.forwards) - no_split} "
                     f"of {len(samples.forwards)} traced forwards; the simulated round-robin routing that then "
                     f"overwrites their choice: {statistics.median(simulated):.3g} ms per forward (median), in MoE")
    if samples.misaligned:
        lines.append(f"  {samples.misaligned} injections left out: their prefills did not start on the same forward")
    columns = ["layout", "batching", "P", "K", "c", "m", "n_tr", "rows", "gathered", "padding", "router", "MoE",
               "experts", "transfer", "pre_pf", "pre_dec", *(["pre_pf-r", "pre_dec-r"] if before else []), "iter", "n_pf",
               "e2e_mean", "p50", "p75", "p99"]
    return lines + table(columns, [
        [cell["layout"], cell["batching"], cell["P"], cell["K"], cell["c"], cell["m"], cell["traced_forwards"],
         cell["rows"], cell["gathered_rows"], cell["padding_mode"], cell["router_ms"], cell["moe_ms"],
         cell["experts_ms"], cell["transfer_ms"], cell["pre_barrier_prefill_ms"], cell["pre_barrier_decode_ms"],
         *([cell["pre_barrier_prefill_no_router_ms"], cell["pre_barrier_decode_no_router_ms"]] if before else []),
         cell["iteration_ms"], cell["prefills"], cell["e2e_ms_mean"], cell["e2e_ms_p50"], cell["e2e_ms_p75"],
         cell["e2e_ms_p99"]] for cell in cells])
