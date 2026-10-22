"""The simulator's cost constants from the controlled cells (PLAN §6.5, C2): each law of the plan's
table, the coupling terms the simulator lacks, the hold-out errors, and the cost file.

Every law is fitted by least squares on relative error over per-configuration medians
(thunderagent-replay's fit_costs.fit and fit_costs.medians). Worker costs A_w, the transfer phase X_i
and the MoE phase M_i are traces.py's; step times are join.py's. The MoE law is the MoE scan's (one
rank's expert compute, client/moe_scan.py), checked against the cells' MoE phases. The transfer law is
fitted on the rows the MoE gather actually holds, padding included. The simulator charges both on the
iteration's tokens, and coupling term (d) is the difference. The attention of a batch holding a chunk
follows the wave law of FlashInfer's two prefill kernels (fit_wave_attention, decision E); the pairs law
(fit_chunk_law) is kept in the report for comparison. thunderagent-replay's checkout must be on
PYTHONPATH.
"""
import collections
import csv
import dataclasses
import json
import math
from pathlib import Path

import fit_costs
import numpy
import simulator

from analysis import join, traces

# The cells of each regression and of the hold-out (PLAN §6.5 table; cells.yaml names).
DECODE_LAW_CELLS = ("D",)
CHUNK_LAW_CELLS = ("I", "I-alone", "L")
HOLDOUT_CELLS = ("D-skew", "S", "I-split", "I-split-large")


def cell_iterations(run_dir: Path) -> list[dict]:
    """The iterations of one engine load's controlled cells: join.iteration_table's rows with traces.py's
    costs (`costs`, None if not traced), each labelled with its cell, config_index and injections (the
    injection records, client/inject.py, whose chunk it ran). Only those after the configuration's
    population settled, up to its abort."""
    cell_records = [json.loads(line) for line in (run_dir / "cells.jsonl").read_text().splitlines()]
    windows = [(r["first_forward_ct"], r["last_forward_ct"]) for r in cell_records if r["record"] == "profile_window"]
    iterations = join.iteration_table(join.read_plugin_log(run_dir, "steplog"),
                                      join.read_plugin_log(run_dir, "mock_prefix"), windows)
    costs = traces.read_trace_costs(run_dir / traces.TRACE_COSTS_FILE)
    labelled = []
    for config in (record for record in cell_records if record["record"] == "config"):
        label = (config["cell"], config["config_index"])
        injections = [r for r in cell_records if r["record"] == "injection" and (r["cell"], r["config_index"]) == label]
        labelled += [{**iteration, "cell": config["cell"], "config_index": config["config_index"],
                      "costs": costs.get(iteration["forward_ct"]),
                      "injections": [r for r in injections if r["forward_ct"] == iteration["forward_ct"]]}
                     for iteration in iterations
                     if config["settled_forward_ct"] < iteration["forward_ct"] <= config["last_forward_ct"]]
    return labelled


def traced(iterations: list[dict], cells: tuple[str, ...] | None = None) -> list[dict]:
    """The iterations with trace costs, of the given cells (None: all)."""
    return [iteration for iteration in iterations
            if iteration["costs"] is not None and (cells is None or iteration["cell"] in cells)]


def gathered_tokens(iteration: dict) -> int:
    """The token rows of the iteration's MoE gather: every rank's padded rows (MAX_LEN pads each rank
    to the largest, and a graph to its capture size); the iteration's tokens under SUM_LEN eager."""
    return sum(rank["padded_tokens"] for rank in iteration["ranks"])


def iteration_tokens(iteration: dict) -> int:
    """Σ, the iteration's tokens over all ranks: the simulator's argument of moe and ep_transfer."""
    return sum(rank["local_tokens"] for rank in iteration["ranks"])


def fit_decode_law(iterations: list[dict]) -> dict:
    """latency (the intercept), decode_per_request (c_d) and beta_decode of A_w = latency + c_d · N +
    beta_decode · ΣKV, N being a rank's decodes and ΣKV their cached tokens, over the D cells' traced
    iterations, one median per configuration and rank. Returns them, in ms, and the medians' relative
    residuals (decode_residuals)."""
    points = [{"key": (iteration["config_index"], rank), "decodes": row["decodes"], "kv": row["decode_kv_tokens"],
               "cost": cost["worker_cost_ms"]}
              for iteration in traced(iterations, DECODE_LAW_CELLS)
              for rank, (row, cost) in enumerate(zip(iteration["ranks"], iteration["costs"]["ranks"]))]
    decodes, kv_tokens, cost_ms = fit_costs.medians(points, lambda p: p["key"], ("decodes", "kv", "cost")).T
    (latency, per_request, beta_decode), residuals = fit_costs.fit(
        numpy.column_stack([numpy.ones_like(decodes), decodes, kv_tokens]), cost_ms)
    return {"latency": latency, "decode_per_request": per_request, "beta_decode": beta_decode,
            "decode_residuals": residuals.tolist()}


def decodes_ms(rank: dict, decode_law: dict) -> float:
    """A rank's decodes' part of its worker cost by the decode law (fit_decode_law's, or the constants),
    without the intercept: c_d · N + beta_decode · ΣKV, in ms. rank: a step row."""
    return decode_law["decode_per_request"] * rank["decodes"] + decode_law["beta_decode"] * rank["decode_kv_tokens"]


def fit_chunk_law(iterations: list[dict], decode_law: dict) -> dict:
    """gamma, alpha, beta and latency_prefill per realised graph mode, from the chunk rank's worker cost
    in the injection iterations of I, I-alone and L, minus its decodes' part (decode_law):
    A' = latency + latency_prefill(mode) + gamma · C + alpha · C(C+1)/2 + beta · C · H, one median per
    configuration and graph mode. Returns them, in ms, with chunk_iterations_by_graph_mode and the
    medians' relative residuals (chunk_residuals)."""
    points = []
    for iteration in traced(iterations, CHUNK_LAW_CELLS):
        for injection in iteration["injections"]:
            row = iteration["ranks"][injection["rank"]]
            points.append({"key": (iteration["cell"], iteration["config_index"], row["graph_mode"]),
                           "graph_mode": row["graph_mode"], "chunk": injection["chunk_tokens"],
                           "history": injection["history_tokens"],
                           "cost": iteration["costs"]["ranks"][injection["rank"]]["worker_cost_ms"]
                           - decodes_ms(row, decode_law)})
    graph_modes = sorted({point["graph_mode"] for point in points})
    for point in points:
        point["mode_index"] = graph_modes.index(point["graph_mode"])
    mode_index, chunk, history, cost_ms = fit_costs.medians(
        points, lambda p: p["key"], ("mode_index", "chunk", "history", "cost")).T
    intercepts = [(mode_index == index).astype(float) for index in range(len(graph_modes))]
    coefficients, residuals = fit_costs.fit(
        numpy.column_stack([*intercepts, chunk, chunk * (chunk + 1) / 2, chunk * history]), cost_ms)
    gamma, alpha, beta = coefficients[len(graph_modes):]
    return {"gamma": gamma, "alpha": alpha, "beta": beta,
            "latency_prefill_by_graph_mode": {mode: coefficients[index] - decode_law["latency"]
                                              for index, mode in enumerate(graph_modes)},
            "chunk_iterations_by_graph_mode": dict(collections.Counter(point["graph_mode"] for point in points)),
            "chunk_residuals": residuals.tolist()}


def chunk_rank_points(iterations: list[dict]) -> list[tuple[dict, dict, dict]]:
    """The chunk law's points: per injection of the traced I, I-alone and L iterations, the iteration,
    the chunk rank's step row and its trace costs."""
    return [(iteration, iteration["ranks"][injection["rank"]], iteration["costs"]["ranks"][injection["rank"]])
            for iteration in traced(iterations, CHUNK_LAW_CELLS) for injection in iteration["injections"]]


def attention_geometry(iterations: list[dict]) -> dict:
    """The wave model's structural constants from the chunk rank's ragged prefill kernel (traces.py's
    prefill_attention; one CTA per KV head and query tile, a decode a tile of its own, the KV never
    split): attn_kv_heads, the grid's z; attn_sms, its CTAs over blocks per SM; attn_tile_tokens, the
    smallest power of two of chunk tokens per tile whose tile count reaches no launch's grid x beyond it,
    and equals it at least once. A launch under the prefill CUDA graph has a grid x of FlashInfer's
    padded_batch_size, an upper bound of the tiles, whose extra CTAs do no work (scheduler.cuh
    PrefillSplitQOKVIndptr, v0.7.1); eager launches have the tile count. Fails if the launches disagree."""
    launches = [(row, cost["prefill_attention"]["ragged"]) for _, row, cost in chunk_rank_points(iterations)]
    kv_heads = {launch["grid"][2] for _, launch in launches}
    sms = {round(math.prod(launch["grid"]) / launch["blocks_per_sm"]) for _, launch in launches}
    tile_counts = lambda tokens: [(sum(math.ceil(chunk["chunk_tokens"] / tokens) for chunk in row["chunks"])
                                   + row["decodes"], launch["grid"][0]) for row, launch in launches]
    tile_tokens = [tokens for tokens in (2 ** power for power in range(11))
                   if all(tiles <= grid for tiles, grid in tile_counts(tokens))
                   and any(tiles == grid for tiles, grid in tile_counts(tokens))]
    assert len(kv_heads) == len(sms) == 1 and tile_tokens, f"ragged launches disagree: {kv_heads} {sms} {tile_tokens}"
    return {"attn_kv_heads": kv_heads.pop(), "attn_sms": sms.pop(), "attn_tile_tokens": tile_tokens[0]}


def wave_law_describes(row: dict, cost: dict, costs: simulator.CostModel) -> bool:
    """Whether the wave law (costs) describes a rank's paged prefill kernel (traces.py's prefill_attention):
    its grid's x is the CTAs per KV head the law's KV split gives (CostModel.kv_chunk_tokens), and a chunk
    leads its walk; decode CTAs that outwalk the chunks share SMs in pairs, twice as slow, which the
    waves do not see."""
    chunks, decode_kv_tokens = logged_attention_inputs(row)
    tiles_and_walks = costs.prefix_tiles_and_walks(chunks, decode_kv_tokens)
    chunk_tokens = costs.kv_chunk_tokens(tiles_and_walks)
    ctas_per_kv_head = sum(tiles * math.ceil(max(walk, 1) / chunk_tokens) for tiles, walk in tiles_and_walks)
    return (cost["prefill_attention"]["paged"]["grid"][0] == ctas_per_kv_head
            and min(max(prefix for _, prefix in chunks), chunk_tokens)
            >= min(max(decode_kv_tokens, default=0), chunk_tokens))


def fit_wave_attention(iterations: list[dict], geometry: dict, attention_waves: dict) -> dict:
    """beta_wave, alpha_wave and omega_wave (ms) from the chunk rank's two prefill kernels in the chunk
    law's iterations (traces.py's prefill_attention ms) against CostModel.wave_attention_terms of its
    logged batch: paged = beta_wave · prefix walk + omega_wave · prefix waves, ragged = alpha_wave ·
    new-token walk + omega_wave · new waves, one median per configuration and kernel, fitted jointly.
    The paged kernel's points are those the law describes (wave_law_describes).

    geometry: attention_geometry's. attention_waves: preflight.yaml's; attn_wave_slots is attn_sms x
        the ctas_per_sm_candidates entry (CTAs sharing an SM's throughput) whose fit has the least
        root-mean-square relative error, attn_split_tiles FlashInfer's planner_ctas_per_sm x attn_sms /
        attn_kv_heads, attn_min_kv_chunk its min_kv_chunk_tokens.
    Returns the wave model's CostModel fields and the medians' relative residuals (wave_residuals).
    """
    structure = {"attn_tile_tokens": geometry["attn_tile_tokens"], "attn_kv_heads": geometry["attn_kv_heads"],
                 "attn_split_tiles": attention_waves["planner_ctas_per_sm"] * geometry["attn_sms"] // geometry["attn_kv_heads"],
                 "attn_min_kv_chunk": attention_waves["min_kv_chunk_tokens"]}

    def fit_with_slots(ctas_per_sm: int) -> tuple:
        costs = simulator.CostModel(**structure, attn_wave_slots=geometry["attn_sms"] * ctas_per_sm)
        points = []
        for iteration, row, cost in chunk_rank_points(iterations):
            prefix_walk, new_walk, prefix_waves, new_waves = costs.wave_attention_terms(*logged_attention_inputs(row))
            for kind, walks, waves in (("paged", (prefix_walk, 0), prefix_waves), ("ragged", (0, new_walk), new_waves)):
                if kind in cost["prefill_attention"] and (kind == "ragged" or wave_law_describes(row, cost, costs)):
                    points.append({"key": (iteration["cell"], iteration["config_index"], kind), "prefix_walk": walks[0],
                                   "new_walk": walks[1], "waves": waves, "ms": cost["prefill_attention"][kind]["ms"]})
        prefix_walk, new_walk, waves, kernel_ms = fit_costs.medians(
            points, lambda p: p["key"], ("prefix_walk", "new_walk", "waves", "ms")).T
        return fit_costs.fit(numpy.column_stack([prefix_walk, new_walk, waves]), kernel_ms)
    rms_error = lambda ctas_per_sm: math.sqrt(numpy.mean(fit_with_slots(ctas_per_sm)[1] ** 2))
    ctas_per_sm = min(attention_waves["ctas_per_sm_candidates"], key=rms_error)
    (beta_wave, alpha_wave, omega_wave), residuals = fit_with_slots(ctas_per_sm)
    return {**structure, "attn_wave_slots": geometry["attn_sms"] * ctas_per_sm, "beta_wave": beta_wave,
            "alpha_wave": alpha_wave, "omega_wave": omega_wave, "wave_residuals": residuals.tolist()}


def fit_wave_chunk_law(iterations: list[dict], latency: float) -> dict:
    """gamma and latency_prefill per realised graph mode from the chunk rank's worker cost in the chunk
    law's iterations beyond its two prefill kernels (measured): A_w - paged - ragged = latency +
    latency_prefill(mode) + gamma · (C + N), one median per configuration and graph mode; latency is
    the decode law's. Returns them, in ms, with chunk_iterations_by_graph_mode and the medians'
    relative residuals (beyond_attention_residuals)."""
    points = [{"key": (iteration["cell"], iteration["config_index"], row["graph_mode"]), "graph_mode": row["graph_mode"],
               "tokens": row["local_tokens"],
               "cost": cost["worker_cost_ms"] - sum(kernel["ms"] for kernel in cost["prefill_attention"].values())}
              for iteration, row, cost in chunk_rank_points(iterations)]
    graph_modes = sorted({point["graph_mode"] for point in points})
    for point in points:
        point["mode_index"] = graph_modes.index(point["graph_mode"])
    mode_index, tokens, cost_ms = fit_costs.medians(points, lambda p: p["key"], ("mode_index", "tokens", "cost")).T
    intercepts = [(mode_index == index).astype(float) for index in range(len(graph_modes))]
    coefficients, residuals = fit_costs.fit(numpy.column_stack([*intercepts, tokens]), cost_ms)
    return {"gamma": coefficients[-1],
            "latency_prefill_by_graph_mode": {mode: coefficients[index] - latency for index, mode in enumerate(graph_modes)},
            "chunk_iterations_by_graph_mode": dict(collections.Counter(point["graph_mode"] for point in points)),
            "beyond_attention_residuals": residuals.tolist()}


def fit_staircase_with_slope(tokens: numpy.ndarray, time_ms: numpy.ndarray, staircase_width: int) -> tuple:
    """intercept + per_token · ⌈tokens / staircase_width⌉ · staircase_width + per_unpadded_token · tokens
    by fit_costs.fit: ((intercept, per_token, per_unpadded_token), relative residuals). Where the width
    pads nothing, the last two columns coincide and the least-norm solution splits the slope."""
    padded_tokens = numpy.ceil(tokens / staircase_width) * staircase_width
    return fit_costs.fit(numpy.column_stack([numpy.ones_like(tokens), padded_tokens, tokens]), time_ms)


def fit_moe_scan(moe_scan_path: Path, width_candidates: range) -> dict:
    """One rank's MoE law from the MoE scan (client/moe_scan.py's CSV of iteration_tokens,
    expert_compute_ms): fit_staircase_with_slope at the candidate width (tokens) with the least
    root-mean-square relative error. Returns moe_staircase_width, scan_intercept_ms, scan_per_token_ms
    and scan_per_unpadded_token_ms (ms, one rank), scan_rms_relative_error and scan_max_relative_error."""
    with moe_scan_path.open() as scan_file:
        scan = numpy.array([[float(row["iteration_tokens"]), float(row["expert_compute_ms"])]
                            for row in csv.DictReader(scan_file)])
    rms_error = lambda residuals: math.sqrt(numpy.mean(residuals ** 2))
    width = min(width_candidates, key=lambda width: rms_error(fit_staircase_with_slope(*scan.T, width)[1]))
    (intercept, per_token, per_unpadded_token), residuals = fit_staircase_with_slope(*scan.T, width)
    return {"moe_staircase_width": width, "scan_intercept_ms": intercept, "scan_per_token_ms": per_token,
            "scan_per_unpadded_token_ms": per_unpadded_token, "scan_rms_relative_error": rms_error(residuals),
            "scan_max_relative_error": abs(residuals).max()}


def rank_spread(iterations: list[dict], phase: str) -> float:
    """The median, over the I cells' traced injection iterations, of a traces.py phase's
    (max - min) / mean over the ranks, which reveals a per-rank part of the phase (PLAN §6.5)."""
    rank_phase_ms = [[rank[phase] for rank in iteration["costs"]["ranks"]]
                     for iteration in traced(iterations, ("I",)) if iteration["injections"]]
    return float(numpy.median([(max(ms) - min(ms)) / numpy.mean(ms) for ms in rank_phase_ms]))


def fit_transfer_law(iterations: list[dict]) -> dict:
    """intercept + per_token · G for the transfer phase over every traced iteration, G its gathered
    tokens, one median per G. Returns intercept and per_token (ms), the medians' relative residuals and
    the phase's rank_spread."""
    points = [{"gathered": gathered_tokens(iteration), "transfer": iteration["costs"]["transfer_ms"]}
              for iteration in traced(iterations)]
    gathered, transfer_ms = fit_costs.medians(points, lambda p: p["gathered"], ("gathered", "transfer")).T
    (intercept, per_token), residuals = fit_costs.fit(numpy.column_stack([numpy.ones_like(gathered), gathered]),
                                                      transfer_ms)
    return {"intercept": intercept, "per_token": per_token, "residuals": residuals.tolist(),
            "rank_spread": rank_spread(iterations, "transfer_ms")}


def moe_engine_check(iterations: list[dict], costs: simulator.CostModel) -> dict:
    """The scan's MoE law against the cells' MoE phases: per gathered-token count G, the median over the
    traced iterations of moe_ms over the law at G (costs.moe(G, n_workers), one rank's); the median of
    those ratios; and the phase's rank_spread."""
    ratios = collections.defaultdict(list)
    for iteration in traced(iterations):
        gathered = gathered_tokens(iteration)
        ratios[gathered].append(iteration["costs"]["moe_ms"] / costs.moe(gathered, len(iteration["ranks"])))
    ratio_by_gathered = {f"G={gathered}": float(numpy.median(ratios[gathered])) for gathered in sorted(ratios)}
    return {"ratio_by_gathered_tokens": ratio_by_gathered,
            "median_ratio": float(numpy.median(list(ratio_by_gathered.values()))),
            "rank_spread": rank_spread(iterations, "moe_ms")}


def cost_model(constants: dict) -> simulator.CostModel:
    """The simulator's CostModel of the fitted constants (those of its fields that constants holds)."""
    return simulator.CostModel(**{field.name: constants[field.name]
                                  for field in dataclasses.fields(simulator.CostModel) if field.name in constants})


def iteration_latency_ms(iteration: dict, costs: simulator.CostModel) -> float:
    """The simulator's fixed cost of the iteration: latency, plus latency_prefill if a rank runs a chunk."""
    return costs.latency + (costs.latency_prefill if any(rank["chunks"] for rank in iteration["ranks"]) else 0.0)


def logged_attention_inputs(rank: dict) -> tuple[list[tuple[int, int]], list[int]]:
    """A rank's logged batch (a step row) as the simulator's attention inputs: its chunks (chunk tokens,
    cached prefix tokens) and its decodes' cached tokens, spread evenly (the row holds their sum)."""
    per_decode, extra = divmod(rank["decode_kv_tokens"], rank["decodes"]) if rank["decodes"] else (0, 0)
    return ([(chunk["chunk_tokens"], chunk["prefix_tokens"]) for chunk in rank["chunks"]],
            [per_decode + (index < extra) for index in range(rank["decodes"])])


def worker_cost_ms(rank: dict, costs: simulator.CostModel) -> float:
    """Batch.cost of a rank's logged batch (a step row, as logged_attention_inputs reads it)."""
    chunks, decode_kv_tokens = logged_attention_inputs(rank)
    return simulator.Batch([(simulator.Request(0.0, tokens, 1, prefix), tokens) for tokens, prefix in chunks]
                           + [(simulator.Request(0.0, 0, 1, kv_tokens), 1) for kv_tokens in decode_kv_tokens]
                           ).cost(costs)


def predicted_step_ms(iteration: dict, costs: simulator.CostModel) -> float:
    """The simulator's step time for the iteration's logged batches (System.iterate's StepLog.dt)."""
    tokens, n_workers = iteration_tokens(iteration), len(iteration["ranks"])
    return (iteration_latency_ms(iteration, costs) + max(worker_cost_ms(rank, costs) for rank in iteration["ranks"])
            + costs.ep_transfer(tokens) + costs.moe(tokens, n_workers))


def coupling_residuals(iterations: list[dict], constants: dict) -> dict:
    """The coupling terms of PLAN §6.5, medians in ms or relative:
    (a) decode_ranks_in_chunk_iterations_ms: a decoding rank's A_w in an I injection iteration beyond
        the decode law plus latency_prefill of its graph mode;
    (b) idle_rank_ms: an idle rank's A_w, per cell (the simulator charges 0);
    (c) mixed_batch_non_additivity_ms: per (H, C) of both I and I-alone, the chunk rank's A_w in I minus
        that in I-alone minus its decodes' part;
    (d) max_len_padding_moe, max_len_padding_transfer: in MAX_LEN iterations that carry padding (gathered
        rows beyond the iteration's tokens), the measured phase over the law at the iteration's tokens,
        minus 1; None if there are none. Unpadded ones (the D cells, an injection window's decode-only
        iterations) would pull the median to 0 by construction.
    """
    costs = cost_model(constants)
    median = lambda values: float(numpy.median(values)) if values else None
    decode_rank_excess, max_len_moe, max_len_transfer = [], [], []
    idle_rank_ms = collections.defaultdict(list)
    chunk_rank_ms = collections.defaultdict(list)   # (cell, H, C) → the chunk rank's A_w minus its decodes' part
    for iteration in traced(iterations):
        chunk_injections = {injection["rank"]: injection for injection in iteration["injections"]}
        for rank, (row, cost) in enumerate(zip(iteration["ranks"], iteration["costs"]["ranks"])):
            beyond_decodes_ms = cost["worker_cost_ms"] - decodes_ms(row, constants)
            if rank in chunk_injections:
                injection = chunk_injections[rank]
                chunk_rank_ms[iteration["cell"], injection["history_tokens"], injection["chunk_tokens"]].append(
                    beyond_decodes_ms)
            elif row["local_tokens"] == 0:
                idle_rank_ms[iteration["cell"]].append(cost["worker_cost_ms"])
            elif iteration["cell"] == "I" and chunk_injections:
                decode_rank_excess.append(beyond_decodes_ms - costs.latency
                                          - constants["latency_prefill_by_graph_mode"][row["graph_mode"]])
        tokens = iteration_tokens(iteration)
        if iteration["ranks"][0]["padding_mode"] == "MAX_LEN" and gathered_tokens(iteration) > tokens:
            max_len_moe.append(iteration["costs"]["moe_ms"] / costs.moe(tokens, len(iteration["ranks"])) - 1)
            max_len_transfer.append(iteration["costs"]["transfer_ms"] / costs.ep_transfer(tokens) - 1)
    return {"decode_ranks_in_chunk_iterations_ms": median(decode_rank_excess),
            "idle_rank_ms": {cell: median(ms) for cell, ms in idle_rank_ms.items()},
            "mixed_batch_non_additivity_ms": {
                f"H={history},C={chunk}": median(ms) - median(chunk_rank_ms["I-alone", history, chunk])
                for (cell, history, chunk), ms in chunk_rank_ms.items()
                if cell == "I" and ("I-alone", history, chunk) in chunk_rank_ms},
            "max_len_padding_moe": median(max_len_moe), "max_len_padding_transfer": median(max_len_transfer)}


def iteration_gpu_ms(iteration: dict) -> float:
    """The iteration's GPU time: the max over its ranks of the device timer's gpu_ms (join.py), in ms.
    Fails if a rank has none."""
    gpu_ms = [rank["gpu_ms"] for rank in iteration["ranks"]]
    assert None not in gpu_ms, f"forward {iteration['forward_ct']} lacks a device time"
    return max(gpu_ms)


def holdout_errors(iterations: list[dict], constants: dict) -> dict:
    """Per hold-out configuration (D-skew, S, I-split, I-split-large; label "<cell>-c<config_index>"),
    over the plain repeats (PLAN §6.2: neither profiled nor next to a profile window): the median
    predicted step time (predicted_step_ms), the median measured GPU time (iteration_gpu_ms) and step
    time (join.py's), in ms; relative_error, the prediction's against the GPU time, which the laws
    are fitted on (decision D), and step_relative_error against the step time, which the overlap
    scheduler shifts between iterations. An injection cell's iterations are those that ran an
    injection's chunk; D-skew's are all."""
    costs = cost_model(constants)
    by_config = collections.defaultdict(list)
    for iteration in iterations:
        if iteration["profiled"] or iteration["profiler_overhead"]:
            continue
        if iteration["cell"] in HOLDOUT_CELLS and (iteration["injections"] or iteration["cell"] == "D-skew"):
            by_config[f"{iteration['cell']}-c{iteration['config_index']}"].append(iteration)
    errors = {}
    for label, config_iterations in by_config.items():
        predicted_ms = numpy.median([predicted_step_ms(iteration, costs) for iteration in config_iterations])
        measured_gpu_ms = numpy.median([iteration_gpu_ms(iteration) for iteration in config_iterations])
        measured_step_ms = numpy.median([iteration["step_ms"] for iteration in config_iterations])
        errors[label] = {"predicted_ms": predicted_ms, "measured_gpu_ms": measured_gpu_ms,
                         "measured_step_ms": measured_step_ms, "relative_error": predicted_ms / measured_gpu_ms - 1,
                         "step_relative_error": predicted_ms / measured_step_ms - 1}
    return errors


def write_cost_file(path: Path, constants: dict, kv_pool_tokens: int) -> None:
    """The cost file of the simulator's --config: one line per CostModel field that constants holds,
    then memory_capacity, the platform's KV pool per rank (tokens). Creates the parent directory."""
    lines = [f"{field.name}: {constants[field.name]:.6g}" for field in dataclasses.fields(simulator.CostModel)
             if field.name in constants]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# simulator.py cost model (ms), fitted by interference-validation analysis/fit.py; residuals "
                    f"in {path.stem}.report.json\n" + "\n".join([*lines, f"memory_capacity: {kv_pool_tokens}"]) + "\n")


def fit_platform(cell_run_dirs: list[Path], moe_scan_path: Path, width_candidates: range,
                 attention_waves: dict, kv_pool_tokens: int, cost_file_path: Path) -> dict:
    """Every law of PLAN §6.5 for one platform, from the controlled cells of its engine loads.

    cell_run_dirs: the run directories of the loads that ran cells (large_chunk, sarathi).
    moe_scan_path, width_candidates: fit_moe_scan's (preflight.yaml's staircase_width_candidates as a
        range).
    attention_waves: fit_wave_attention's (preflight.yaml's).
    kv_pool_tokens: the platform's KV pool per rank (D6), the cost file's memory_capacity.
    cost_file_path: where to write the cost file; the report (every fitted value, residuals, the MoE
        law's engine check, coupling terms, hold-out errors, and the pairs law of attention with its
        hold-outs, for comparison) goes next to it as <stem>.report.json.
    Returns the constants. The attention of a batch holding a chunk is the wave law's; alpha is then
    only the per-decode term of decode-only batches, c_d beyond gamma. latency_prefill is that of the
    graph mode most chunk iterations realised; the others are in the report. The simulator's MoE
    convention is single-GPU equivalents divided by the workers, so the scan's one-rank MoE law is
    multiplied by them; the transfer law is not.
    """
    iterations = [iteration for run_dir in cell_run_dirs for iteration in cell_iterations(run_dir)]
    n_workers = len(iterations[0]["ranks"])
    decode_law = fit_decode_law(iterations)
    wave_attention = fit_wave_attention(iterations, attention_geometry(iterations), attention_waves)
    wave_chunk_law = fit_wave_chunk_law(iterations, decode_law["latency"])
    moe_law = fit_moe_scan(moe_scan_path, width_candidates)
    transfer_law = fit_transfer_law(iterations)
    most_realised = lambda law: law["latency_prefill_by_graph_mode"][
        max(law["chunk_iterations_by_graph_mode"], key=law["chunk_iterations_by_graph_mode"].get)]
    constants = {**decode_law, **wave_attention, **wave_chunk_law, **moe_law,
                 "latency_prefill": most_realised(wave_chunk_law),
                 "alpha": decode_law["decode_per_request"] - wave_chunk_law["gamma"],
                 "moe_intercept": moe_law["scan_intercept_ms"] * n_workers,
                 "moe_per_token": moe_law["scan_per_token_ms"] * n_workers,
                 "moe_per_unpadded_token": moe_law["scan_per_unpadded_token_ms"] * n_workers,
                 "ep_transfer_intercept": transfer_law["intercept"], "ep_transfer_per_token": transfer_law["per_token"],
                 "attn_scale": 1.0}
    pairs_law = fit_chunk_law(iterations, decode_law)
    pairs_constants = {**constants, **pairs_law, "latency_prefill": most_realised(pairs_law), "attn_wave_slots": 0}
    write_cost_file(cost_file_path, constants, kv_pool_tokens)
    report = {"constants": constants, "moe_engine_check": moe_engine_check(iterations, cost_model(constants)),
              "transfer_law": transfer_law, "coupling": coupling_residuals(iterations, constants),
              "holdout": holdout_errors(iterations, constants),
              "pairs_law": {**pairs_law, "holdout": holdout_errors(iterations, pairs_constants)}}
    report_path = cost_file_path.with_name(cost_file_path.stem + ".report.json")
    report_path.write_text(json.dumps(report, indent=1, default=float))
    return constants
