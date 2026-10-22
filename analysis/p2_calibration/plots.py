"""P2's calibration plots (PLAN §6.5, C1/C2): the MoE, decode, chunk and transfer laws, each iteration's parts,
the hold-outs, the coupling terms and the interference against chunk size.

Run after refit.py, which writes the reduced copies of the cell run directories and the fit's report, from the
repository root, with numpy and matplotlib, thunderagent-replay's checkout on PYTHONPATH:
  PYTHONPATH=<thunderagent-replay>:. python analysis/p2_calibration/plots.py <results>/a100 <work dir>
Writes the PNGs next to this file. The wave law is the cost file's (qwen3_30b_a100_4w.yaml); the pairs law is the
report's, the fit run_stages made on the pod.
"""
import argparse
import collections
import csv
import json
import math
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy  # noqa: E402

from analysis import fit  # noqa: E402

OUT = Path(__file__).resolve().parent
RUNS = {"load 2": "3-large_chunk-2", "load 1": "4-sarathi-5", "stage 9": "9-sarathi_256-1"}
MOE_SCAN = "0-no_engine-2/moe_scan.csv"
HARDWARE_CHECKS = "0-no_engine-2/hardware_checks.json"
ROW_BYTES = 2048 * 2      # one token's hidden state in BF16, what the MoE gather and combine move per row
LAYERS = 48
POPULATION = (8, 16384)   # I's, L's and I-256's decodes per rank and their context

# The reference palette (dataviz skill), slots in fixed order; the blue ordinal ramp for ordered categories.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, BAND = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#f0efec"
ORDINAL = ("#86b6ef", "#2a78d6", "#104281")
LAW_STYLE = {"wave law": dict(color=BLUE, marker="o"), "pairs law": dict(color=ORANGE, marker="s")}
CELL_MARKERS = {"I": "o", "I-alone": "^", "L": "s", "I-256": "D"}
HISTORIES = (0, 32768, 131072)

plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 10.5, "axes.titlelocation": "left",
                     "legend.frameon": False, "legend.fontsize": 8.5, "figure.dpi": 150, "savefig.dpi": 150})


def kilo(tokens: float) -> str:
    return f"{round(tokens / 1024)}K" if tokens >= 1024 else str(round(tokens))


def population_label(iteration: dict) -> str:
    """The configuration's decodes per rank, (N, K) each with K cached tokens: rank 0's, and the others' if they differ."""
    described = [f"({rank['decodes']}, {kilo(rank['decode_kv_tokens'] / rank['decodes'])})" if rank["decodes"] else "idle"
                 for rank in iteration["ranks"]]
    return (f"{described[0]} every rank" if len(set(described)) == 1
            else f"rank 0 {described[0]}, others {described[1]}")


def plain_log_ticks(axis, ticks: list[float]) -> None:
    """Major ticks at the given values on a log axis, plainly labelled, no minor ones."""
    axis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value, _: f"{value:g}"))
    axis.set_minor_locator(matplotlib.ticker.NullLocator())


def by_config(iterations: list[dict], cells: tuple[str, ...]) -> dict[tuple[str, int], list[dict]]:
    """The iterations of the given cells per (cell, config_index), in order of appearance."""
    groups = collections.defaultdict(list)
    for iteration in iterations:
        if iteration["cell"] in cells:
            groups[iteration["cell"], iteration["config_index"]].append(iteration)
    return dict(groups)


def chunk_iterations(group: list[dict], traced_only: bool) -> list[dict]:
    """A configuration's iterations that ran an injection's chunk: traced ones, or the plain repeats (neither
    profiled nor next to a window, PLAN §6.2)."""
    return [iteration for iteration in group if iteration["injections"]
            and ((iteration["costs"] is not None) if traced_only
                 else not (iteration["profiled"] or iteration["profiler_overhead"]))]


def injection_label(iteration: dict) -> str:
    injection = iteration["injections"][0]
    return f"H={kilo(injection['history_tokens'])} C={injection['chunk_tokens']}"


def population_row(chunk_tokens: int, history_tokens: int, decodes: int = POPULATION[0]) -> dict:
    """A step row of the population's rank holding a chunk, as fit.worker_cost_ms reads it."""
    return {"decodes": decodes, "decode_kv_tokens": decodes * POPULATION[1], "local_tokens": chunk_tokens + decodes,
            "chunks": [{"chunk_tokens": chunk_tokens, "prefix_tokens": history_tokens}]}


def chunk_rank_ms(row: dict, costs) -> float:
    """The law's worker cost of a chunk rank, the iteration's latency and latency_prefill included (A_w)."""
    return costs.latency + costs.latency_prefill + fit.worker_cost_ms(row, costs)


def save(fig, name: str) -> None:
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def moe_plot(results_dir: Path, iterations: list[dict], constants: dict) -> None:
    """1. The MoE scan, its staircase law, and the cells' MoE phase at the rows the gather holds."""
    with (results_dir / MOE_SCAN).open() as scan_file:
        scan = numpy.array([[float(r["iteration_tokens"]), float(r["expert_compute_ms"])] for r in csv.DictReader(scan_file)])
    width = constants["moe_staircase_width"]
    law = lambda tokens: (constants["scan_intercept_ms"] + constants["scan_per_token_ms"] * numpy.ceil(tokens / width) * width
                          + constants["scan_per_unpadded_token_ms"] * tokens)
    phases = collections.defaultdict(list)
    for iteration in fit.traced(iterations):
        phases[fit.gathered_tokens(iteration)].append(iteration["costs"]["moe_ms"])
    gathered = numpy.array(sorted(phases))
    phase_ms = numpy.array([numpy.median(phases[g]) for g in gathered])
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.6, 6.4), sharex=True, height_ratios=(3, 1.25), layout="constrained")
    top.scatter(*scan.T, s=5, color=MUTED, linewidths=0, label=f"isolated scan, one rank ({len(scan)} values of Σ)", zorder=2)
    inside = numpy.arange(1, scan[-1, 0] + 1)
    beyond = numpy.arange(scan[-1, 0], gathered.max() + 1)
    top.plot(inside, law(inside), color=BLUE, lw=2, label=f"scan law: {constants['scan_intercept_ms']:.2f} + "
             f"{constants['scan_per_token_ms'] * 1e3:.2f}e-3 · ⌈t/{width}⌉·{width} + {constants['scan_per_unpadded_token_ms'] * 1e3:.2f}e-3 · t", zorder=3)
    top.plot(beyond, law(beyond), color=BLUE, lw=1.4, ls=":", label="scan law beyond the scan", zorder=3)
    top.scatter(gathered, phase_ms, s=42, marker="D", color=ORANGE, edgecolors="white", linewidths=1.2, zorder=4,
                label="cells' MoE phase M_i (router and top-k included), median per gathered G")
    top.set_ylabel("MoE time per rank (ms)")
    top.set_ylim(0, None)
    top.set_title(f"MoE expert compute, one A100 rank (32/128 experts, EP4): staircase of width {width}, "
                  f"RMS {constants['scan_rms_relative_error']:.1%} on the scan")
    top.legend(loc="upper left")
    scan_error = (law(scan[:, 0]) / scan[:, 1] - 1) * 100
    bottom.axhline(0, color=INK2, lw=0.8)
    bottom.plot(scan[:, 0], scan_error, color=BLUE, lw=1.2, label="scan law / scan − 1")
    bottom.scatter(gathered, (phase_ms / law(gathered) - 1) * 100, s=36, marker="D", color=ORANGE, edgecolors="white",
                   linewidths=1.0, zorder=3, label="M_i / scan law at G − 1")
    for g, ratio in zip(gathered, phase_ms / law(gathered)):
        if ratio < 0.8:
            bottom.annotate(f"G={g}: {ratio - 1:+.0%}", (g, (ratio - 1) * 100), xytext=(8, 0), textcoords="offset points",
                            fontsize=8, color=INK2, va="center")
    bottom.set_ylabel("error (%)")
    bottom.set_xlabel("tokens through the experts: Σ over all ranks (scan), gathered rows G (cells)")
    bottom.set_xticks(numpy.arange(0, gathered.max() + width, width))
    bottom.set_xlim(0, gathered.max() * 1.02)
    bottom.legend(loc="lower right", ncols=2)
    save(fig, "moe_staircase.png")


def decode_plot(iterations: list[dict], constants: dict) -> None:
    """2. The decode law on the D cells: worker cost against the decodes' KV, per decode count."""
    points = collections.defaultdict(list)
    for iteration in fit.traced(iterations, fit.DECODE_LAW_CELLS):
        for rank, (row, cost) in enumerate(zip(iteration["ranks"], iteration["costs"]["ranks"])):
            points[iteration["config_index"], rank, row["decodes"]].append((row["decode_kv_tokens"], cost["worker_cost_ms"]))
    decode_counts = sorted({decodes for _, _, decodes in points})
    law = lambda decodes, kv: constants["latency"] + constants["decode_per_request"] * decodes + constants["beta_decode"] * kv
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.0, 5.8), sharex=True, height_ratios=(3, 1.2), layout="constrained")
    kv_axis = numpy.linspace(0, 420_000, 50)
    for decodes, color in zip(decode_counts, ORDINAL):
        medians = numpy.array([numpy.median(values, axis=0) for (_, _, n), values in points.items() if n == decodes])
        raw = numpy.array([value for (_, _, n), values in points.items() if n == decodes for value in values])
        top.scatter(*raw.T, s=6, color=color, alpha=0.35, linewidths=0)
        top.scatter(*medians.T, s=46, color=color, edgecolors="white", linewidths=1.2, zorder=3)
        top.plot(kv_axis, law(decodes, kv_axis), color=color, lw=1.8, zorder=2, label=f"law at N = {decodes} decodes")
        bottom.scatter(medians[:, 0], (law(decodes, medians[:, 0]) / medians[:, 1] - 1) * 100, s=36, color=color,
                       edgecolors="white", linewidths=1.0, zorder=3)
    top.set_ylim(0, None)
    top.set_ylabel("worker cost A_w (ms)")
    top.set_title(f"Decode law, cell D: A_w = {constants['latency']:.2f} + {constants['decode_per_request']:.4f} · N + "
                  f"{constants['beta_decode'] * 1e6:.1f}e-6 · ΣKV (ms)")
    top.legend(handles=top.get_legend_handles_labels()[0] + [
        plt.Line2D([], [], ls="", marker="o", color=MUTED, markeredgecolor="white", markersize=7,
                   label="median per configuration and rank, colored by N"),
        plt.Line2D([], [], ls="", marker="o", color=MUTED, alpha=0.5, markersize=3, label="traced iterations")],
        loc="upper left")
    bottom.axhline(0, color=INK2, lw=0.8)
    bottom.set_ylabel("law / median − 1 (%)")
    bottom.set_xlabel("the rank's decodes' cached tokens ΣKV")
    bottom.set_xticks(numpy.arange(0, 420_001, 65536), [kilo(int(t)) for t in numpy.arange(0, 420_001, 65536)])
    save(fig, "decode_law.png")


def chunk_plot(iterations: list[dict], laws: dict) -> None:
    """3. The chunk rank's worker cost against C at each H, measured and by both laws."""
    configs = by_config(iterations, fit.CHUNK_LAW_CELLS + ("I-256",))
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.6), sharex=True, height_ratios=(3, 1.3), layout="constrained")
    chunk_axis = numpy.unique(numpy.round(numpy.logspace(math.log10(16), math.log10(4096), 220)).astype(int))
    for column, history in enumerate(HISTORIES):
        top, bottom = axes[:, column]
        for name, costs in laws.items():
            top.plot(chunk_axis, [chunk_rank_ms(population_row(c, history), costs) for c in chunk_axis],
                     color=LAW_STYLE[name]["color"], lw=1.8, zorder=2, label=f"{name}, 8 decodes at 16K beside the chunk")
        for (cell, _), group in configs.items():
            traced_chunks = chunk_iterations(group, traced_only=True)
            injection = traced_chunks[0]["injections"][0]
            if injection["history_tokens"] != history:
                continue
            rows = [(it["ranks"][it["injections"][0]["rank"]], it["costs"]["ranks"][it["injections"][0]["rank"]]["worker_cost_ms"])
                    for it in traced_chunks]
            measured = numpy.median([ms for _, ms in rows])
            top.scatter(injection["chunk_tokens"], measured, s=52, marker=CELL_MARKERS[cell], color=INK,
                        facecolors=INK if cell != "I-256" else "white", linewidths=1.3, zorder=4)
            for name, costs in laws.items():
                predicted = numpy.median([chunk_rank_ms(row, costs) for row, _ in rows])
                bottom.scatter(injection["chunk_tokens"], (predicted / measured - 1) * 100, s=34,
                               marker=CELL_MARKERS[cell], color=LAW_STYLE[name]["color"],
                               facecolors=LAW_STYLE[name]["color"] if cell != "I-256" else "white", linewidths=1.3, zorder=3)
        top.set_xscale("log")
        top.set_yscale("log")
        plain_log_ticks(top.yaxis, [10, 20, 50, 100, 200, 500, 1000, 2000])
        top.set_title(f"H = {kilo(history)} cached tokens")
        bottom.axhline(0, color=INK2, lw=0.8)
        bottom.axhspan(-10, 10, color=BAND, zorder=0)
        bottom.set_ylim(-80, 80)
        bottom.set_xticks([16, 128, 248, 504, 1024, 2040, 4088], ["16", "128", "248", "504", "1024", "2040", "4088"])
        bottom.minorticks_off()
        bottom.set_xlabel("chunk tokens C")
    axes[0, 0].set_ylabel("chunk rank's worker cost A_w (ms)")
    axes[1, 0].set_ylabel("law / measured − 1 (%)")
    cell_handles = [plt.Line2D([], [], ls="", marker=marker, color=INK, markerfacecolor=INK if cell != "I-256" else "white",
                               markersize=7, label=label)
                    for cell, marker, label in (("I", "o", "I (8 decodes, load 1)"), ("I-alone", "^", "I-alone (no decodes)"),
                                                ("L", "s", "L (8 decodes, load 2)"), ("I-256", "D", "I-256 (stage 9, not fitted)"))]
    law_handles = axes[0, 0].get_legend_handles_labels()[0]
    fig.legend(handles=law_handles + cell_handles, loc="outside lower center", ncols=3)
    fig.suptitle("Chunk law: one rank's chunk of C new tokens over H cached ones (medians of traced iterations); "
                 "band ±10 %", x=0.01, ha="left", fontsize=10.5)
    save(fig, "chunk_law.png")


def transfer_plot(results_dir: Path, iterations: list[dict], constants: dict) -> None:
    """4. The transfer phase against the gathered rows, the fitted law and PF2's NCCL link laws."""
    link_laws = json.loads((results_dir / HARDWARE_CHECKS).read_text())["link_laws"]
    collective_ms = lambda name, rows: (link_laws[name]["latency_us"]
                                        + rows * ROW_BYTES / (link_laws[name]["bandwidth_gb_s"] * 1e3)) / 1e3
    points = numpy.array([[fit.gathered_tokens(it), it["costs"]["transfer_ms"]] for it in fit.traced(iterations)])
    gathered = numpy.unique(points[:, 0])
    medians = numpy.array([numpy.median(points[points[:, 0] == g, 1]) for g in gathered])
    rows_axis = numpy.logspace(math.log10(8), math.log10(16384), 200)
    fig, ax = plt.subplots(figsize=(8.2, 5.0), layout="constrained")
    ax.scatter(*points.T, s=7, color=MUTED, alpha=0.5, linewidths=0, label="traced iterations")
    ax.scatter(gathered, medians, s=46, color=BLUE, edgecolors="white", linewidths=1.2, zorder=3, label="median per G")
    ax.plot(rows_axis, constants["ep_transfer_intercept"] + constants["ep_transfer_per_token"] * rows_axis, color=INK, lw=1.8,
            label=f"fitted: {constants['ep_transfer_intercept']:.2f} + {constants['ep_transfer_per_token'] * 1e3:.2f}e-3 · G (ms)")
    ax.plot(rows_axis, LAYERS * (collective_ms("all_gather", rows_axis) + collective_ms("reduce_scatter", rows_axis)),
            color=AQUA, lw=1.8, label="PF2 link laws: 48 × (all-gather + reduce-scatter of G × 4 KiB)")
    ax.set_xscale("log")
    ax.set_xticks([8, 32, 128, 576, 2048, 8192, 16384], ["8", "32", "128", "576", "2048", "8192", "16384"])
    ax.minorticks_off()
    ax.set_ylim(0, None)
    ax.set_xlabel("rows the MoE gather holds, G (MAX_LEN: 4 × the largest rank's padded tokens)")
    ax.set_ylabel("transfer phase X_i, waits excluded (ms)")
    ax.set_title("Gathered EP's dispatch and combine transfers, NVLink (every P2 iteration MAX_LEN)")
    ax.legend(loc="upper left")
    save(fig, "transfer_law.png")


def parts_plot(iterations: list[dict]) -> None:
    """5. Each configuration's iteration, as shares of its GPU time: the slowest rank's own work, MoE, transfers."""
    cells = ("D", "D-skew", "D-idle", "I", "I-256", "I-alone", "S", "I-split", "L", "I-split-large")
    rows = []
    for (cell, config_index), group in sorted(by_config(iterations, cells).items(), key=lambda item: cells.index(item[0][0])):
        traced = chunk_iterations(group, traced_only=True) or fit.traced(group)
        parts = numpy.median([[max(rank["worker_cost_ms"] for rank in it["costs"]["ranks"]), it["costs"]["moe_ms"],
                               it["costs"]["transfer_ms"], fit.iteration_gpu_ms(it)] for it in traced], axis=0)
        label = f"{cell}  {injection_label(traced[0])}" if traced[0]["injections"] else f"{cell}  {population_label(traced[0])}"
        rows.append((label, parts))
    fig, ax = plt.subplots(figsize=(9.2, 9.0), layout="constrained")
    names = ("slowest rank's own work, max_w A_w", "MoE phase M_i", "transfers X_i", "rest of the GPU time")
    colors = (BLUE, ORANGE, AQUA, "#d6d5cf")
    for y, (label, (worker, moe, transfer, gpu)) in enumerate(rows):
        shares = numpy.array([worker, moe, transfer, max(gpu - worker - moe - transfer, 0.0)]) / gpu
        left = 0.0
        for share, color, name in zip(shares, colors, names):
            ax.barh(y, share, left=left, height=0.72, color=color, edgecolor="white", linewidth=1.0, label=name if y == 0 else None)
            left += share
        ax.text(1.01, y, f"{gpu:.0f} ms" + ("" if worker + moe + transfer <= gpu * 1.02 else
                                            f"  (parts {(worker + moe + transfer) / gpu:.0%})"),
                va="center", fontsize=8, color=INK2, transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(rows)), [label for label, _ in rows], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("share of the iteration's GPU time (device timer, max over ranks); median of traced chunk iterations")
    ax.set_title("Where each configuration's iteration goes (right: its GPU time)")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=2)
    save(fig, "iteration_parts.png")


def holdout_rows(iterations: list[dict], laws: dict, cells: tuple[str, ...]) -> list[tuple[str, float, float, dict]]:
    """Per configuration of the cells, as fit.holdout_errors: (label, measured GPU ms, measured step ms, per law its
    relative errors against both), over the plain repeats that ran a chunk, D-skew's every plain repeat."""
    rows = []
    for (cell, config_index), group in by_config(iterations, cells).items():
        plain = [it for it in group if not (it["profiled"] or it["profiler_overhead"]) and (it["injections"] or cell == "D-skew")]
        gpu_ms = numpy.median([fit.iteration_gpu_ms(it) for it in plain])
        step_ms = numpy.median([it["step_ms"] for it in plain])
        errors = {}
        for name, costs in laws.items():
            predicted = numpy.median([fit.predicted_step_ms(it, costs) for it in plain])
            errors[name] = (predicted / gpu_ms - 1, predicted / step_ms - 1)
        label = f"{cell}  {injection_label(plain[0])}" if plain[0]["injections"] else f"{cell}  {population_label(plain[0])}"
        rows.append((label, gpu_ms, step_ms, errors))
    return rows


def holdout_plot(iterations: list[dict], laws: dict) -> None:
    """6. Predicted step time against the measured GPU time (filled) and step time (hollow), both laws."""
    rows = holdout_rows(iterations, laws, fit.HOLDOUT_CELLS) + holdout_rows(iterations, laws, ("I-256",))
    fig, ax = plt.subplots(figsize=(8.8, 5.4), layout="constrained")
    ax.axvspan(-10, 10, color=BAND, zorder=0)
    ax.axvline(0, color=INK2, lw=0.8)
    for y, (_, _, _, errors) in enumerate(rows):
        for offset, (name, (gpu_error, step_error)) in zip((-0.14, 0.14), errors.items()):
            style = LAW_STYLE[name]
            ax.scatter(step_error * 100, y + offset, s=58, marker=style["marker"], facecolors="white",
                       edgecolors=style["color"], linewidths=1.4, zorder=3)
            ax.scatter(gpu_error * 100, y + offset, s=26, marker=style["marker"], color=style["color"], linewidths=0,
                       zorder=4)   # on top and smaller: visible inside a hollow marker it coincides with
    ax.axhline(len(rows) - 3.5, color=GRID, lw=1)
    ax.text(-58, len(rows) - 3.5, "not fitted, not a hold-out: I-256 (stage 9)", fontsize=8, color=INK2, va="bottom")
    ax.set_yticks(range(len(rows)), [f"{label}   ({gpu:.0f} ms)" for label, gpu, _, _ in rows], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(-60, 30)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("predicted / measured − 1 (%); band ±10 %, the plan's target")
    ax.set_title("Hold-outs: the simulator's step against the measured iteration (median of plain repeats)")
    handles = [plt.Line2D([], [], ls="", marker=LAW_STYLE[name]["marker"], color=LAW_STYLE[name]["color"],
                          markerfacecolor=fill, markeredgewidth=1.4, markersize=7, label=f"{name}, against the {against}")
               for name in laws for against, fill in (("GPU time", LAW_STYLE[name]["color"]), ("step time", "white"))]
    fig.legend(handles=handles, loc="outside lower center", ncols=2)
    save(fig, "holdouts.png")


def padding_excess(iterations: list[dict], costs) -> list[tuple[str, float, float]]:
    """Coupling (d) per configuration with MAX_LEN padding (G beyond Σ): the median over its traced chunk iterations of
    the measured MoE and transfer phases beyond the laws at Σ, which the simulator charges, and what the laws at G add."""
    rows = []
    for (cell, _), group in by_config(iterations, ("I", "I-256", "L", "I-split-large")).items():
        traced = chunk_iterations(group, traced_only=True)
        tokens, gathered = fit.iteration_tokens(traced[0]), fit.gathered_tokens(traced[0])
        if traced[0]["injections"][0]["history_tokens"] != 0 or gathered <= tokens:
            continue
        excess = numpy.median([it["costs"]["moe_ms"] + it["costs"]["transfer_ms"]
                               - costs.moe(tokens, 4) - costs.ep_transfer(tokens) for it in traced])
        at_gathered = costs.moe(gathered, 4) + costs.ep_transfer(gathered) - costs.moe(tokens, 4) - costs.ep_transfer(tokens)
        rows.append((f"{cell}  C={traced[0]['injections'][0]['chunk_tokens']}: Σ={tokens}, G={gathered}", excess, at_gathered))
    return sorted(rows, key=lambda row: row[1])


def coupling_plot(iterations: list[dict], report: dict, costs) -> None:
    """7. The coupling terms the simulator lacks (PLAN §6.5 (a)-(d)), in ms."""
    coupling = report["coupling"]
    groups = [("(a) a decode rank in an I chunk iteration, beyond the decode law + latency_prefill",
               [("I", coupling["decode_ranks_in_chunk_iterations_ms"], None)]),
              ("(b) an idle rank's worker cost (the simulator charges 0)",
               [(cell, ms, None) for cell, ms in sorted(coupling["idle_rank_ms"].items(), key=lambda item: item[1])]),
              ("(c) the chunk rank's mixed batch: I − I-alone − its decodes, C = 504",
               [(key.replace("H=", "H = ").replace(",C=504", "").replace("131072", "128K").replace("32768", "32K"), ms, None)
                for key, ms in coupling["mixed_batch_non_additivity_ms"].items()]),
              ("(d) MAX_LEN padding: MoE + transfers beyond the laws at Σ, H = 0", padding_excess(iterations, costs))]
    labels, values, at_gathered, headers = [], [], [], []
    for header, rows in groups:
        headers.append(len(labels))
        for label, ms, gathered_ms in rows:
            labels.append(label)
            values.append(ms)
            at_gathered.append(gathered_ms)
    positions = numpy.arange(len(labels)) + numpy.repeat(numpy.arange(len(groups)), [len(rows) for _, rows in groups]) * 1.3
    fig, ax = plt.subplots(figsize=(8.8, 7.0), layout="constrained")
    ax.barh(positions, values, height=0.68, color=BLUE, edgecolor="white", linewidth=1.0, label="measured term (median)")
    marks = [(p, g) for p, g in zip(positions, at_gathered) if g is not None]
    ax.scatter([g for _, g in marks], [p for p, _ in marks], marker="|", s=260, color=INK, linewidths=2, zorder=3,
               label="what the laws add if charged at G instead of Σ")
    for position, value, gathered_ms in zip(positions, values, at_gathered):
        end = max(value, gathered_ms) if value >= 0 and gathered_ms is not None else value
        ax.text(end + (1.2 if value >= 0 else -1), position, f"{value:+.1f}", va="center", ha="left" if value >= 0 else "right",
                fontsize=8, color=INK2)
    for (header, _), start in zip(groups, headers):
        ax.text(0.0, positions[start] - 0.75, header, fontsize=8.5, color=INK, fontweight="bold",
                transform=ax.get_yaxis_transform(), ha="left", va="bottom")
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(positions, labels, fontsize=8)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(min(values) - 8, max(max(values), max(g for _, g in marks)) * 1.12)
    ax.set_xlabel("ms per iteration")
    ax.set_title("Coupling terms the simulator lacks (wave-law fit)")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=2)
    save(fig, "coupling.png")


def interference_plot(iterations: list[dict]) -> None:
    """8. Every rank's iteration (GPU time) against the chunk one rank runs, per H, with the decode-only step."""
    decode_only = [group for (cell, _), group in by_config(iterations, ("D",)).items()
                   if group[0]["ranks"][0]["decodes"] == POPULATION[0]
                   and abs(group[0]["ranks"][0]["decode_kv_tokens"] / POPULATION[0] - POPULATION[1]) < 1024]
    decode_ms = numpy.median([fit.iteration_gpu_ms(it) for it in decode_only[0]
                              if not (it["profiled"] or it["profiler_overhead"])])
    load_of = {"I": ("o", "load 1 (Sarathi, 512 per rank): I"), "I-256": ("D", "stage 9 (256 per rank): I-256"),
               "L": ("s", "load 2 (4096 per rank): L")}
    points = collections.defaultdict(list)
    for (cell, _), group in by_config(iterations, tuple(load_of)).items():
        plain = chunk_iterations(group, traced_only=False)
        injection = plain[0]["injections"][0]
        points[injection["history_tokens"]].append((injection["chunk_tokens"], numpy.median([fit.iteration_gpu_ms(it) for it in plain]), cell))
    fig, ax = plt.subplots(figsize=(8.4, 5.6), layout="constrained")
    ax.axhline(decode_ms, color=INK2, lw=1.0)
    ax.text(17, decode_ms * 1.06, f"decode-only iteration, 8 decodes at 16K per rank: {decode_ms:.1f} ms", fontsize=8, color=INK2)
    for history, color in zip(HISTORIES, ORDINAL):
        series = sorted(points[history])
        ax.plot([c for c, _, _ in series], [ms for _, ms, _ in series], color=color, lw=1.6, zorder=2)
        for chunk, ms, cell in series:
            ax.scatter(chunk, ms, s=52, marker=load_of[cell][0], color=color, edgecolors="white", linewidths=1.2, zorder=3)
        last_chunk, last_ms, _ = series[-1]
        ax.annotate(f"H = {kilo(history)}", (last_chunk, last_ms), xytext=(7, 0), textcoords="offset points", va="center",
                    fontsize=9, color=INK)
    for history in HISTORIES:
        for chunk, ms, cell in points[history]:
            if chunk in (248, 504):
                ax.annotate(f"{ms:.0f}", (chunk, ms), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=7.5,
                            color=INK2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([16, 128, 248, 504, 1024, 2040, 4088], ["16", "128", "248", "504", "1024", "2040", "4088"])
    ax.set_yticks([20, 50, 100, 200, 500, 1000, 2000], ["20", "50", "100", "200", "500", "1000", "2000"])
    ax.minorticks_off()
    ax.set_xlim(12, 6500)
    ax.set_xlabel("chunk tokens C on rank 0 (the other three ranks decode)")
    ax.set_ylabel("iteration GPU time, every rank (ms)")
    ax.set_title("Interference: one rank's chunk sets every rank's iteration (median of plain repeats)")
    ax.legend(handles=[plt.Line2D([], [], ls="", marker=marker, color=INK2, markersize=7, label=label)
                       for marker, label in load_of.values()], loc="upper left")
    save(fig, "interference_vs_chunk.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", type=Path, help="P2's results, e.g. results/a100")
    parser.add_argument("work_dir", type=Path, help="refit.py's reduced copies of the cell run directories")
    arguments = parser.parse_args()
    iterations = [iteration for run_name in RUNS.values() for iteration in fit.cell_iterations(arguments.work_dir / run_name)]
    report = json.loads((OUT / "qwen3_30b_a100_4w.report.json").read_text())
    constants, pairs_law = report["constants"], report["pairs_law"]
    pairs_constants = {**constants, **pairs_law, "attn_wave_slots": 0,
                       "latency_prefill": pairs_law["latency_prefill_by_graph_mode"]["prefill_graph"]}
    laws = {"wave law": fit.cost_model(constants), "pairs law": fit.cost_model(pairs_constants)}
    moe_plot(arguments.results_dir, iterations, constants)
    decode_plot(iterations, constants)
    chunk_plot(iterations, laws)
    transfer_plot(arguments.results_dir, iterations, constants)
    parts_plot(iterations)
    holdout_plot(iterations, laws)
    coupling_plot(iterations, report, laws["wave law"])
    interference_plot(iterations)


if __name__ == "__main__":
    main()
