"""E2's figures of a campaign (PROTOCOL.md H2: misalignment, not load, degrades decoding), drawn where its logs are,
from the logs (never from the CSVs) through summarize.py. Needs matplotlib. From the repository root
(native/figures.sh):
    python3 -m agentic_prefill.e2.figures <results>/e2/<campaign> [--out <directory>]

It writes PNGs and figures.md (what each answers, its axes, its sample) to <campaign>/figures/. Both arms do the same
work: aligned (aqua circles) runs the replicas' prefills in the same iterations, staggered (orange squares) spreads
them. The blue ramp is the interval M. A cell is a chunk size c, an interval M and a number of replicas d; a hollow
mark is a cell whose arms did not run their chunks on the same CUDA graph path, so that they differ by more than the
placement.

- throughput_ratio: the decode throughput of staggered over aligned, over d: H2 and its falsification;
- throughput: both arms' decode tokens/s, against the rate of the decode-only iterations;
- chunk_iterations: the share of iterations with a chunk, and the replicas that run one together, against the plan's;
- slowdown_vs_chunk_share: the time added to the mean iteration over that share: does misalignment cost anything else?
- token_gaps: the distribution of the decodes' gaps between tokens;
- first_token: the prefills' TTFT;
- barrier: I(t), how unequal the replicas' own work is, where the kernel traces were reduced already;
- arm_checks: the graph paths and the padding of the two arms.
"""
import argparse
import shutil
import statistics
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import yaml

from agentic_prefill import plotting
from agentic_prefill.e2 import summarize

ARMS = {"aligned": (plotting.AQUA, "o", -0.2), "staggered": (plotting.ORANGE, "s", 0.2)}   # color, marker, x shift
RATIO = "throughput_ratio_staggered_aligned"
GRAPH_GAP = 0.10   # the arms' shares of chunk forwards on a prefill graph: further apart, the cell is drawn hollow
GROUP_GAP = 0.9    # between the slots of two intervals M
PATHS = "hollow: graph paths differ"   # the legend of a hollow mark


@dataclass
class RunData:
    """What the figures need of a measured run."""
    row: dict              # summarize.summarize_run's, with I_mean and I_forwards if its trace was reduced
    gaps_ms: list[float]   # its window's iteration times, each a gap between two tokens of every decode
    ttft_ms: list[float]   # of the injections of the window's rounds


def imbalance(engine_dir: Path, window: dict | None) -> dict:
    """summarize.trace_imbalance of an already reduced trace, {} without one: on a copy, since it deletes a file
    that does not read and reduces the traces of a missing one."""
    if window is None:
        return {}
    with tempfile.TemporaryDirectory() as copy:
        try:
            shutil.copy(engine_dir / f"trace_costs-{window['profile_id']}.jsonl", copy)
        except FileNotFoundError:
            return {}
        return summarize.trace_imbalance(Path(copy), window, moe_layers=0)


def run_data(run: dict, records: list[dict], engine: dict, rows: list[dict[int, dict]], gpu_ms: dict,
             engine_dir: Path) -> RunData:
    injections = [record for record in records if record["record"] == "injection" and record["run"] == run["name"]]
    row = summarize.summarize_run(run, injections, engine, rows, gpu_ms)
    window = next((record for record in records
                   if record["record"] == "profile_window" and record["run"] == run["name"]), None)
    results, first = rows[0], run["window_first_forward_ct"]
    # A traced run's window stops a round before the profiler's start; so do the injections here, unlike
    # row["ttft_*"]: a staggered prefill of the last round may run into it (~2 s).
    rounds = range(run["warmup_rounds"], run["warmup_rounds"] + row["forwards"] // run["interval"])
    return RunData(
        {**row, **imbalance(engine_dir, window)},
        [(results[forward]["result_ns"] - results[forward - 1]["result_ns"]) / summarize.NS_PER_MS
         for forward in range(first, first + row["forwards"])],
        [(rows[record["rank"]][record["chunks"][-1][0]]["result_ns"]
          - rows[record["rank"]][record["target_forward_ct"]]["launch_ns"]) / summarize.NS_PER_MS
         for record in injections if record["round"] in rounds])


def engine_runs(engine_dir: Path, skip) -> list[RunData]:
    """An engine start's finished measured runs; skip(name, why) for what does not read (an engine still running).
    Its step log, the largest file of the results, is freed on return."""
    try:
        records = summarize.read_jsonl(engine_dir / summarize.RECORDS_FILE)
        engine = next(record for record in records if record["record"] == "engine")
        runs = [record for record in records if record["record"] == "run" and not record["warmup"]]
        if not runs:
            return []
        if engine["batching"] != "mixed":
            skip(engine_dir.name, "separate batching: decodes pause on a replica that prefills, so the iteration "
                                  "times are not their token gaps")
            return []
        rows, gpu_ms = summarize.read_step_log(engine_dir, engine["attn_dp_size"])
    except (OSError, ValueError, KeyError, StopIteration) as error:
        skip(engine_dir.name, f"its logs do not read: {error!r}")
        return []
    loaded = []
    for run in runs:
        try:
            loaded.append(run_data(run, records, engine, rows, gpu_ms, engine_dir))
        except (AssertionError, KeyError, IndexError, ZeroDivisionError) as error:
            skip(f"{engine_dir.name} {run['name']}", f"its step log is not whole: {error!r}")
    print(f"read {engine_dir.name}: {len(loaded)} runs", flush=True)
    return loaded


def load_runs(campaign_dir: Path, skip) -> list[RunData]:
    """The campaign's finished measured runs, an engine start at a time."""
    return [run for records_path in sorted(campaign_dir.glob(f"*/{summarize.RECORDS_FILE}"))
            for run in engine_runs(records_path.parent, skip)]


def span(values) -> str:
    """Their range: 1,024-2,048, or 224 if they are equal."""
    return "-".join(f"{value:,}" for value in sorted({min(values), max(values)}))


class Figures:
    def __init__(self, campaign_dir: Path, runs: list[RunData], canvas: plotting.Canvas):
        self.campaign_dir, self.runs, self.canvas = campaign_dir, runs, canvas
        rows = [run.row for run in runs]
        self.members = defaultdict(list)   # (c, M, d, arm) → its runs, one per repeat
        for run in runs:
            self.members[run.row["c"], run.row["M"], run.row["d"], run.row["arm"]].append(run)
        self.cells = {(cell["c"], cell["M"], cell["d"]): cell for cell in summarize.summarize_cells(rows)}
        self.chunks, self.intervals, self.layouts = (sorted({key[index] for key in self.cells}) for index in range(3))
        self.n_chunks = {row["c"]: row["n_c"] for row in rows}
        self.repeats = defaultdict(list)   # cell → staggered / aligned throughput, one per repeat that has both
        for repeat in sorted({row["repeat"] for row in rows}):
            for cell in summarize.summarize_cells([row for row in rows if row["repeat"] == repeat]):
                if cell[RATIO] is not None:
                    self.repeats[cell["c"], cell["M"], cell["d"]].append(cell[RATIO])
        self.t_dec_ms = {}                 # (c, d) → the engine's decode-only iteration (decode_only_ms)
        for c in self.chunks:
            for d in self.layouts:
                if (t_dec := self.decode_only_ms(c, d)) is not None:
                    self.t_dec_ms[c, d] = t_dec
        self.paths_known = any(row["chunk_graph_share"] is not None for row in rows)
        self.gpus = span([row["d"] * row["t"] for row in rows])
        self.decodes = span([row["d"] * row["B_r"] for row in rows])   # the same at every d (e2.yaml population)
        self.windows = (f"each run's whole measured window, every iteration of it "
                        f"({span([row['forwards'] for row in rows])} a run), "
                        f"{span([len(members) for members in self.members.values()])} repeat(s) of an arm and cell")

    # ------------------------------------------------------------------------------------------- the data

    def decode_only_ms(self, c: int, d: int) -> float | None:
        """T_dec of an engine: the median iteration without a chunk of its runs at the largest M that have one. At a
        small M most of them precede a chunk, whose eager launch falls in them (summarize.py), and a run whose every
        iteration has a chunk has none."""
        for interval in reversed(self.intervals):
            values = [run.row["T_dec_ms"] for arm in ARMS for run in self.members.get((c, interval, d, arm), [])
                      if run.row["T_dec_ms"] is not None]
            if values:
                return statistics.median(values)
        return None

    def values(self, cell: tuple, arm: str, value) -> list[float]:
        """value(row) of a cell's runs in an arm, those that have it."""
        values = [value(run.row) for run in self.members.get((*cell, arm), [])]
        return [number for number in values if number is not None]

    def confounded(self, cell: tuple) -> bool:
        shares = [self.cells[cell][f"{arm}_chunk_graph_share"] for arm in ARMS]
        return None not in shares and abs(shares[0] - shares[1]) > GRAPH_GAP

    # ------------------------------------------------------------------------------------------- the panels

    def slots(self, c: int) -> dict[tuple[int, int], float]:
        """(M, d) → x: a chunk size's cells, d by d, an interval after another."""
        places, x = {}, 0.0
        for interval in self.intervals:
            here = [d for d in self.layouts if (c, interval, d) in self.cells]
            places.update({(interval, d): x + index for index, d in enumerate(here)})
            x += len(here) + GROUP_GAP if here else 0
        return places

    def cell_panels(self, y_labels: list[str], height: float, **options):
        """A figure of a metric per row, a chunk size per column, x: d, grouped by M. (figure, axes, {c: slots})."""
        slots = {c: self.slots(c) for c in self.chunks}
        widths = [max(max(places.values()) + 1.3, 5 / len(slots)) for places in slots.values()]   # 5: no huge bars
        figure, axes = self.canvas.grid(len(y_labels), len(self.chunks), height=height, sharex="col",
                                        width_ratios=widths, width=0.42 * sum(widths) / len(widths) + 0.9, **options)
        for column, ((c, places), width) in enumerate(zip(slots.items(), widths)):
            middle = max(places.values()) / 2
            for row, y_label in enumerate(y_labels):
                axis = axes[row][column]
                axis.set_xlim(middle - width / 2, middle + width / 2)
                axis.grid(axis="x", visible=False)
                if column == 0:
                    axis.set_ylabel(y_label)
            axes[0][column].set_title(self.chunk_title(c))
            axis.set_xticks(list(places.values()), [str(d) for _, d in places])
            groups = defaultdict(list)
            for (interval, _), x in places.items():
                groups[interval].append(x)
            axis.xaxis.remove_overlapping_locs = False   # a group's label sits under its middle d
            axis.set_xticks([statistics.fmean(xs) for xs in groups.values()],
                            [f"\nM = {interval}" for interval in groups], minor=True)
            axis.tick_params(axis="x", which="both", length=0)
            axis.set_xlabel("replicas d")
        return figure, axes, slots

    def chunk_title(self, c: int) -> str:
        count = self.n_chunks[c]
        return f"c = {plotting.tokens(c)}\n{count} chunk{'s' if count > 1 else ''} a prefill"

    @staticmethod
    def label_bottoms(axes, label: str) -> None:
        """The x label and tick labels of each column on its lowest panel drawn."""
        for column in axes.T:
            if drawn := [axis for axis in column if axis.get_visible()]:
                drawn[-1].set_xlabel(label)
                drawn[-1].xaxis.set_tick_params(labelbottom=True)

    def mark(self, axis, x: float, arm: str, values: list[float], hollow: bool = False) -> None:
        """The mean of the repeats in the arm's style, over their min-max."""
        if values:
            color, marker, shift = ARMS[arm]
            axis.vlines(x + shift, min(values), max(values), color=color, linewidth=2)
            axis.plot([x + shift], [statistics.fmean(values)],
                      **self.canvas.style(color, marker, filled=not hollow, linewidth=0, markersize=7))

    def arm_handles(self, hollow: bool = False) -> list:
        """The legend of the arms; hollow: some marks are."""
        return [*(self.canvas.handle(arm, color, marker=marker, linewidth=0)
                  for arm, (color, marker, _) in ARMS.items()),
                *([self.canvas.handle(PATHS, plotting.GRAY, filled=False, linewidth=0)] if hollow else [])]

    def line_handle(self, label: str, **options):
        return self.canvas.plt.Line2D([], [], color=plotting.GRAY, linewidth=1.5, label=label, **options)

    def path_note(self) -> str:
        if not self.paths_known:
            return "The step logs do not say which CUDA graph path the chunks took: whether the arms took the same " \
                   "is unknown."
        return (f"A hollow mark is a cell whose arms ran a different share of their chunk iterations on a prefill CUDA "
                f"graph (more than {GRAPH_GAP * 100:.0f} points apart, arm_checks): its difference mixes the placement "
                "and the graphs, and proves nothing about the placement alone.")

    # ------------------------------------------------------------------------------------------- the figures

    def throughput_ratio(self) -> None:
        name = "throughput_ratio"
        if not self.repeats:
            return self.canvas.skip(name, "no cell has both arms in the same repeat")
        if len(self.repeats) == 1:
            (c, interval, d), ratios = next(iter(self.repeats.items()))
            return self.canvas.skip(name, f"one cell only (c = {c}, M = {interval}, d = {d}): its ratio is "
                                          f"{statistics.fmean(ratios):.2f}; throughput shows its arms"
                                          + ("; its arms' chunks ran on different graph paths (arm_checks)"
                                             if self.confounded((c, interval, d)) else ""))
        threshold, test_d = 1 - summarize.FALSIFICATION_GAP, summarize.FALSIFICATION_D
        figure, axes = self.canvas.grid(1, len(self.chunks), height=3.0, sharey=True)
        colors = dict(zip(self.intervals, plotting.ramp(len(self.intervals))))
        markers = dict(zip(self.intervals, "os^Dv<>"))
        top = 1.1
        for c, axis in zip(self.chunks, axes[0]):
            for index, interval in enumerate(self.intervals):
                points = [(self.layouts.index(d) + 0.07 * (index - (len(self.intervals) - 1) / 2),
                           self.repeats[c, interval, d], self.confounded((c, interval, d)))
                          for d in self.layouts if (c, interval, d) in self.repeats]
                color, marker = colors[interval], markers[interval]
                axis.plot([x for x, _, _ in points], [statistics.fmean(ratios) for _, ratios, _ in points],
                          **self.canvas.style(color, marker=""))
                for x, ratios, hollow in points:
                    axis.vlines(x, min(ratios), max(ratios), color=color, linewidth=1.5)
                    axis.plot([x], [statistics.fmean(ratios)], **self.canvas.style(color, marker, filled=not hollow))
                    top = max(top, max(ratios) * 1.05)
            axis.set_title(self.chunk_title(c))
            axis.set_xticks(range(len(self.layouts)), [str(d) for d in self.layouts])
            axis.set_xlim(-0.4, len(self.layouts) - 0.6)
            axis.set_xlabel("replicas d")
            self.canvas.reference(axis, y=1)
            self.canvas.reference(axis, y=threshold)
            if test_d in self.layouts:   # the test is at this d only
                axis.axvspan(self.layouts.index(test_d) - 0.28, self.layouts.index(test_d) + 0.28,
                             color=plotting.GRID, alpha=0.45, zorder=0, linewidth=0)
        axes[0][0].set_ylim(0, top)
        axes[0][0].set_ylabel("decode throughput,\nstaggered / aligned")
        hollow = any(map(self.confounded, self.repeats))
        self.canvas.save(
            figure, name, "Decode throughput of the staggered arm over the aligned one, by repeat (shaded: d = "
                          f"{test_d}, where the protocol tests H2)",
            question="does misalignment alone, at equal work, cost decode throughput, and does the loss grow with the "
                     "number of replicas d (H2)?",
            x=f"d, the attention-DP replicas that run every iteration in lockstep; the {self.gpus} GPUs and their "
              f"{self.decodes} decodes are the same at every d. A line per M, the iterations between two prefills of "
              "a replica; a panel per c, the prefill tokens of a chunk. A cell whose prefill takes M chunk iterations "
              "or more is not run: every iteration would carry a chunk in both arms.",
            y="decode tokens/s of the staggered run over those of the aligned run of the same repeat, no unit: the "
              "mean of the repeats, with their min-max as a vertical line.",
            reading=f"Below 1, the placement alone costs throughput; lines that fall from d = 2 to 8 are H2's growth. "
                    f"At d = {test_d}, a cell between {threshold:g} and {2 - threshold:g} falsifies H2 there; the "
                    "protocol names no c nor M for its test, and a rare or small chunk (large M, small c) can lose "
                    f"less than 10% whatever the placement. {self.path_note()}",
            sample=f"{self.windows}; ratios paired by repeat",
            handles=[*(self.canvas.handle(f"M = {interval}", colors[interval], marker=markers[interval])
                       for interval in self.intervals),
                     *([self.canvas.handle(PATHS, plotting.GRAY, filled=False, linewidth=0)] if hollow else []),
                     self.line_handle(f"1: no loss; {threshold:g}: H2 falsified above it at d = {test_d}",
                                      dashes=(6, 4))])

    def throughput(self) -> None:
        figure, axes, slots = self.cell_panels(["decode tokens/s"], 3.0, sharey=True)
        hollow = False
        for c, axis in zip(self.chunks, axes[0]):
            for (interval, d), x in slots[c].items():
                hollow |= (hollow_cell := self.confounded((c, interval, d)))
                for arm, (color, _, shift) in ARMS.items():
                    values = self.values((c, interval, d), arm, lambda row: row["decode_tok_s"])
                    if values:
                        axis.bar(x + shift, statistics.fmean(values), width=0.36, linewidth=1.6, edgecolor=color,
                                 color=plotting.SURFACE if hollow_cell else color)
                        axis.vlines(x + shift, min(values), max(values), color=plotting.INK, linewidth=1.2)
                if (c, d) in self.t_dec_ms:
                    decodes = d * next(run.row["B_r"] for run in self.runs if run.row["d"] == d)
                    axis.hlines(decodes / self.t_dec_ms[c, d] * 1e3, x - 0.45, x + 0.45, color=plotting.GRAY,
                                linewidth=2)
        axes[0][0].set_ylim(bottom=0)
        self.canvas.save(
            figure, "throughput", "Decode throughput of both arms (M: iterations between a replica's prefills)",
            question="how much of the decode capacity does each arm keep while the same prefills run?",
            x="d, the replicas, grouped by M, the iterations between two prefills of a replica; a panel per chunk "
              "size c.",
            y=f"output tokens/s of the {self.decodes} decodes: bars, the mean of the repeats, with their min-max. "
              "Gray line: what the decodes would give without any prefill, all of them over T_dec, the median "
              "iteration without a chunk (a derived ceiling, not a run).",
            reading="From the gray line down to the aqua bar is what the prefills cost when aligned; from aqua to "
                    "orange is what misalignment adds. The gap to the ceiling closes as M grows, prefills being rarer. "
                    + self.path_note().replace("mark", "pair of bars"),
            sample=self.windows,
            handles=[*(self.canvas.patch(arm, color) for arm, (color, _, _) in ARMS.items()),
                     *([self.canvas.plt.Rectangle((0, 0), 1, 1, facecolor=plotting.SURFACE, edgecolor=plotting.GRAY,
                                                  linewidth=1.6, label=PATHS)] if hollow else []),
                     self.line_handle("decode-only rate (all decodes / T_dec)")])

    def chunk_iterations(self) -> None:
        figure, axes, slots = self.cell_panels(["% of iterations\nwith a chunk",
                                                "replicas that run one\ntogether, mean"], 2.3, sharey="row")
        for column, c in enumerate(self.chunks):
            for (interval, d), x in slots[c].items():
                for arm, (color, _, shift) in ARMS.items():
                    planned = self.cells[c, interval, d][f"{arm}_f_predicted"]
                    if planned is None:
                        continue
                    measured = self.values((c, interval, d), arm, lambda row: row["f"] * 100)
                    together = self.values((c, interval, d), arm,
                                           lambda row: row["rho"] / row["f"] if row["f"] else None)
                    work = d * self.n_chunks[c] / interval   # chunks an iteration, over the replicas
                    for axis, value, values in ((axes[0][column], planned * 100, measured),
                                                (axes[1][column], work / planned, together)):
                        axis.hlines(value, x + shift - 0.2, x + shift + 0.2, color=color, linewidth=6, alpha=0.4)
                        self.mark(axis, x, arm, values)
        lowest = min(cell[f"{arm}_f_predicted"] for cell in self.cells.values() for arm in ARMS
                     if cell[f"{arm}_f_predicted"] is not None)
        axes[0][0].set_yscale("log")
        axes[0][0].set_ylim(lowest * 60, 130)
        for axis in axes[0]:
            self.canvas.log_axis(axis.yaxis)
        axes[1][0].set_ylim(0, max(self.layouts) * 1.08)
        self.canvas.save(
            figure, "chunk_iterations", "Iterations that carry a prefill chunk, measured against planned",
            question="were the prefills placed as intended: does the staggered arm disturb d times more iterations "
                     "(at most all of them) with the same work?",
            x="d, the replicas, grouped by M; a panel per chunk size c.",
            y="top: the share of iterations in which at least one replica runs a prefill chunk, %, log scale; "
              "bottom: in those, how many replicas run one together, mean. Marks: measured, mean and min-max of the "
              "repeats; pale bars: H2's plan, n_c / M of the iterations if aligned, min(1, d n_c / M) if staggered "
              "(n_c chunks a prefill).",
            reading="Marks on their pale bars: the placement is the planned one, so the arms differ by d in the top "
                    "row, until the staggered arm reaches 100%. Top times bottom is the work, equal in both arms. A "
                    "mark off its bar means late prefills: the cell does not test H2.",
            sample=self.windows,
            handles=[*self.arm_handles(), self.canvas.plt.Line2D([], [], color=plotting.GRAY, linewidth=6,
                                                                 alpha=0.4, label="planned")])

    def slowdown_vs_chunk_share(self) -> None:
        name = "slowdown_vs_chunk_share"
        if not self.t_dec_ms:
            return self.canvas.skip(name, "every iteration carries a chunk: no decode-only iteration to compare with")
        figure, axes = self.canvas.grid(len(self.layouts), len(self.chunks), height=2.3)
        hollow = False
        for row, d in enumerate(self.layouts):
            for column, c in enumerate(self.chunks):
                axis, points = axes[row][column], defaultdict(list)
                if (c, d) not in self.t_dec_ms:
                    axis.set_visible(False)
                    continue
                for arm, (color, marker, _) in ARMS.items():
                    for interval in self.intervals:
                        hollow_cell = (c, interval, d) in self.cells and self.confounded((c, interval, d))
                        for run in self.members.get((c, interval, d, arm), []):
                            point = (run.row["f"] * 100,
                                     (run.row["iteration_ms_mean"] / self.t_dec_ms[c, d] - 1) * 100)
                            points[arm].append(point)
                            hollow |= hollow_cell
                            axis.plot(*([value] for value in point), **self.canvas.style(
                                color, marker, filled=not hollow_cell, linewidth=0, markersize=7))
                end = max(1.0, *(x for members in points.values() for x, _ in members))
                if sum(x for x, _ in points["aligned"]):
                    slope = self.cost_per_chunk_share(points["aligned"])
                    axis.plot([0, end], [0, slope * end], color=plotting.GRAY, linewidth=1.5, dashes=(6, 4), zorder=1)
                axis.set_xlim(0, end * 1.08)
                axis.set_ylim(0, max(1.0, *(y for members in points.values() for _, y in members)) * 1.12)
                axis.set_title(f"c = {plotting.tokens(c)}, d = {d} (T_dec {self.t_dec_ms[c, d]:.3g} ms)")
                if column == 0:
                    axis.set_ylabel("added time, % of T_dec")
        self.label_bottoms(axes, "% of iterations with a chunk")
        self.canvas.save(
            figure, name, "Time added to the mean iteration, over the share of iterations that carry a chunk",
            question="is the share of disturbed iterations all that misalignment changes, or is a chunk iteration "
                     "also longer (or shorter) when one replica prefills than when all do?",
            x="the measured share of iterations in which at least one replica runs a prefill chunk, %. A panel per "
              "chunk size c and number of replicas d.",
            y="the mean iteration time over T_dec, less 1, %: T_dec is the engine's median iteration without a chunk, "
              "and throughput is the decode-only rate over 1 + this. A mark per run, the intervals M left to right "
              "from the largest. Dashed, modelled: the line from 0 through the aligned runs (least squares), that is "
              "what an aligned chunk iteration adds, applied to any share.",
            reading="Staggered marks on the line: misalignment costs only by disturbing more iterations, H2's 'in "
                    "proportion'. Below it, an iteration with one replica's chunk is shorter than one with all d "
                    "(less expert work and transfer); above it, longer (more padding, or chunks off the CUDA graphs). "
                    + self.path_note(),
            sample=self.windows,
            handles=[*self.arm_handles(hollow), self.line_handle("aligned cost, extended", dashes=(6, 4))])

    @staticmethod
    def cost_per_chunk_share(points: list[tuple[float, float]]) -> float:
        """The slope of the least-squares line through 0 and the points."""
        return sum(x * y for x, y in points) / sum(x * x for x, _ in points)

    def token_gaps(self) -> None:
        figure, axes = self.canvas.grid(len(self.chunks), len(self.layouts), height=2.3, sharex=True, sharey=True)
        counts = []
        for row, c in enumerate(self.chunks):
            for column, d in enumerate(self.layouts):
                axis = axes[row][column]
                # Both arms where a cell has them; the largest M: the one where the staggered prefills overlap least.
                interval = max((interval for interval in self.intervals if (c, interval, d) in self.cells),
                               key=lambda interval: ((c, interval, d) in self.repeats, interval), default=None)
                if interval is None:
                    axis.set_visible(False)
                    continue
                for arm, (color, _, _) in ARMS.items():
                    gaps = sorted(gap for run in self.members.get((c, interval, d, arm), []) for gap in run.gaps_ms)
                    if gaps:
                        counts.append(len(gaps))
                        axis.plot(gaps, [(len(gaps) - index) / len(gaps) * 100 for index in range(len(gaps))],
                                  drawstyle="steps-post", **self.canvas.style(color, marker=""))
                axis.set_title(f"c = {plotting.tokens(c)}, d = {d}, M = {interval}")
                if column == 0:
                    axis.set_ylabel("% of gaps above")
        axes[0][0].set_xscale("log")
        axes[0][0].set_yscale("log")
        for axis in axes.flat:
            self.canvas.log_axis(axis.xaxis)
            self.canvas.log_axis(axis.yaxis)
        self.label_bottoms(axes, "gap between tokens, ms")
        self.canvas.save(
            figure, "token_gaps", "Gaps between a decode's tokens: the share of gaps above x, at each engine's "
                                  "largest M",
            question="who pays for misalignment, the median token or the tail: are the stalls longer, or more "
                     "frequent?",
            x="the time between two consecutive tokens of a decode, ms, log scale. Every decode emits a token an "
              "iteration, so these are the iteration times. A panel per chunk size c and number of replicas d, at the "
              "largest interval M run in both arms, where prefills are rarest and the arms the furthest from "
              "saturation.",
            y="the share of the gaps longer than x, %, log scale.",
            reading="The shelf between the fast gaps (left) and the stalls (right) is the share of tokens that wait "
                    "for a chunk. An orange shelf d times higher that falls at the same x: stalls as long, but d times "
                    "more frequent, so the tail's percentiles move first. A shelf above 50%: the median token pays. A "
                    "fall further right: longer stalls.",
            sample=f"every iteration of the measured windows at that M, repeats pooled: n = {span(counts)} gaps a "
                   "curve",
            handles=[self.canvas.handle(arm, color, marker="") for arm, (color, _, _) in ARMS.items()])

    def first_token(self) -> None:
        figure, axes, slots = self.cell_panels(["TTFT of the prefills, ms"], 3.0)
        counts = []
        for c, axis in zip(self.chunks, axes[0]):
            for (interval, d), x in slots[c].items():
                for arm, (color, marker, shift) in ARMS.items():
                    ttft = [value for run in self.members.get((c, interval, d, arm), []) for value in run.ttft_ms]
                    if ttft:
                        counts.append(len(ttft))
                        p50, p99 = (summarize.percentile(ttft, q) for q in (50, 99))
                        axis.vlines(x + shift, p50, p99, color=color, linewidth=1.5)
                        axis.hlines(p99, x + shift - 0.13, x + shift + 0.13, color=color, linewidth=2)
                        axis.plot([x + shift], [p50], **self.canvas.style(color, marker, linewidth=0, markersize=7))
            axis.set_ylim(bottom=0)
        if not counts:
            self.canvas.plt.close(figure)
            return self.canvas.skip("first_token", "no injection in the measured rounds")
        self.canvas.save(
            figure, "first_token", "Time to first token of the prefills: p50 (mark) and p99 (dash)"
                                   + ("; a y scale per panel" if len(self.chunks) > 1 else ""),
            question="does aligning cost the prefills themselves anything: is the throughput bought with TTFT?",
            x="d, the replicas, grouped by M; a panel per chunk size c, each with its own y scale.",
            y="ms from the launch of the prefill's first iteration to the result of its last chunk, which emits its "
              "first token; p50 and p99.",
            reading="Equal marks: the aligned arm's throughput is free for the prefills. A higher aqua mark: an "
                    "iteration with all d chunks is longer, and the prefills pay for it. E2 places the prefills, so no "
                    "TTFT here holds the time that a real delayer keeps a prefill waiting for the others (E3 measures "
                    "it).",
            sample=f"the injections of the measured rounds, repeats pooled: n = {span(counts)} an arm and cell. A "
                   "traced run's last round is left out: its staggered prefills may run into the profiler's start "
                   "(the percentiles of summary.txt and runs.csv hold it)",
            handles=self.arm_handles())

    def barrier(self) -> None:
        reduced = [run.row for run in self.runs if "I_mean" in run.row]
        if not reduced:
            errors = sorted({run.row["I_error"] for run in self.runs if "I_error" in run.row})
            return self.canvas.skip("barrier", f"the reduced traces do not read: {'; '.join(errors)}" if errors else
                                    "no kernel trace is reduced yet (trace_costs-*.jsonl); bash agentic_prefill/"
                                    f"native/e2_summarize.sh {self.campaign_dir.name} --traces reduces them (minutes)")
        figure, axes, slots = self.cell_panels(["I(t), mean"], 3.0, sharey=True)
        for c, axis in zip(self.chunks, axes[0]):
            for (interval, d), x in slots[c].items():
                for arm in ARMS:
                    values = self.values((c, interval, d), arm, lambda row: row.get("I_mean"))
                    self.mark(axis, x, arm, values, self.confounded((c, interval, d)))
                axis.hlines(d, x - 0.45, x + 0.45, color=plotting.GRAY, linewidth=1.5)
            self.canvas.reference(axis, y=1)
        axes[0][0].set_ylim(0, max(self.layouts) * 1.08)
        self.canvas.save(
            figure, "barrier", "Imbalance of the replicas' own work, I(t) = max / mean over the replicas (dashed: 1, "
                               "balanced)",
            question="how much GPU time do the replicas spend waiting for the one that prefills?",
            x="d, the replicas, grouped by M; a panel per chunk size c. Only runs whose kernel traces are reduced "
              "have a mark.",
            y="I(t), the mean over the traced iterations of the slowest replica's GPU time before the expert layers' "
              "gathers over the replicas' mean, no unit. 1: they all work as long; d (gray line): one replica does "
              "all the work.",
            reading="At I, the mean replica waits 1 - 1/I of the slowest one's work: half of it at I = 2. Aligned near "
                    "1 and staggered rising with d: the loss is waiting at the barrier. Staggered near 1 as well: the "
                    f"loss, if any, is not there. {self.path_note()}",
            sample=f"repeat 0 only: a traced period after the measured window, n = "
                   f"{span([row['I_forwards'] for row in reduced])} iterations a run, {len(reduced)} runs",
            handles=[*self.arm_handles(any(self.confounded((row["c"], row["M"], row["d"])) for row in reduced)),
                     self.line_handle("d, the largest possible")])

    def arm_checks(self) -> None:
        def decode_graph(row: dict) -> float | None:   # no chunk iteration replays a decode graph
            return (None if row["decode_graph_share"] is None or row["f"] == 1
                    else row["decode_graph_share"] / (1 - row["f"]) * 100)

        metrics = [(label, value) for label, value in (
            ("% of chunk iterations\non a prefill graph",
             lambda row: None if row["chunk_graph_share"] is None else row["chunk_graph_share"] * 100),
            ("% of the other iterations\non the decode graph", decode_graph),
            ("padding, % of\nthe expert layers' rows",
             lambda row: None if row["padding_share"] is None else row["padding_share"] * 100))
            if any(value(run.row) is not None for run in self.runs)]
        if not metrics:
            return self.canvas.skip("arm_checks", "the step logs hold neither graph modes nor padded tokens")
        figure, axes, slots = self.cell_panels([label for label, _ in metrics], 2.0, sharey="row")
        for row, (_, value) in enumerate(metrics):
            for column, c in enumerate(self.chunks):
                for (interval, d), x in slots[c].items():
                    for arm in ARMS:
                        self.mark(axes[row][column], x, arm, self.values((c, interval, d), arm, value))
            axes[row][0].set_ylim(-6, 106)
        confounded = [cell for cell in self.cells if self.confounded(cell)]
        self.canvas.save(
            figure, "arm_checks", "What else differs between the arms: CUDA graph paths and padding",
            question="is the comparison fair, or do the arms also differ by the path their iterations take on the "
                     "GPU?",
            x="d, the replicas, grouped by M; a panel per chunk size c.",
            y="%, the mean of the repeats with their min-max. Top: of the iterations with a chunk, those that replay "
              "a captured prefill CUDA graph (the others run eagerly, launched kernel by kernel). Middle: of the "
              "iterations without one, those that replay the decode graph. Bottom: of the token rows that the "
              "replicas bring to the expert layers, those that are padding up to the longest replica's.",
            reading="Graph shares equal in both arms: the same path, a fair comparison. Different: the eager arm also "
                    "pays the kernels' launches, and the cell mixes both effects (hollow in the other figures; the "
                    "campaigns *_full_eager run every chunk eagerly in both arms). The padding may differ: it is part "
                    "of what misalignment costs, the replicas without a chunk being padded to the one that has it.",
            sample=f"{self.windows}. Cells whose chunks ran on different paths: {len(confounded)} of "
                   f"{len(self.cells)}" + ("" if self.paths_known else " (unknown: no graph mode in the step logs)"),
            handles=self.arm_handles())

    def draw(self) -> None:
        self.throughput_ratio()
        self.throughput()
        self.chunk_iterations()
        self.slowdown_vs_chunk_share()
        self.token_gaps()
        self.first_token()
        self.barrier()
        self.arm_checks()


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("campaign_dir", type=Path)
    parser.add_argument("--out", type=Path, help="in place of <campaign>/figures")
    arguments = parser.parse_args(argv)
    campaign_dir = arguments.campaign_dir.resolve()
    config = yaml.safe_load((campaign_dir / "e2.yaml").read_text())
    injection = config["injection"]
    canvas = plotting.Canvas(arguments.out or campaign_dir / "figures", "")
    runs = load_runs(campaign_dir, canvas.skip)
    canvas.heading = (f"E2 {campaign_dir.name}: {config['model_path'].split('/')[-1]}, prefills of "
                      f"{injection['new_tokens']:,} new tokens after {plotting.tokens(injection['cached_tokens'])} "
                      f"cached, {len(runs)} runs")
    if runs:
        Figures(campaign_dir, runs, canvas).draw()
    else:
        canvas.skip("every figure", "no finished measured run to draw")
    canvas.write_index()


if __name__ == "__main__":
    main(sys.argv[1:])
