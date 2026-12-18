"""E1b's figures of a campaign, from its step logs and trace costs through summarize.py, which defines every metric
(moe_phase.py: the MoE phase's). Needs matplotlib. From the repository root (native/figures.sh):
    python3 -m agentic_prefill.e1b.figures <results>/e1b/<campaign> [--out <directory>]
It writes PNGs and figures.md to <campaign>/figures/; the campaign's CSVs are neither read nor written, nor are its traces:
a window not reduced yet stays so, is left out of the traced figures, and is counted in the output and the reasons
(e1b_summarize.sh reduces it). A figure whose data the campaign lacks is listed in figures.md with the reason; one that fails
leaves the others, and the exit status says so.

The propagation, over the runs where one replica prefills (m = 1):
- propagation: the share of a chunk's added time that reaches the replicas that do not run it;
- others_slowdown: their iteration during a chunk, in decode-only iterations, over the cached context, a line per d;
- barrier_split: what that added time is made of (traced chunks);
- cost_of_a_prefill: their longest iteration during a prefill and the iterations they lose to it, over the chunk size.
The forward and its MoE phase, over every run; the bars or series of a chunk size are the m replicas that prefill
together if the campaign varies m, else the contexts K:
- forward_parts: a forward's time split into compute before the gather, transfer, router, experts and the rest
  (traced);
- router_vs_chunk: the router's time, and its share of the MoE phase, over the chunk size (traced);
- moe_vs_aligned: the MoE phase without its router, and the rows it gathers, over m (traced);
- prefill_latency: a prefill's end-to-end latency over m.
"""
import argparse
import statistics
import sys
import traceback
from collections import defaultdict
from pathlib import Path

from agentic_prefill.e1b import moe_phase, summarize
from agentic_prefill.plotting import GRAY, INK, PARTS, SURFACE, Canvas, ramp, tokens

# cells.csv's trace_<part>_ms, in summarize.SPLIT's order.
SPLIT_LABELS = {"wait": "waiting for the prefill", "graph": "own work, no decode graph",
                "padding": "padded rows (at most)", "expert": "expert work (at least)", "other": "other"}
FORWARD_LABELS = ("compute before the gather", "transfer", "router", "experts", "other: waits, host")
NO_SPLIT = ("the traces' kernels do not show the router: reduced before its split was written, or kernel names that "
            "analysis/traces.py does not know")
NO_TRACES = "no traced window was reduced (trace_costs.jsonl): e1b_summarize.sh reduces those left"


def from_zero(axis) -> None:
    """The y axis from 0 (or below, if a value is), with room above the highest value."""
    low, high = axis.get_ylim()
    low = min(low, 0.0)
    axis.set_ylim(low, high + 0.08 * (high - low))


def split_percent(row: dict) -> dict[str, float] | None:
    """A cells.csv row's barrier split, in % of the added time: each part over the sum of the positive ones, so that a
    slightly negative part cannot blow the others up. A part the step log cannot give (no padded_tokens) is left
    out."""
    parts = {part: row[f"trace_{part}_ms"] for part in summarize.SPLIT if row[f"trace_{part}_ms"] is not None}
    total = sum(max(value, 0.0) for value in parts.values())
    return {part: value / total * 100 for part, value in parts.items()} if total > 0 else None


def forward_parts(cell: dict, forward_ms: float) -> list[float] | None:
    """A moe.csv row's forward, in FORWARD_LABELS' order: on a replica that prefills (m = 0: that decodes) its own
    compute, then the parts all share; the rest of forward_ms, at least 0. The router counts in the experts if
    unknown."""
    router = cell["router_ms"] or 0.0
    own = cell["pre_barrier_prefill_ms"] if cell["m"] else cell["pre_barrier_decode_ms"]
    if None in (own, cell["transfer_ms"], cell["moe_phase_ms"]):
        return None
    parts = [own, cell["transfer_ms"], router, cell["moe_phase_ms"] - router]
    return [*parts, max(forward_ms - sum(parts), 0.0)]


def over_one_prefill(cells: list[dict], key: str, base_key: str | None = None) -> dict[tuple, float]:
    """(d, batching, c, m) -> moe.csv's key over base_key (default: key) of the same cell at m = 1, where both are
    known."""
    base = {(cell["d"], cell["batching"], cell["c"]): cell[base_key or key] for cell in cells if cell["m"] == 1}
    return {(*where, cell["m"]): cell[key] / base[where] for cell in cells
            if cell[key] is not None and base.get(where := (cell["d"], cell["batching"], cell["c"]))}


class Figures:
    def __init__(self, summary: summarize.Summary, canvas: Canvas):
        self.summary, self.canvas = summary, canvas
        grid, config = summary.config["grid"], summary.config
        self.gap_factor = config["analysis"]["gap_target_factor"]
        replicas = sorted({config["layouts"][layout]["attn_dp_size"] for layout in grid["layouts"]})
        new_tokens, counts = max(grid["new_tokens"]), [m for m in grid["aligned_prefills"] if m <= max(replicas)]
        # Colors by the planned values, so that a partly finished campaign keeps the finished one's.
        self.colors = {name: dict(zip(values, ramp(len(values)))) for name, values in (
            ("d", replicas), ("c", sorted(grid["chunk_tokens"])), ("K", sorted(grid["cached_tokens"])), ("m", counts))}
        self.cells = [cell for cell in summary.cells if cell.row["P"] == new_tokens]
        self.measured = [cell for cell in self.cells if cell.row["injections"]]
        # The MoE figures' second variable: m, at the largest K, or else K.
        self.inner = "m" if len(counts) > 1 else "K"
        self.forwards = [cell for cell in summary.moe_cells if not cell["m"] or (cell["P"] == new_tokens and (
            self.inner == "K" or cell["K"] == max(grid["cached_tokens"])))]
        self.batchings = len(grid["batching"])
        self.prefill = f"a prefill of {new_tokens:,} new tokens"

    # ------------------------------------------------------------------------------------------- shared

    def label(self, name: str, value: int) -> str:
        return f"{name} = {tokens(value) if name in 'cK' else value}"

    def group_label(self, group: tuple, gpus: bool = False) -> str:
        """group: (d, batching, t)."""
        d, batching, t = group
        return (f"d = {d}" + (f" replicas of {t} GPU{'s' if t > 1 else ''}" if gpus else "")
                + (f", {batching}" if self.batchings > 1 else ""))

    def group_style(self, group: tuple) -> dict:
        """A layout's line: its d's color, hollow in separate batching."""
        return self.canvas.style(self.colors["d"][group[0]], filled=group[1] == "mixed")

    def group_handles(self, groups: list[tuple]) -> list:
        return [self.canvas.handle(self.group_label(group), self.colors["d"][group[0]], filled=group[1] == "mixed")
                for group in groups]

    @staticmethod
    def groups(rows: list[dict]) -> list[tuple]:
        return sorted({(row["d"], row["batching"], row["t"]) for row in rows})

    @staticmethod
    def values(rows: list[dict], name: str) -> list[int]:
        return sorted({row[name] for row in rows if row[name] is not None})

    @staticmethod
    def of(rows: list[dict], group: tuple, **where) -> list[dict]:
        return [row for row in rows if (row["d"], row["batching"], row["t"]) == group
                and all(row[name] == value for name, value in where.items())]

    def save(self, figure, name: str, title: str, handles: list, **entry) -> None:
        self.canvas.save(figure, name, title, handles=handles, **entry)

    def dashed(self, label: str):
        return self.canvas.handle(label, GRAY, marker="", linewidth=1.2, dashes=(6, 4))

    def target(self):
        return self.dashed(f"gap target, {self.gap_factor} x T_dec")

    def legend(self, name: str, values: list[int], **options) -> list:
        return [self.canvas.handle(self.label(name, value), self.colors[name][value], **options) for value in values]

    def fixed(self, rows: list[dict], *names: str) -> str:
        """', K = 32K' for each of the names with a single value in the rows."""
        values = {name: self.values(rows, name) for name in names}
        return "".join(f", {self.label(name, found[0])}" for name, found in values.items() if len(found) == 1)

    @staticmethod
    def clocks(rows: list[dict], key: str = "clock") -> str:
        """The clocks of the rows' added time: 'GPU time', 'wall time' or 'GPU time/wall time'."""
        return "/".join(sorted({row[key] for row in rows if row[key]}))

    def clock_text(self, rows: list[dict]) -> str:
        clocks = self.clocks(rows)
        return ("In GPU time, a forward's own" if clocks == summarize.GPU_CLOCK else
                f"In {clocks}: without GPU times in the step log, the time between two results, which holds the launch of "
                "the next chunk and not its own, so a share is only right if the chunks are alike or launch fast")

    def token_axis(self, axis, values: list[int], log: bool) -> None:
        """Ticks at the grid's own values of c (log) or K."""
        if log:
            axis.set_xscale("log")
        axis.set_xticks(values, [tokens(value) for value in values])
        axis.xaxis.set_minor_locator(self.canvas.ticker.NullLocator())
        axis.margins(x=0.08)

    @staticmethod
    def untraced(rows: list[dict]) -> str:
        chunks = sum(row["chunk_forwards"] for row in rows)
        return (f"whole runs, from the step log: every chunk forward of the untraced prefills ({chunks:,} chunk "
                f"forwards, {sum(row['injections'] for row in rows)} prefills, {len(rows)} cells (d, c, K))")

    @staticmethod
    def traced_sample(rows: list[dict]) -> str:
        chunks = sum(row["traced_forwards"] for row in rows if row["m"])
        decode = sum(row["traced_forwards"] for row in rows if not row["m"])
        return (f"sampled: the traced prefills' full chunk forwards ({chunks:,})"
                + (f" and the decode-only forwards before them ({decode})" if decode else "")
                + ", the profiler running; medians per cell")

    def inner_meaning(self) -> str:
        return "m, the replicas that prefill on the same forward" if self.inner == "m" else "K, the cached context"

    # ------------------------------------------------------------------------------------------- the propagation

    def propagation(self) -> None:
        rows = [cell.row for cell in self.measured]
        if not rows:
            return self.canvas.skip("propagation", "no measured run where one replica prefills")
        groups = self.groups(rows)
        figure, axes = self.canvas.grid(1, len(groups), height=3.2, sharex=True, sharey=True)
        shares = [row["other_over_active"] * 100 for row in rows if row["delta_active_median_ms"] > 0]
        low, high = min([0.0, *shares]) * 1.1, max([130.0, *(share * 1.1 for share in shares)])
        drawn = total = 0
        for axis, group in zip(axes[0], groups):
            for cell in self.measured:
                if not self.of([cell.row], group):
                    continue
                color = self.colors["c"][cell.row["c"]]
                chunks = [tuple(summarize.own_delta(chunk, target, cell.row["clock"]) for target in summarize.TARGETS)
                          for injection in cell.injections for chunk in injection.chunks]
                points = [(active, other / active * 100) for active, other in chunks
                          if active > 0 and low <= other / active * 100 <= high]
                drawn, total = drawn + len(points), total + len(chunks)
                if points:
                    axis.plot(*zip(*points), color=color, marker=".", markersize=4, linewidth=0, alpha=0.45, zorder=2)
                if cell.row["delta_active_median_ms"] > 0:
                    axis.plot([cell.row["delta_active_median_ms"]], [cell.row["other_over_active"] * 100],
                              **self.canvas.style(color, linewidth=0, zorder=3))
            self.canvas.reference(axis, y=100)
            axis.set_title(self.group_label(group, gpus=True))
            axis.set_xlabel("time the chunk adds on its own replica, ms")
        axes[0][0].set_xscale("log")
        axes[0][0].set_ylim(low, high)
        for axis in axes[0]:
            self.canvas.log_axis(axis.xaxis)
        axes[0][0].set_ylabel("added on the other replicas,\n% of it")
        self.save(
            figure, "propagation", "The share of a chunk's added time that reaches the replicas that do not run it "
            "(small: a chunk forward; large: the median of a chunk size and context)",
            [*self.legend("c", self.values(rows, "c"), linewidth=0), self.dashed("all of it")],
            question="what share of a chunk's cost do the replicas that did not ask for it pay?",
            x="Delta_active: the time the chunk adds to a forward of the replica that runs it (the forward with the "
              "chunk - its median decode-only one), ms, log scale. " + self.clock_text(rows),
            y="Delta_other / Delta_active, %: the same added time on the other replicas (their mean), as a share of it",
            reading="at 100% the expert exchange makes every replica wait for the whole chunk: the lockstep that H2 "
                    "assumes. Below it, part of the chunk's cost stays on its replica. Points that keep the same "
                    "height from left to right mean that the share depends neither on the chunk size nor on the "
                    "context; compare the panels for d. The spread of the small points on the left is noise over a "
                    "few ms",
            sample=self.untraced(rows) + (f"; {total - drawn} of them not drawn (Delta_active <= 0, or off the axes)"
                                          if drawn < total else ""))

    def slowdown_axis(self, axis, rows: list[dict], key: str) -> None:
        """Iterations over T_dec in log scale, room for the gap target."""
        values = [1 + row[key] / row["T_dec_other_ms"] for row in rows]
        axis.set_yscale("log")
        axis.set_ylim(min(0.9, min(values) * 0.9), max(self.gap_factor, *values) * 1.35)
        self.canvas.log_axis(axis.yaxis)

    def others_slowdown(self) -> None:
        rows = [cell.row for cell in self.measured]
        if len(self.values(rows, "K")) < 2:
            return self.canvas.skip("others_slowdown", "fewer than two cached contexts measured (cost_of_a_prefill "
                                                       "shows the chunk size)")
        groups, chunks = self.groups(rows), self.values(rows, "c")
        key = "delta_other_median_ms"
        figure, axes = self.canvas.grid(1, len(chunks), height=3.2, sharey=True)
        self.slowdown_axis(axes[0][0], rows, key)
        for axis, c in zip(axes[0], chunks):
            for group in groups:
                points = sorted((row["K"], 1 + row[key] / row["T_dec_other_ms"]) for row in self.of(rows, group, c=c))
                if points:
                    axis.plot(*zip(*points), **self.group_style(group))
            self.canvas.reference(axis, y=self.gap_factor)
            axis.set_title(f"chunks of c = {tokens(c)} tokens")
            self.token_axis(axis, self.values(rows, "K"), log=False)
            axis.set_xlabel("cached context K of the prefill, tokens")
        axes[0][0].set_ylabel("iteration of the other replicas,\nx their T_dec")
        self.save(
            figure, "others_slowdown", "A decode iteration on the replicas that do not prefill, while a chunk runs on "
            "another one (1 = no slowdown)", [*self.group_handles(groups), self.target()],
            question="how much slower does a replica decode because of a prefill elsewhere, and does it grow with the "
                     "prefill's context and with the number of replicas d?",
            x="K, the cached context of the prefill, tokens",
            y=f"(T_dec + Delta_other) / T_dec: the median iteration of the other replicas during a chunk, in their "
              f"median decode-only iterations, log scale; dashed, the gap target S_gap = {self.gap_factor} T_dec. "
              + self.clock_text(rows),
            reading="a rising line: the context that one request has cached slows the decodes of requests on other "
                    "GPUs. Darker lines above lighter ones: at the same decodes per GPU, a chunk costs every replica "
                    "more as d grows, its own replica having fewer GPUs (t) to compute it; this adds to H2's count of "
                    "the iterations that carry a chunk. Above the dashed line the median chunk already breaks the gap "
                    "target of users whose replica never prefilled",
            sample=self.untraced(rows))

    def barrier_split(self) -> None:
        rows = [cell.row for cell in self.cells if cell.row["trace_points"] and split_percent(cell.row)]
        if not rows:
            return self.canvas.skip("barrier_split", NO_TRACES + ", for a run where one replica prefills")
        groups = self.groups(rows)
        places = sorted({(row["c"], row["K"]) for row in rows})
        names = [name for name in "cK" if len(self.values(rows, name)) > 1] or ["c"]
        colors = dict(zip(summarize.SPLIT, PARTS))
        figure, axes = self.canvas.grid(1, len(groups), width=3.8, height=max(1.8, 0.5 + 0.33 * len(places)),
                                        sharex=True, sharey=True)
        lowest = 0.0
        for axis, group in zip(axes[0], groups):
            for row in self.of(rows, group):
                position, ends = places.index((row["c"], row["K"])), {True: 0.0, False: 0.0}
                for part, percent in split_percent(row).items():
                    side = percent >= 0
                    axis.barh(position, percent, left=ends[side], height=0.64, color=colors[part], edgecolor=SURFACE,
                              linewidth=1.2)
                    ends[side] += percent
                lowest = min(lowest, ends[False])
                axis.text(102, position, f"{row['trace_delta_traced_ms']:.3g} ms", va="center", color=INK, fontsize=8)
            axis.set_title(self.group_label(group, gpus=True))
            axis.set_xlabel("% of the time added")
            axis.grid(axis="y", visible=False)
        axes[0][0].set_xlim(lowest * 1.15, 128)
        axes[0][0].set_xticks(range(0, 101, 25))
        axes[0][0].set_yticks(range(len(places)), [",  ".join(f"{name} {tokens(dict(zip('cK', place))[name])}"
                                                             for name in names) for place in places])
        axes[0][0].set_ylim(len(places) - 0.5, -0.5)
        no_padding = sum(row["trace_padding_ms"] is None for row in rows)
        drawn = {part for row in rows for part in split_percent(row)}
        self.save(
            figure, "barrier_split", "What the other replicas spend a chunk's added time on (at a bar's end: that "
            f"time){self.fixed(rows, *{'c', 'K'} - set(names))}",
            [self.canvas.patch(SPLIT_LABELS[part] if part != "expert" or "padding" in drawn
                               else "expert work, padded rows included", color)
             for part, color in colors.items() if part in drawn],
            question="what do the other replicas pay for, hence which remedy applies: aligning or balancing the "
                     "prefills (the wait), capturing graphs for mixed forwards (the lost decode graph), gathering only "
                     "real rows (the padding)?",
            x="% of the time that a chunk adds to the other replicas' iterations, each against the decode-only "
              f"forwards traced just before ({self.clocks(rows, 'trace_clock')}). Waiting: at the MoE gathers and "
              "combines, for the slowest replica. Own "
              "work without the decode graph: the same decodes run in a prefill graph or eagerly. Padded rows (at "
              "most) and expert work (the rest, at least): the added time of the MoE phase and its transfers. Other: "
              "the work after the last layer, and in wall time the host's between the forwards",
            y="a chunk size c and cached context K, tokens; at the bar's end, the time added in ms (profiler running)",
            reading="the longest part names the remedy. Waiting that grows with c and K is H2's lockstep. The padding "
                    "is an upper bound (cost linear in the rows) and the expert work a lower one: read the two "
                    "together as the MoE phase's growth. A part drawn left of 0 is slightly negative: noise",
            sample=f"sampled: the last prefill of each run, traced, its chunk forwards on every other replica "
                   f"({sum(row['trace_points'] for row in rows):,} (chunk forward, replica) points in {len(rows)} "
                   "bars); each part is a median"
                   + (f"; no padded rows in the step log of {no_padding} bars: their padding is counted in the expert "
                      "work" if no_padding else ""))

    def cost_of_a_prefill(self) -> None:
        rows = [cell.row for cell in self.measured]
        chunks, contexts = self.values(rows, "c"), self.values(rows, "K")
        if len(chunks) < 2:
            return self.canvas.skip("cost_of_a_prefill", "fewer than two chunk sizes measured")
        groups = self.groups(rows)
        # A column per d and a line per K; with one K, one column and a line per d.
        by_context = len(contexts) > 1
        columns = [[group] for group in groups] if by_context else [groups]
        figure, axes = self.canvas.grid(2, len(columns), height=2.7, sharex=True, sharey="row")
        self.slowdown_axis(axes[0][0], rows, "delta_other_max_ms")
        for column, members in enumerate(columns):
            for group in members:
                for K in contexts:
                    cells = sorted(self.of(rows, group, K=K), key=lambda row: row["c"])
                    if not cells:
                        continue
                    style = (self.canvas.style(self.colors["K"][K], filled=group[1] == "mixed") if by_context
                             else self.group_style(group))
                    sizes = [row["c"] for row in cells]
                    axes[0][column].plot(sizes, [1 + row["delta_other_max_ms"] / row["T_dec_other_ms"]
                                                 for row in cells], **style)
                    axes[1][column].plot(sizes, [row["W_other_over_T_dec"] for row in cells], **style)
            self.canvas.reference(axes[0][column], y=self.gap_factor)
            if by_context:
                axes[0][column].set_title(self.group_label(members[0], gpus=True))
            self.token_axis(axes[1][column], chunks, log=True)
            axes[1][column].set_xlabel("chunk size c, tokens")
        axes[0][0].set_ylabel("longest iteration during\nthe prefill, x T_dec")
        axes[1][0].set_ylabel("iterations lost\nto the prefill")
        from_zero(axes[1][0])
        self.save(
            figure, "cost_of_a_prefill", f"What {self.prefill} costs each other replica: its longest iteration "
            f"(top), the iterations lost (bottom){self.fixed(rows, 'K')}",
            [*(self.legend("K", contexts) if by_context else self.group_handles(groups)), self.target()],
            question="does a user whose replica never prefilled still miss the gap target, and which chunk size costs "
                     "the neighbours least in total rather than per iteration?",
            x="c, the chunk size, tokens, log scale",
            y="top: the longest iteration of the other replicas during the prefill, so their decodes' largest token "
              f"gap, over their T_dec, log scale; dashed, the gap target {self.gap_factor} T_dec. Bottom: "
              "W_other / T_dec, the added time summed over the prefill's chunks, in decode iterations: the tokens each "
              "of their requests loses. Both in wall time, the launch of the first chunk included: an eager one "
              "lengthens the iteration before it, on every replica",
            reading="top: a point above the dashed line breaks the target of every decode on the other replicas. "
                    "Bottom: a falling line means that small chunks repeat a fixed cost (lost graph, padding) and cost "
                    "more in total; a flat one, that the chunk size only spreads the same cost. The largest c under "
                    "the dashed line is the cheapest that keeps the target; if it falls as K or d grows, no single "
                    "budget fits",
            sample=self.untraced(rows) + "; medians over the prefills")

    # ------------------------------------------------------------------------------------------- the forward, its MoE

    def forward_parts(self) -> None:
        intervals = defaultdict(list)
        for row in self.summary.moe_samples.forwards:
            intervals[moe_phase.cell_key(row)].append(row["forward_traced_ms"])
        bars = []   # (cell, its parts)
        for cell in self.forwards:
            key = tuple(cell[name] for name in moe_phase.CELL_KEYS)
            parts = forward_parts(cell, statistics.median(intervals[key])) if key in intervals else None
            if parts:
                bars.append((cell, parts))
        rows = [cell for cell, _ in bars]
        if not any(cell["m"] for cell in rows):
            return self.canvas.skip("forward_parts", NO_TRACES)
        groups, chunks = self.groups(rows), self.values(rows, "c")
        inner_values = self.values([cell for cell in rows if cell["m"]], self.inner)
        # A row per d and a column per c; with one c, a column per d.
        one = len(chunks) == 1
        figure, axes = self.canvas.grid(*((1, len(groups)) if one else (len(groups), len(chunks))),
                                        width=max(1.9, 0.75 + 0.38 * len(inner_values)), height=2.3,
                                        sharey=True if one else "col")
        for row, group in enumerate(groups):
            decode = [parts for cell, parts in bars if not cell["m"] and self.of([cell], group)]
            for column, c in enumerate(chunks):
                axis = axes[0][row] if one else axes[row][column]
                stacks = [(0, decode[0])] if decode else []
                stacks += [(1 + inner_values.index(cell[self.inner]), parts) for cell, parts in bars
                           if cell["m"] and cell["c"] == c and self.of([cell], group)]
                for position, parts in stacks:
                    bottom = 0.0
                    for value, color in zip(parts, PARTS):
                        axis.bar(position, value, bottom=bottom, width=0.75, color=color, edgecolor=SURFACE,
                                 linewidth=1.0)
                        bottom += value
                axis.set_xticks(range(len(inner_values) + 1), ["none", *(
                    tokens(value) if self.inner == "K" else str(value) for value in inner_values)])
                axis.tick_params(axis="x", length=0)
                axis.grid(axis="x", visible=False)
                axis.set_title(f"{self.group_label(group)}, {self.label('c', c)}")
        for axis in axes[:, 0]:
            axis.set_ylabel("ms per forward")
        for axis in axes[-1]:
            axis.set_xlabel("m prefilling" if self.inner == "m" else "K, tokens")
        known = any(cell["router_ms"] is not None for cell in rows)
        self.save(
            figure, "forward_parts", "Where the time of a forward goes on a replica that prefills"
            f"{self.fixed(rows, *{'K'} - {self.inner})}",
            [self.canvas.patch(label if known or label != "experts" else "experts, router included", color)
             for label, color in zip(FORWARD_LABELS, PARTS) if known or label != "router"],
            question="where does the latency of a forward go as the chunk grows, and "
                     + ("does aligning m prefills lengthen the forward?" if self.inner == "m" else
                        "which part of it does the cached context lengthen?"),
            x=f"a panel per chunk size c and d; in it, {self.inner_meaning()}; first bar (none): the decode-only "
              "forwards",
            y="ms of one forward, stacked: the replica's own compute before the MoE gather of each layer (attention, "
              "norms, projections; on the first bar, a decoding replica's), the transfer of the gathers and combines, "
              "the router, the rest of the MoE phase (the experts), and what is left of the forward: waits for a "
              "slower replica, host time (a decode-only forward's, where the step log has GPU times). Each panel has its "
              "own scale, shared by a column",
            reading=("bars of equal height in a panel: m prefills on one forward take the time of one, so aligning "
                     "them saves m - 1 forwards of that length. " if self.inner == "m" else
                     "only the compute before the gather should grow with K: the MoE phase sees the new rows alone. ")
                    + "The other replicas wait for the first part, less their own; they share the next three. A bar "
                      "without its last part: the parts fill the forward"
                    + ("" if known else ". The router is not split from the experts here"),
            sample=self.traced_sample(rows))

    def router_vs_chunk(self) -> None:
        traced = [cell for cell in self.forwards if cell["traced_forwards"]]
        rows = [cell for cell in traced if cell["m"] and cell["router_ms"] is not None and cell["moe_phase_ms"]]
        chunks = self.values(rows, "c")
        if len(chunks) < 2:
            return self.canvas.skip("router_vs_chunk", NO_TRACES if not any(cell["m"] for cell in traced) else
                                    NO_SPLIT if not rows else "fewer than two chunk sizes traced")
        groups, inner_values = self.groups(rows), self.values(rows, self.inner)
        figure, axes = self.canvas.grid(2, len(groups), width=3.8, sharex=True, sharey="row")
        for column, group in enumerate(groups):
            for index, value in enumerate(inner_values):
                cells = sorted(self.of(rows, group, **{self.inner: value}), key=lambda cell: cell["c"])
                if not cells:
                    continue
                # Series of equal values are drawn side by side.
                sizes = [cell["c"] * 1.07 ** (index - (len(inner_values) - 1) / 2) for cell in cells]
                style = self.canvas.style(self.colors[self.inner][value], linewidth=1.5, markersize=6.5)
                axes[0][column].plot(sizes, [cell["router_ms"] for cell in cells], **style)
                axes[1][column].plot(sizes, [cell["router_ms"] / cell["moe_phase_ms"] * 100 for cell in cells], **style)
            for decode in self.of(traced, group, m=0):
                if decode["router_ms"] is not None and decode["moe_phase_ms"]:
                    self.canvas.reference(axes[0][column], y=decode["router_ms"])
                    self.canvas.reference(axes[1][column], y=decode["router_ms"] / decode["moe_phase_ms"] * 100)
            axes[0][column].set_title(self.group_label(group, gpus=True))
            self.token_axis(axes[1][column], chunks, log=True)
            axes[1][column].set_xlabel("chunk size c, tokens")
        axes[0][0].set_ylabel("router, ms per forward")
        axes[1][0].set_ylabel("router, % of the MoE phase")
        for row in axes:
            from_zero(row[0])
        self.save(
            figure, "router_vs_chunk", "Router time (top) and its share of the MoE phase (bottom), over the chunk size"
            f"{self.fixed(rows, *{'K'} - {self.inner})}",
            [*self.legend(self.inner, inner_values), self.dashed("decode-only forwards")],
            question="how much does routing cost as the chunk grows, and is it a small or a large part of the MoE "
                     "phase?",
            x=f"c, the chunk size, tokens, log scale; a series per {self.inner_meaning()} (shifted sideways to stay "
              "visible where they are equal)",
            y="top: the router per forward (the gate's matrix product, the softmax and the top-k), ms summed over the "
              "layers, mean over the replicas. Bottom: that time, % of the whole phase between the gather and the "
              "combine",
            reading="top: every GPU routes all the gathered rows, padded ones included, so the time should follow "
                    "d x (c + the decodes), not the real rows: a flat start is its fixed cost per layer"
                    + (", and equal series mean that m does not matter" if self.inner == "m" else
                       ", and equal series mean that the cached context does not matter")
                    + ". Bottom: a rising share says that the router, which is not spread over the GPUs, weighs more "
                      "than the experts as chunks or d grow; a flat low one, that it can be ignored",
            sample=self.traced_sample([*rows, *(cell for cell in traced if not cell["m"])]))

    def moe_vs_aligned(self) -> None:
        name = "moe_vs_aligned"
        if self.inner == "K":
            return self.canvas.skip(name, "one prefill at a time in every run (m = 1)")
        rows = [cell for cell in self.forwards if cell["m"] and cell["traced_forwards"]]
        known = any(cell["moe_ms"] is not None for cell in rows)
        times = over_one_prefill(rows, "moe_ms" if known else "moe_phase_ms")
        if not any(m > 1 for *_, m in times):
            return self.canvas.skip(name, "no chunk size traced both with one prefill and with several")
        gathered, real = (over_one_prefill(rows, key, "gathered_rows") for key in ("gathered_rows", "rows"))
        series = [(times, True)] + ([(real, False), (gathered, True)] if gathered else [])
        groups, chunks = self.groups(rows), self.values(rows, "c")
        figure, axes = self.canvas.grid(2 if gathered else 1, len(groups), width=3.8, sharex="col", sharey="row")
        for column, group in enumerate(groups):
            counts = self.values(self.of(rows, group), "m")
            for index, c in enumerate(chunks):
                for row, (values, filled) in enumerate(series):
                    points = [(counts.index(m) + (index - (len(chunks) - 1) / 2) * 0.75 / len(chunks),
                               values[group[0], group[1], c, m])
                              for m in counts if (group[0], group[1], c, m) in values]
                    if points:
                        axes[min(row, 1)][column].plot(*zip(*points), **self.canvas.style(
                            self.colors["c"][c], filled=filled, linewidth=0, markersize=6.5))
            axes[0][column].set_title(self.group_label(group, gpus=True))
            axes[-1][column].set_xticks(range(len(counts)), counts)
            axes[-1][column].set_xlim(-0.5, len(counts) - 0.5)
            axes[-1][column].set_xlabel("m, replicas prefilling on the same forward")
            for axis in axes[:, column]:
                axis.grid(axis="x", visible=False)
                self.canvas.reference(axis, y=1)
        axes[0][0].set_ylabel("MoE phase" + (" without the router" if known else "") + ",\nx that of one prefill")
        if gathered:
            axes[1][0].set_ylabel("rows in the MoE phase,\nx those gathered for one prefill")
        for row in axes:
            row[0].set_ylim(0, max(1.3, row[0].get_ylim()[1]))
        ink = {"linewidth": 0, "markersize": 6.5}
        self.save(
            figure, name, f"The MoE phase's time{' (top) and rows (bottom)' if gathered else ''} when m replicas "
            f"prefill together{self.fixed(rows, 'K', 'c')}",
            [*self.legend("c", chunks, **ink), *([self.canvas.handle("rows gathered", GRAY, **ink),
                                                   self.canvas.handle("real rows", GRAY, filled=False, **ink)]
                                                  if gathered else [])],
            question="do prefills that run together pay more expert time than one alone, or are the others free?",
            x="m, the number of replicas that run a chunk on the same forward; side by side, the chunk sizes c",
            y="top: " + ("the MoE phase without its router" if known else
                         "the MoE phase, its router included (not split in these traces)")
              + " per forward, over the same at m = 1. Bottom: the rows that the phase runs on over those gathered at "
                "m = 1: filled, gathered, padded rows included; hollow, the real ones"
              + ("" if gathered else " (not drawn: the step log has no padded rows)"),
            reading="a flat top is no bug if the filled rows below are flat too: SGLang pads every replica to the "
                    "largest one's bucket, so one prefill alone already pays the expert time of d, and the prefills "
                    "aligned with it are free. The hollow rows' distance to the filled ones is that padding. If the "
                    "top rises with the hollow rows, the time follows the real rows; if filled and hollow rows rise "
                    "together, the forward gathered real rows only (no padding) and aligned prefills pay their share",
            sample=self.traced_sample(rows))

    def prefill_latency(self) -> None:
        if self.inner == "K":
            return self.canvas.skip("prefill_latency", "one prefill at a time in every run (m = 1)")
        rows = [cell for cell in self.forwards if cell["m"] and cell["prefills"]]
        ratios = over_one_prefill(rows, "e2e_ms_p50")
        if not any(m > 1 for *_, m in ratios):
            return self.canvas.skip("prefill_latency", "no chunk size measured both with one prefill and with several")
        groups, chunks = self.groups(rows), self.values(rows, "c")
        figure, axes = self.canvas.grid(2, len(groups), width=3.8, sharex="col", sharey="row")
        for column, group in enumerate(groups):
            counts = self.values(self.of(rows, group), "m")
            for index, c in enumerate(chunks):
                cells = sorted(self.of(rows, group, c=c), key=lambda cell: cell["m"])
                style = self.canvas.style(self.colors["c"][c], markersize=6.5)
                if cells:
                    axes[0][column].plot([counts.index(cell["m"]) for cell in cells],
                                         [cell["e2e_ms_p50"] / 1e3 for cell in cells], **style)
                points = [(counts.index(m) + (index - (len(chunks) - 1) / 2) * 0.75 / len(chunks),
                           ratios[group[0], group[1], c, m]) for m in counts if (group[0], group[1], c, m) in ratios]
                if points:
                    axes[1][column].plot(*zip(*points), **{**style, "linewidth": 0})
            axes[0][column].set_title(self.group_label(group, gpus=True))
            axes[1][column].set_xticks(range(len(counts)), counts)
            axes[1][column].set_xlim(-0.5, len(counts) - 0.5)
            axes[1][column].set_xlabel("m, replicas prefilling on the same forward")
            axes[1][column].grid(axis="x", visible=False)
            self.canvas.reference(axes[1][column], y=1)
        axes[0][0].set_ylabel("latency of a prefill, s")
        axes[1][0].set_ylabel("latency of a prefill,\nx that of one alone")
        from_zero(axes[0][0])
        axes[1][0].set_ylim(0, max(1.3, axes[1][0].get_ylim()[1]))
        self.save(
            figure, "prefill_latency", f"The latency of {self.prefill} when m replicas prefill together"
            f"{self.fixed(rows, 'K', 'c')}", self.legend("c", chunks),
            question="does aligning m prefills lengthen each of them?",
            x="m, the number of replicas whose prefills run chunk by chunk on the same forwards",
            y="top: the median latency of a prefill, from the result before its first chunk to its last chunk's, with "
              "the launch of its first chunk, s: its time to first token too, without any queueing. Bottom: the same "
              "over the latency at m = 1, same d "
              "and c",
            reading="near 1 at every m, aligning is free for the prefills: m of them finish in the time of one, and "
                    "the decodes are slowed once instead of m times. Above 1, the excess is what each prefill pays for "
                    "the others (one after the other, the last of m prefills would finish at m)",
            sample=f"whole runs, from the step log: every untraced prefill ({sum(cell['prefills'] for cell in rows)} "
                   f"prefills, {len(rows)} cells (d, c, m))")

    # -------------------------------------------------------------------------------------------

    def draw(self) -> list[str]:
        """Every figure; the names of those that failed, their errors printed."""
        failed = []
        for draw in (self.propagation, self.others_slowdown, self.barrier_split, self.cost_of_a_prefill,
                     self.forward_parts, self.router_vs_chunk, self.moe_vs_aligned, self.prefill_latency):
            try:
                draw()
            except Exception as error:   # noqa: BLE001: one figure's, the others are still wanted
                traceback.print_exc()
                self.canvas.skip(draw.__name__, f"failed: {type(error).__name__}: {error}")
                failed.append(draw.__name__)
        self.canvas.write_index()
        return failed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("campaign_dir", type=Path)
    parser.add_argument("--out", type=Path, help="in place of <campaign>/figures")
    arguments = parser.parse_args(argv)
    campaign_dir = arguments.campaign_dir.resolve()
    summary = summarize.summarize_campaign(campaign_dir, reduce_windows=False)
    for problem in summary.problems:
        print(f"not summarized: {problem}", flush=True)
    if left := summary.windows["counts"].get("not_reduced", 0):
        print(f"{left} of {summary.windows['counts']['windows']} trace windows not reduced, left out of the traced figures: "
              f"native/e1b_summarize.sh {campaign_dir.name} reduces them, then draw again", flush=True)
    population = summary.config["population"]
    canvas = Canvas(arguments.out or campaign_dir / "figures",
                    f"E1b {campaign_dir.name}: {len(summary.runs)} of {len(summary.planned)} planned runs; every "
                    f"replica decodes {population['decodes_per_gpu']} requests per GPU at "
                    f"{tokens(population['context_tokens'])} tokens of context")
    failed = Figures(summary, canvas).draw()
    if failed:
        sys.exit(f"failed: {', '.join(failed)} (the errors are above)")


if __name__ == "__main__":
    main()
