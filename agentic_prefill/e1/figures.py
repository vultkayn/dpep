"""E1's figures of a campaign (PROTOCOL.md E1, H1, H1b), drawn from its raw logs through summarize.py, whose docstring
defines the metrics. Needs matplotlib. From the repository root (native/figures.sh):
    python3 -m agentic_prefill.e1.figures <results>/e1/<campaign> [--out <directory>]
It writes PNGs and figures.md (what each answers, its axes, its sample) to <campaign>/figures/:

- chunk_cost: the time a chunk adds to its iteration against its cached context, wall and GPU time, and the fit;
- cost_model: the added time that the fits of summary.txt predict, against the measured one;
- work_per_prefill: the time that a whole prefill takes from the decodes, against its context, per chunk size;
- feasibility (H1): the first token against the largest token gap, a mark per chunk size, and both bounds;
- least_ttft (H1): the least time to first token within a tolerated slowdown, against the first-token target;
- chunk_budget (H1b): a forward's duration by its chunk size, and the largest chunk within the gap target by context;
- averaged_slowdown: the same added time averaged over a response (computed), against PPD's 25%;
- cached_read: the context's part of a chunk's cost, against one more decode that reads the same context.

Blue is wall time, orange GPU time, aqua the phantom decode; a context or a chunk size takes the ramp. Marks are
measured, lines without marks the fit's. A hollow mark: chunks that replayed a prefill CUDA graph; a filled one: eager
chunks, or a step log without graph modes. With several (B, K_d), each has its figures, named after it.
"""
import argparse
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from agentic_prefill.e1 import summarize
from agentic_prefill.plotting import AQUA, BLUE, GRAY, ORANGE, Canvas, ramp, tokens

NEAR_FULL = 0.75           # a chunk of this share of c or more counts as one of c tokens; a prefill's shorter rest not
PPD_AVERAGE = 0.25         # PPD's "under 25%" of averaged time per output token, at a context of 64K
RESPONSE_TOKENS = 10_000   # averaged_slowdown's longest response
MIN_GAP = 0.01             # feasibility's log axis: a largest gap under 1% over T_dec is drawn at 1%
ACCURACY = 0.2             # cost_model's band around measured = predicted
MARKERS = "os^Dvp"         # feasibility: one per chunk size
CLOCKS = {"delta_ms": ("wall time", BLUE), "delta_gpu_ms": ("GPU time", ORANGE)}
K_AXIS = "cached context K, tokens"


# ----------------------------------------------------------------------------------------------- the numbers


def chunk_medians(cell: summarize.Cell) -> list[dict]:
    """Per chunk index of the cell's prefills, the medians over its injections; graph: whether every one replayed a
    prefill graph (None if the step log does not say)."""
    result = []
    for members in zip(*(injection.chunks for injection in cell.injections)):
        modes = {chunk["graph_mode"] for chunk in members}
        values = {key: None if any(chunk[key] is None for chunk in members)
                  else statistics.median(chunk[key] for chunk in members)
                  for key in ("delta_ms", "delta_gpu_ms", "interval_ms")}
        result.append({**{key: members[0][key] for key in ("c", "P", "K", "j", "K_j", "c_j")}, **values,
                       "graph": None if None in modes else modes == {"prefill_graph"}})
    return result


def near_full(chunk: dict) -> bool:
    return chunk["c_j"] >= NEAR_FULL * chunk["c"]


def largest_gap(cell: summarize.Cell) -> float | None:
    """The largest gap between tokens during a prefill, median over the injections, over T_dec, minus 1. Mixed: the
    iteration with the largest added time; separate: the decodes wait for all the chunks."""
    gaps = [injection.row["tbt_max_ms"] for injection in cell.injections if injection.row["tbt_max_ms"] is not None]
    return statistics.median(gaps) / cell.row["T_dec_ms"] - 1 if gaps else None


def measured_bound(cells: list[summarize.Cell], epsilon: float) -> float:
    """H1's bound W (1 + epsilon) / epsilon in ms, W the least measured over the chunk sizes at one (P, K)."""
    return min(cell.row["W_ms"] for cell in cells) * (1 + epsilon) / epsilon


def measured_budget(cells: list[summarize.Cell], gap_ms: float, key: str = "interval_ms") -> int | None:
    """H1b's rule, at one K: the largest measured c whose every chunk forward takes gap_ms at most (key: interval_ms,
    the wall time, or gpu_ms); None if none does."""
    meets = defaultdict(lambda: True)
    for cell in cells:
        meets[cell.row["c"]] &= all(chunk[key] <= gap_ms for injection in cell.injections
                                    for chunk in injection.chunks)
    return max((c for c, met in meets.items() if met), default=None)


def predicted_budget(coefficients: dict, t_dec: float, gap_ms: float, cached: int) -> int | None:
    """The same by the fit, over the multiples of 16 up to 4,096."""
    return max((c for c in range(summarize.PREDICTION_STEP, summarize.TAU_MAX_TOKENS + 1, summarize.PREDICTION_STEP)
                if t_dec + summarize.predict_delta(coefficients, c, cached) <= gap_ms), default=None)


def context_parts(cells: list[summarize.Cell], clock: str) -> list[tuple[int, bool | None, float]]:
    """(K, graph, ms) of one chunk size: delta(c, K) - delta(c, 0), the median over the near-full chunks paired by P and
    index with the K = 0 one that ran the same way (graph or eager)."""
    at_zero, parts = {}, defaultdict(list)
    chunks = [chunk for cell in cells for chunk in chunk_medians(cell) if near_full(chunk) and chunk[clock] is not None]
    for chunk in chunks:
        if chunk["K"] == 0:
            at_zero[chunk["P"], chunk["j"], chunk["graph"]] = chunk[clock]
    for chunk in chunks:
        key = chunk["P"], chunk["j"], chunk["graph"]
        if chunk["K"] > 0 and key in at_zero:
            parts[chunk["K"], chunk["graph"]].append(chunk[clock] - at_zero[key])
    return [(cached, graph, statistics.median(values)) for (cached, graph), values in sorted(parts.items(), key=str)]


def response_tokens(cell: summarize.Cell) -> float:
    """averaged_slowdown: the response length from which W / (N T_dec) is under PPD's 25%, at least the chunks'."""
    return max(cell.row["W_over_T_dec"] / PPD_AVERAGE,
               statistics.median(injection.row["n_chunks"] for injection in cell.injections))


# ----------------------------------------------------------------------------------------------- the figures


class Figures:
    """The figures of one (B, K_d)."""

    def __init__(self, canvas: Canvas, summary: summarize.Summary, population: tuple[int, int], suffix: str = ""):
        self.canvas, self.summary, self.population, self.suffix = canvas, summary, population, suffix
        self.analysis = summary.config["analysis"]
        self.cells = [cell for cell in summary.cells if cell.group[1:] == population]
        self.phantoms = [row for row in summary.phantoms if (row["B"], row["K_d"]) == population]
        self.batchings = list(dict.fromkeys(cell.row["batching"] for cell in self.cells))   # mixed first
        self.chunks, self.new_tokens, self.contexts = (sorted({cell.row[key] for cell in self.cells})
                                                       for key in ("c", "P", "K"))
        self.c_colors, self.k_colors = (dict(zip(values, ramp(len(values)))) if values else {}
                                        for values in (self.chunks, self.contexts))
        self.c_markers = {c: MARKERS[index % len(MARKERS)] for index, c in enumerate(self.chunks)}
        self.medians = {id(cell): chunk_medians(cell) for cell in self.cells}
        every = [chunk for medians in self.medians.values() for chunk in medians]
        self.clocks = [key for key in CLOCKS if key == "delta_ms" or any(chunk[key] is not None for chunk in every)]
        self.modes = {chunk["graph"] for chunk in every}
        counts = sorted({cell.row["injections"] for cell in self.cells})
        self.repeats = "-".join(map(str, dict.fromkeys((counts[0], counts[-1])))) + " injections" if counts else ""
        self.no_gpu = "" if len(self.clocks) > 1 else ". The step log has no GPU times"

    def select(self, **values) -> list[summarize.Cell]:
        return [cell for cell in self.cells if all(cell.row[key] == value for key, value in values.items())]

    def t_dec(self, batching: str) -> float:
        """summarize.py's for H1: the median over the group's cells."""
        return statistics.median(cell.row["T_dec_ms"] for cell in self.select(batching=batching))

    def fit(self, batching: str) -> tuple[str | None, dict | None]:
        """The fit that H1 and H1b predict with: W, else chunk."""
        return summarize.prediction_fit(self.summary.fits, (batching, *self.population))

    def first_target(self, new_tokens: int) -> float:
        """S_first(P), s."""
        return self.analysis["ttft_slo_base_s"] + self.analysis["ttft_slo_per_token_ms"] * new_tokens / 1e3

    def save(self, figure, name: str, title: str, **texts) -> None:
        self.canvas.save(figure, name + self.suffix, title, **texts)

    def skip(self, name: str, why: str) -> None:
        self.canvas.skip(name + self.suffix, why)

    def mark(self, graph: bool | None, color: str, **options) -> dict:
        return self.canvas.style(color, filled=not graph, **options)

    def mode_handles(self, graph: str, eager: str) -> list:
        """The legend of the hollow and filled marks, where the step log tells them."""
        return [self.canvas.handle(label, GRAY, filled=filled, linewidth=0)
                for label, filled, mode in ((eager, True, False), (graph, False, True)) if mode in self.modes]

    def ordered_handles(self, colors: dict, name: str, **options) -> list:
        return [self.canvas.handle(f"{name} = {tokens(value)}", color, **{"marker": "", **options})
                for value, color in colors.items()]

    def k_axis(self, axis, contexts: list[int], label: bool = True) -> None:
        axis.set_xticks(contexts, [tokens(cached) for cached in contexts])
        axis.set_xlim(-0.06 * max(contexts) - 1, 1.1 * max(contexts) + 1)
        if label:
            axis.set_xlabel(K_AXIS)

    # ------------------------------------------------------------------------------------------- the cost

    def chunk_cost(self) -> None:
        chunks = [chunk for medians in self.medians.values() for chunk in medians if near_full(chunk)]
        sizes = sorted({chunk["c"] for chunk in chunks})
        if not sizes:
            return self.skip("chunk_cost", "no chunk near its full size")
        figure, axes = self.canvas.grid(len(sizes), len(self.batchings), width=4.4, height=2.7, sharex=True,
                                        sharey="row")
        reach = max(chunk["K_j"] for chunk in chunks)
        for row, c in enumerate(sizes):
            for column, batching in enumerate(self.batchings):
                axis = axes[row][column]
                axis.set_title(f"{batching} batching, c = {tokens(c)}")
                for cell in self.select(batching=batching, c=c):
                    for key, size in zip(self.clocks, (7, 5)):
                        for graph in (None, False, True):
                            points = [(chunk["K_j"], chunk[key]) for chunk in self.medians[id(cell)]
                                      if near_full(chunk) and chunk["graph"] == graph and chunk[key] is not None]
                            if points:
                                axis.plot(*zip(*points), **self.mark(graph, CLOCKS[key][1], linewidth=0,
                                                                     markersize=size,
                                                                     markeredgewidth=1.2 if graph else 0.5))
                _, coefficients = self.fit(batching)
                if coefficients:
                    axis.plot((0, reach), [summarize.predict_delta(coefficients, c, prefix) for prefix in (0, reach)],
                              color=BLUE, linewidth=1.5, zorder=1)
                if self.select(batching=batching, c=c):
                    self.canvas.reference(axis, "T_dec", y=self.t_dec(batching))
                self.k_axis(axis, self.contexts, label=row == len(sizes) - 1)
            axes[row][0].set_ylabel("added time, ms")
            axes[row][0].set_ylim(bottom=min(0, axes[row][0].get_ylim()[0]))
        kinds = {self.fit(batching)[0] for batching in self.batchings} - {None}
        handles = [self.canvas.handle(CLOCKS[key][0], CLOCKS[key][1], linewidth=0) for key in self.clocks]
        if kinds:
            handles.append(self.canvas.handle(f"fit of the wall time ({' or '.join(sorted(kinds))} fit)", BLUE,
                                              marker="", linewidth=1.5))
        self.save(
            figure, "chunk_cost", "The time a prefill chunk adds to its iteration, against the context cached before "
                                  "it",
            question="How much does a chunk's cost grow with the context already cached, and does the CPU launch of an "
                     "eager chunk hide that growth?",
            x="the context cached when the chunk runs (the prefill's cached context K and its own earlier chunks), "
              "tokens",
            y="the time the chunk adds, ms: mixed batching, its iteration less T_dec, the decode-only iteration; "
              "separate batching, its whole forward, since the decodes wait. Wall time is from result to result, GPU "
              "time the device timer's. Dashed: T_dec, where the iteration takes twice as long",
            reading="Marks that rise to the right: the cached context costs. Filled marks (eager) that stay flat while "
                    "hollow ones (a prefill graph) rise: the launch on the CPU hides the context's cost, in both "
                    "clocks. SGLang launches a forward before it handles the result of the one before, so an eager "
                    "launch counts in the wall time of the iteration before it: compare chunks by GPU time, whole "
                    "prefills by wall time (work_per_prefill). The line is the model at c tokens: where it misses the "
                    "marks, it does not hold",
            sample=f"whole runs, every injected prefill: a mark is the median over a cell's {self.repeats} of one "
                   f"chunk position ({len(chunks)} positions); chunks under {NEAR_FULL:.0%} of c, a prefill's rest, "
                   f"are left out{self.no_gpu}",
            handles=handles + self.mode_handles("on a prefill graph", "eager"))

    def cost_model(self) -> None:
        fits = {(kind, batching): self.summary.fits[(batching, *self.population), kind]
                for kind in ("W", "chunk") for batching in self.batchings}
        kinds = [kind for kind in ("W", "chunk") if any("coefficients" in fits[kind, b] for b in self.batchings)]
        if not kinds:
            return self.skip("cost_model", "no fit: " + next(iter(fits.values()))["reason"])
        figure, axes = self.canvas.grid(len(kinds), len(self.batchings), width=4.2, height=3.3)
        for row, kind in enumerate(kinds):
            for column, batching in enumerate(self.batchings):
                axis, fit = axes[row][column], fits[kind, batching]
                axis.set_title(f"{batching} batching, " + ("whole prefills (W fit)" if kind == "W"
                                                           else "chunks (chunk fit)"))
                if column == 0:
                    axis.set_ylabel("measured, ms")
                if row == len(kinds) - 1:
                    axis.set_xlabel("predicted by the fit, ms")
                if "coefficients" not in fit:
                    axis.annotate(f"no fit: {fit['reason']}", (0.03, 0.9), xycoords="axes fraction", color=GRAY,
                                  fontsize=8)
                    axis.set(xticks=[], yticks=[])
                    continue
                series = defaultdict(list)   # (c, graph) → (predicted, measured)
                for cell in self.select(batching=batching):   # cost_fit_points: a point per cell, or per chunk of it
                    features, targets = summarize.cost_fit_points([cell], kind)
                    graphs = ([cell.row["chunk_graph_share"] == 1] if kind == "W"
                              else [chunk["graph"] for chunk in self.medians[id(cell)]])
                    for values, target, graph in zip(features, targets, graphs):
                        series[cell.row["c"], graph].append((summarize.predict(fit["coefficients"], values), target))
                values = [value for points in series.values() for point in points for value in point]
                log, span = min(values) > 0, max(max(values) - min(values), abs(max(values)), 1e-3)
                low, high = ((min(values) / 1.3, max(values) * 1.3) if log
                             else (min(values) - 0.05 * span, max(values) + 0.05 * span))
                line = [low * (high / low) ** (step / 60) if log else low + (high - low) * step / 60
                        for step in range(61)]
                axis.fill_between(line, [x - ACCURACY * abs(x) for x in line], [x + ACCURACY * abs(x) for x in line],
                                  color=GRAY, alpha=0.13, linewidth=0, zorder=0)
                axis.plot(line, line, color=GRAY, linewidth=1.2, dashes=(6, 4), zorder=1)
                for (c, graph), points in sorted(series.items(), key=str):
                    axis.plot(*zip(*points), **self.mark(graph, self.c_colors[c], linewidth=0,
                                                         markersize=7 if kind == "W" else 5))
                axis.set(xlim=(low, high), ylim=(low, high), **({"xscale": "log", "yscale": "log"} if log else {}))
                if log:
                    self.canvas.log_axis(axis.xaxis)
                    self.canvas.log_axis(axis.yaxis)
                quality = [f"R2 {fit['R2']:.3f}" if fit["R2"] is not None else ""] + (
                    [f"|error| median {fit['rel_error_median']:.0%}, max {fit['rel_error_max']:.0%}"]
                    if fit["rel_error_median"] is not None else [])
                axis.annotate("\n".join(quality), (0.03, 0.97), xycoords="axes fraction", va="top", color=GRAY,
                              fontsize=8)
        points = ", ".join(f"{batching} {kind} {fits[kind, batching]['points']}" for kind in kinds
                           for batching in self.batchings)
        self.save(
            figure, "cost_model", "Added wall time, measured against the cost model a + gamma c + delta c (K + c/2) + "
                                  "eta K",
            question="Is the cost model accurate enough for the simulator and for E3's work weights?",
            x="the added time that the fit predicts, ms. W fit: of a whole prefill, summed over its chunks; chunk fit: "
              "of one chunk (both as in summary.txt)",
            y="the measured added time, ms: of a whole prefill (W), the median of its cell; or of one chunk, the "
              "median over its cell's injections. Wall time",
            reading=f"On the dashed diagonal the model is exact; the gray band is within {ACCURACY:.0%}. One chunk "
                    "size off the diagonal: the model misses a cost that depends on c, such as eager launches. Good "
                    "whole prefills with poor chunks: the wall time of neighboring chunks is shifted between them "
                    "(chunk_cost), the sum holds. The scale is linear where a value is 0 or less",
            sample=f"the points that the fits used: {points}; each a median over {self.repeats}",
            handles=self.ordered_handles(self.c_colors, "c", marker="o", linewidth=0)
                    + self.mode_handles("on prefill graphs", "eager, some or all"))

    def work_per_prefill(self) -> None:
        clocks = ["W_ms"] + (["W_gpu_ms"] if any(cell.row["W_gpu_ms"] is not None for cell in self.cells) else [])
        columns = [(batching, clock) for batching in self.batchings for clock in clocks]
        figure, axes = self.canvas.grid(len(self.new_tokens), len(columns), width=3.1, height=2.7, sharex=True,
                                        sharey="row")
        for row, new_tokens in enumerate(self.new_tokens):
            for column, (batching, clock) in enumerate(columns):
                axis = axes[row][column]
                axis.set_title(f"{batching}, {'GPU' if clock == 'W_gpu_ms' else 'wall'} time, "
                               f"P = {tokens(new_tokens)}")
                for c in self.chunks:
                    cells = [cell for cell in self.select(batching=batching, P=new_tokens, c=c)
                             if cell.row[clock] is not None]
                    if cells:
                        axis.plot([cell.row["K"] for cell in cells], [cell.row[clock] for cell in cells],
                                  color=self.c_colors[c], linewidth=2)
                    for cell in cells:
                        axis.plot([cell.row["K"]], [cell.row[clock]],
                                  **self.mark(cell.row["chunk_graph_share"] == 1, self.c_colors[c]))
                self.k_axis(axis, self.contexts, label=row == len(self.new_tokens) - 1)
            axes[row][0].set_ylabel("added by one prefill, ms")
            axes[row][0].set_ylim(bottom=min(0, axes[row][0].get_ylim()[0]))
        self.save(
            figure, "work_per_prefill", "The decode time that one whole prefill takes, in all its chunks",
            question="Does a smaller chunk reduce the work of a prefill, or only spread it over more iterations (and "
                     "pay the fixed cost of a chunk more times)?",
            x="K, the context cached before the prefill, tokens",
            y="W, the added time summed over the prefill's chunks, and over the launch of the first one, ms",
            reading="Lines on top of each other: chunking only spreads the work, which is H1's premise. A line of "
                    "small chunks far above, also at K = 0: the fixed cost of a chunk, paid ceil(P / c) times. The "
                    "rise with K is the context's cost. Where small chunks are eager (filled), their height is the "
                    "launch's",
            sample=f"whole runs; a mark is the median over a cell's {self.repeats}; P new tokens per prefill"
                   f"{self.no_gpu}",
            handles=self.ordered_handles(self.c_colors, "c")
                    + self.mode_handles("every chunk on a prefill graph", "some chunks eager"))

    # ------------------------------------------------------------------------------------------- H1

    def feasibility(self) -> None:
        epsilons = sorted(self.analysis["epsilons"])
        points = {id(cell): (max(gap, MIN_GAP) * 100, cell.row["ttft_ms_p50"] / 1e3) for cell in self.cells
                  if (gap := largest_gap(cell)) is not None and cell.row["ttft_ms_p50"] > 0}
        if not points:
            return self.skip("feasibility", "no gap between tokens measured")
        figure, axes = self.canvas.grid(len(self.new_tokens), len(self.batchings), width=4.4, height=3.2,
                                        sharex=True, sharey=True)
        gaps, ttfts = zip(*points.values())
        targets = [self.first_target(new_tokens) for new_tokens in self.new_tokens]
        left, right = min(min(gaps) / 1.5, epsilons[0] * 100 / 2.5), max(max(gaps) * 2, epsilons[-1] * 200)
        bottom, top = min(min(ttfts) / 1.6, targets[0] / 8), max(*ttfts, *targets) * 2
        for row, new_tokens in enumerate(self.new_tokens):
            for column, batching in enumerate(self.batchings):
                axis = axes[row][column]
                axis.set(xscale="log", yscale="log", xlim=(left, right), ylim=(bottom, top))
                axis.set_title(f"{batching} batching, P = {tokens(new_tokens)}")
                for epsilon in epsilons:
                    axis.fill_between((left, epsilon * 100), bottom, targets[row], color=GRAY, alpha=0.1,
                                      linewidth=0, zorder=0)
                    axis.annotate(f"{epsilon:.0%}", (epsilon * 100, bottom), xytext=(-2, 3),
                                  textcoords="offset points", ha="right", va="bottom", color=GRAY, fontsize=8)
                self.canvas.reference(axis, "S_first", y=targets[row])
                for cached in self.contexts:
                    cells = sorted((cell for cell in self.select(batching=batching, P=new_tokens, K=cached)
                                    if id(cell) in points), key=lambda cell: cell.row["c"])
                    if cells:
                        axis.plot(*zip(*(points[id(cell)] for cell in cells)), color=self.k_colors[cached],
                                  linewidth=2)
                    for cell in cells:
                        axis.plot(*([value] for value in points[id(cell)]),
                                  **self.mark(cell.row["chunk_graph_share"] == 1, self.k_colors[cached],
                                              marker=self.c_markers[cell.row["c"]]))
                if row == len(self.new_tokens) - 1:
                    axis.set_xlabel("largest token gap over T_dec, %")
                self.canvas.log_axis(axis.xaxis)
                self.canvas.log_axis(axis.yaxis)
            axes[row][0].set_ylabel("TTFT p50, s")
        self.save(
            figure, "feasibility", "First token against the largest token gap, a mark per chunk size (gray: both "
                                   "bounds met, for a tolerated slowdown of "
                                   + ", ".join(f"{epsilon:.0%}" for epsilon in epsilons) + ")",
            question="Does any chunk size meet a bound on the decodes' slowdown and the first-token target at once, "
                     "and from which context on does none?",
            x="the largest gap between two tokens of a decode during the prefill, % over T_dec, the decode-only "
              "iteration (median over the injections, log). Mixed batching: the slowest iteration; separate "
              f"batching: all the chunks, since the decodes wait for them. Under {MIN_GAP:.0%} it is drawn at "
              f"{MIN_GAP:.0%}",
            y="the time to first token of the injected prefill, p50, s (log), without a queue. Dashed: S_first = "
              f"{self.analysis['ttft_slo_base_s']:g} s + {self.analysis['ttft_slo_per_token_ms']:g} ms x P",
            reading="A mark in the gray area: that chunk size meets both bounds, against H1. A line that passes from "
                    "its right to above it without entering: no measured chunk size does, as H1 states. If the K = 0 "
                    "line stays out too, the fixed cost of a chunk decides, not its context. With separate batching "
                    "a smaller chunk moves up without moving left",
            sample=f"whole runs; a mark is one cell ({self.repeats})",
            handles=self.ordered_handles(self.k_colors, "K")
                    + [self.canvas.handle(f"c = {tokens(c)}", GRAY, marker=marker, linewidth=0)
                       for c, marker in self.c_markers.items()]
                    + self.mode_handles("every chunk on a prefill graph", "some chunks eager"))

    def least_ttft(self) -> None:
        rows = {(row["P"], row["K"], row["epsilon"]): row for row in self.summary.h1
                if (row["B"], row["K_d"]) == self.population}
        if not rows:
            return self.skip("least_ttft", "no mixed batching: with separate batching every chunk stops the decodes")
        new_tokens, contexts, epsilons = (sorted({key[index] for key in rows}) for index in (0, 1, 2))
        figure, axes = self.canvas.grid(len(new_tokens), len(epsilons), width=3.4, height=2.9, sharex=True,
                                        sharey=True)
        bounds = {(P, K, epsilon): measured_bound(self.select(batching="mixed", P=P, K=K), epsilon) / 1e3
                  for P, K, epsilon in rows}
        values = ([row[key] / 1e3 for row in rows.values()
                   for key in ("measured_least_ttft_p50_ms", "predicted_least_ttft_ms") if (row[key] or 0) > 0]
                  + [bound for bound in bounds.values() if bound > 0] + [self.first_target(P) for P in new_tokens])
        bottom, top = min(values) / 2, max(values) * 4   # room for the crosses
        kind = self.fit("mixed")[0]
        for row, P in enumerate(new_tokens):
            for column, epsilon in enumerate(epsilons):
                axis = axes[row][column]
                axis.set(yscale="log", ylim=(bottom, top))
                axis.set_title(f"slowdown up to {epsilon:.0%}, P = {tokens(P)}")
                at = [(K, rows[P, K, epsilon]) for K in contexts if (P, K, epsilon) in rows]
                bound = [(K, max(bounds[P, K, epsilon], bottom)) for K, _ in at]
                axis.fill_between(*zip(*bound), bottom, color=GRAY, alpha=0.16, linewidth=0, zorder=0)
                axis.plot(*zip(*bound), color=GRAY, linewidth=1.5, marker="." if len(bound) == 1 else "")
                self.canvas.reference(axis, "S_first", y=self.first_target(P))
                predicted = [(K, value["predicted_least_ttft_ms"]) for K, value in at]
                drawn = [value / 1e3 if (value or 0) > 0 else math.nan for _, value in predicted]
                axis.plot([K for K, _ in predicted], drawn, color=BLUE, linewidth=1.5,
                          marker="." if sum(not math.isnan(value) for value in drawn) == 1 else "")
                if any(value is not None and value <= 0 for _, value in predicted):
                    axis.annotate("the fit predicts 0 or less: not drawn", (0.03, 0.03), xycoords="axes fraction",
                                  color=GRAY, fontsize=8)
                measured = [(K, value["measured_least_ttft_p50_ms"] / 1e3) for K, value in at
                            if value["measured_least_ttft_p50_ms"] is not None]
                if measured:
                    axis.plot(*zip(*measured), **self.canvas.style(BLUE, linewidth=0))
                for height, key, marker, size in ((0.95, "measured_least_ttft_c", "x", 7),
                                                  (0.86, "predicted_c", "_", 9)):
                    none = [K for K, value in at if value[key] is None and (key != "predicted_c" or value["fit"])]
                    axis.plot(none, [height] * len(none), transform=axis.get_xaxis_transform(), color=BLUE,
                              linewidth=0, marker=marker, markersize=size, markeredgewidth=2)
                self.k_axis(axis, contexts, label=row == len(new_tokens) - 1)
                self.canvas.log_axis(axis.yaxis)
            axes[row][0].set_ylabel("least TTFT, s")
        cross = {"linewidth": 0, "markeredgecolor": BLUE, "markeredgewidth": 2}
        self.save(
            figure, "least_ttft", "The least time to first token within a tolerated slowdown of every iteration, "
                                  "mixed batching",
            question="Is H1 true, and for which contexts and tolerances: is the least time to first token that "
                     "respects the decodes' bound above the first-token target?",
            x="K, the context cached before the prefill, tokens",
            y="the least time to first token, s (log), over the chunk sizes whose every chunk adds at most the "
              "tolerated share of T_dec. Marks: over the measured chunk sizes (TTFT p50). Blue line: predicted over "
              f"every chunk size from 16 to P by the cost model ({kind or 'no'} fit). Gray: H1's bound W (1 + e) / e, "
              "W the least decode time that a prefill took at any measured chunk size, e the tolerated slowdown",
            reading="H1 holds where the gray area passes above the dashed target: no chunk size can be both. It also "
                    "holds where every chunk size breaks the tolerance (a cross for the measured ones, a dash for all "
                    "those of the model); if the gray area is then far below the target, the cause is the fixed "
                    "cost of a chunk, not the context. A mark or the line under the target: H1 fails there. Trust "
                    "the line as far as cost_model's points are on its diagonal",
            sample=f"whole runs; the medians of cells of {self.repeats}; computed as in summary.txt, whose bound is "
                   "the fit's (delta and gamma alone), not this one",
            handles=[self.canvas.handle("measured", BLUE, linewidth=0),
                     *([self.canvas.handle("predicted", BLUE, marker="", linewidth=1.5)] if kind else []),
                     self.canvas.patch("out of reach", "#dcdcdc"),
                     self.canvas.handle("none measured", BLUE, marker="x", **cross),
                     *([self.canvas.handle("none predicted", BLUE, marker="_", **cross)] if kind else [])])

    # ------------------------------------------------------------------------------------------- H1b, PPD, the read

    def chunk_budget(self) -> None:
        cells = self.select(batching="mixed")
        if not cells:
            return self.skip("chunk_budget", "no mixed batching")
        gpu = all(cell.row["T_dec_gpu_ms"] is not None and cell.row["W_gpu_ms"] is not None for cell in cells)
        key, clock = ("gpu_ms", "GPU time") if gpu else ("interval_ms", "wall time")
        t_dec = statistics.median(cell.row["T_dec_gpu_ms" if gpu else "T_dec_ms"] for cell in cells)
        kind, coefficients = self.fit("mixed")
        s_gap = self.analysis["gap_target_factor"] * t_dec
        contexts = sorted({cell.row["K"] for cell in cells})
        figure, ((left, right),) = self.canvas.grid(1, 2, width=4.8, height=3.6)
        series = defaultdict(list)   # (K, c_j, graph) → the forwards of the full chunks
        for cell in cells:
            for injection in cell.injections:
                for chunk in injection.chunks:
                    if chunk["c_j"] == min(cell.row["c"], cell.row["P"]):
                        series[cell.row["K"], chunk["c_j"], chunk["graph_mode"] == "prefill_graph"].append(chunk[key])
        sizes = sorted({size for _, size, _ in series})
        grid = [min(sizes) / 1.5 * (max(sizes) * 2.25 / min(sizes)) ** (step / 80) for step in range(81)]
        for index, cached in enumerate(contexts):
            if coefficients:
                model = [t_dec + summarize.predict_delta(coefficients, size, cached) for size in grid]
                left.plot(grid, [value if value > 0 else math.nan for value in model], color=self.k_colors[cached],
                          linewidth=1.2)
            dodge = 1.06 ** (index - (len(contexts) - 1) / 2)   # side by side, where the contexts cost the same
            for (at, size, graph), values in series.items():
                if at == cached:
                    left.plot([size * dodge], [statistics.median(values)], **self.mark(graph, self.k_colors[cached]))
        left.set(xscale="log", yscale="log", xlim=(grid[0], grid[-1]), xlabel="chunk size c, tokens",
                 ylabel=f"forward with a full chunk, {clock}, ms")
        left.set_title("A forward's duration by its chunk")
        self.canvas.reference(left, f"S_gap = {self.analysis['gap_target_factor']:g} T_dec", y=s_gap)
        self.canvas.reference(left, "T_dec", y=t_dec)
        self.canvas.log_axis(left.xaxis)
        self.canvas.log_axis(left.yaxis)
        right.set_title("The largest chunk within S_gap")
        measured = {cached: measured_budget([cell for cell in cells if cell.row["K"] == cached], s_gap, key)
                    for cached in contexts}
        budgets = [budget or 0 for budget in measured.values()]
        if coefficients:
            reach = [max(contexts) * step / 80 for step in range(81)]
            predicted = [predicted_budget(coefficients, t_dec, s_gap, cached) or 0 for cached in reach]
            right.plot(reach, predicted, color=GRAY, linewidth=1.5)
            budgets += predicted
        for cached, budget in measured.items():
            right.plot([cached], [budget or 0], clip_on=False, zorder=3,
                       **self.canvas.style(self.k_colors[cached], marker="o" if budget else "X", linewidth=0))
        if tau := measured.get(0):
            self.canvas.reference(right, f"tau* = {tokens(tau)}, profiled at K = 0", y=tau)
        right.set_ylim(0, max(*budgets, summarize.PREDICTION_STEP) * 1.15)
        right.set_ylabel("chunk size, tokens")
        self.k_axis(right, contexts)
        self.save(
            figure, "chunk_budget", "The chunk size that a gap target allows, at each cached context (mixed batching)",
            question="By how much does the chunk budget that meets the gap target shrink as the context grows, and is "
                     "the one profiled without context (tau*, as Sarathi-Serve does) broken at 32K and 64K (H1b)?",
            x="left: the chunk size, tokens (log); right: K, the context cached before the prefill, tokens",
            y=f"left: the {clock} of a forward that carries a full chunk and the decodes, ms (log): marks, the "
              f"measured median; lines, T_dec plus the cost model ({kind or 'no'} fit, of the wall time). Right: the "
              "largest chunk size whose every chunk forward stays within S_gap: marks, of the measured sizes (a cross "
              f"at 0: none of them); gray line, of every size up to {summarize.TAU_MAX_TOKENS:,} by the cost model. "
              f"S_gap = {self.analysis['gap_target_factor']:g} T_dec, both in {clock}",
            reading="H1b holds if tau*'s marks at 32K and 64K are above S_gap on the left, that is, if the right "
                    "marks fall below the dashed tau*. The fall of the gray line is by how much the budget must "
                    "shrink. " + ("GPU time is the forward's own, where the wall time would show the next forward's "
                                  "launch; summary.txt's H1b counts wall intervals, so its tau* may differ" if gpu
                                  else "Wall time holds the next forward's launch and misses the first chunk's, which "
                                       "falls in the forward before"),
            sample=f"whole runs: left, {sum(map(len, series.values()))} forwards with a full chunk (c tokens, or P "
                   "where c is larger), P pooled; right, every chunk forward",
            handles=self.ordered_handles(self.k_colors, "K", marker="o")
                    + self.mode_handles("on a prefill graph", "eager")
                    + ([self.canvas.handle("cost model", GRAY, marker="", linewidth=1.5)] if coefficients else []))

    def averaged_slowdown(self) -> None:
        new_tokens = max(self.new_tokens)
        chunks = sorted({cell.row["c"] for cell in self.select(P=new_tokens)})
        figure, axes = self.canvas.grid(len(self.batchings), len(chunks), width=3.4, height=2.9, sharex=True,
                                        sharey=True)
        for row, batching in enumerate(self.batchings):
            for column, c in enumerate(chunks):
                axis = axes[row][column]
                axis.set_title(f"{batching} batching, c = {tokens(c)}")
                cells = [cell for cell in self.select(batching=batching, c=c, P=new_tokens) if cell.row["W_ms"] > 0]
                for cell in cells:
                    color, added = self.k_colors[cell.row["K"]], cell.row["W_over_T_dec"]
                    first = (statistics.median(injection.row["n_chunks"] for injection in cell.injections)
                             if batching == "mixed" else 1)   # separate: all in one gap
                    axis.plot((first, RESPONSE_TOKENS), [added / length * 100 for length in (first, RESPONSE_TOKENS)],
                              color=color, linewidth=1.5)
                    if (gap := largest_gap(cell)) is not None and gap > 0:
                        axis.plot([1], [gap * 100], clip_on=False, zorder=3, **self.canvas.style(color, linewidth=0))
                if cells:
                    longest = max(cells, key=lambda cell: cell.row["K"])
                    axis.annotate(f"K = {tokens(longest.row['K'])}: under {PPD_AVERAGE:.0%} from\n"
                                  f"{response_tokens(longest):,.0f} tokens on", (0.97, 0.95), xycoords="axes fraction",
                                  ha="right", va="top", color=GRAY, fontsize=8)
                axis.set(xscale="log", yscale="log")
                self.canvas.reference(axis, f"{PPD_AVERAGE:.0%}", y=PPD_AVERAGE * 100)
                if row == len(self.batchings) - 1:
                    axis.set_xlabel("output tokens averaged over")
            axes[row][0].set_ylabel("slowdown of the decode, %")
        for axis in axes.flat:   # once every panel has set the shared limits
            self.canvas.log_axis(axis.xaxis)
            self.canvas.log_axis(axis.yaxis)
        self.save(
            figure, "averaged_slowdown", f"The same prefill (P = {tokens(new_tokens)}) read as a worst gap and as an "
                                         "average over the response (computed)",
            question="Can the interference measured here read as under 25%, PPD's number, once averaged over a "
                     "response, and how long must the response be?",
            x="the output tokens of the response over which the time per output token is averaged (log); at 1, the "
              "single worst token",
            y="% over the decode-only time per token (log). Lines, computed, not measured: W / (N T_dec), the added "
              "time of one prefill spread over the N tokens of a response that contains it all. Marks at 1, "
              "measured: the largest gap between two tokens",
            reading="A line crosses the dashed 25% at the response length from which the average hides the prefill: "
                    "if that is a usual length while the mark is at hundreds of %, PPD's average and H1's gaps "
                    "describe the same run. One prefill per response: several add up",
            sample=f"W and the largest gap are medians over a cell's {self.repeats}, whole runs; the lines start at "
                   "the prefill's number of chunks in mixed batching",
            handles=self.ordered_handles(self.k_colors, "K", linewidth=1.5)
                    + [self.canvas.handle("worst single gap, measured", GRAY, linewidth=0)])

    def cached_read(self) -> None:
        clock = "delta_gpu_ms" if (len(self.clocks) > 1 and self.phantoms
                                   and all(row["delta_gpu_ms"] is not None for row in self.phantoms)) else "delta_ms"
        medians = summarize.phantom_medians([{**row, "delta_ms": row[clock]} for row in self.phantoms])
        if not medians:
            return self.skip("cached_read", "no phantom decode measured")
        parts = {(batching, c): found for batching in self.batchings for c in self.chunks
                 if (found := context_parts(self.select(batching=batching, c=c), clock))}
        if not parts:
            return self.skip("cached_read", "no chunk measured both at K = 0 and at a longer context")
        fit = summarize.phantom_fits(medians)[self.population]
        fitted = "coefficients" in fit
        base = fit["coefficients"]["a"] if fitted else 0.0   # the phantom's cost at K = 0, as the chunks' is taken off
        batchings = list(dict.fromkeys(batching for batching, _ in parts))
        chunks = sorted({c for _, c in parts})
        figure, axes = self.canvas.grid(len(batchings), len(chunks), width=3.4, height=2.7, sharex=True, sharey="col")
        contexts = sorted({0, *(row["K"] for row in medians), *(part[0] for found in parts.values() for part in found)})
        name, color = CLOCKS[clock]
        for row, batching in enumerate(batchings):
            for column, c in enumerate(chunks):
                axis = axes[row][column]
                axis.set_title(f"{batching} batching, c = {tokens(c)}")
                for graph in (None, False, True):
                    points = [(cached, value) for cached, mode, value in parts.get((batching, c), []) if mode == graph]
                    if points:
                        axis.plot(*zip(*points), **self.mark(graph, color))
                if fitted:
                    axis.plot(contexts, [fit["coefficients"]["eta"] * cached for cached in contexts], color=AQUA,
                              linewidth=1.5)
                axis.plot([item["K"] for item in medians], [item["delta_ms"] - base for item in medians],
                          **self.canvas.style(AQUA, marker="D", linewidth=0, markersize=6))
                self.k_axis(axis, contexts, label=row == len(batchings) - 1)
            axes[row][0].set_ylabel(f"added {name}, ms")
        for axis in axes[0]:
            axis.set_ylim(bottom=min(0, axis.get_ylim()[0]))
        self.save(
            figure, "cached_read", "What the cached context adds to a chunk, against one more decode that reads it",
            question="How much of the context's cost is reading its keys and values once, and how much is the "
                     "attention of every token of the chunk over them?",
            x="K, the cached context, tokens",
            y=f"added {name}, ms. Chunk: its added time at K less the same chunk's at K = 0. Phantom: what one more "
              "decode (one new token) of context K adds to a decode-only iteration, "
              + ("less its fit's a, its cost at K = 0; the line is its fit's eta K" if fitted
                 else f"whole: one K measured, no fit ({fit['reason']})"),
            reading="The phantom reads the same context once, for one token. A chunk near it: the read dominates and "
                    "a larger chunk shares it for free. A chunk far above, in proportion to c: every token pays for "
                    "its attention (delta c K), which no chunk size avoids. Eager chunks at 0: their launch hides the "
                    "context (chunk_cost)",
            sample=f"whole runs: chunks of {NEAR_FULL:.0%} of c or more, the median over their positions and P, each "
                   f"a median over {self.repeats}; phantoms: {sum(row['n_forwards'] for row in self.phantoms)} decode "
                   f"forwards of {len(self.phantoms)} phantoms, the same in every panel{self.no_gpu}",
            handles=[self.canvas.handle(f"chunk, context part ({name})", color),
                     self.canvas.handle("phantom decode" + (", less a" if fitted else ""), AQUA, marker="D",
                                        linewidth=0),
                     *([self.canvas.handle("its fit, eta K", AQUA, marker="", linewidth=1.5)] if fitted else []),
                     *self.mode_handles("on a prefill graph", "eager")])

    def draw(self) -> None:
        for name in ("chunk_cost", "cost_model", "work_per_prefill", "feasibility", "least_ttft", "chunk_budget",
                     "averaged_slowdown", "cached_read"):
            if self.cells:
                getattr(self, name)()
            else:
                self.skip(name, "no injected prefill measured")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("campaign_dir", type=Path, help="<results_dir>/<campaign>, run.py's")
    parser.add_argument("--out", type=Path, help="in place of <campaign>/figures")
    arguments = parser.parse_args(argv)
    campaign_dir = arguments.campaign_dir.resolve()
    summary = summarize.summarize_campaign(campaign_dir)
    for problem in summary.problems:
        print(f"not summarized: {problem}", flush=True)
    if not summary.runs:
        sys.exit(f"no measured run in {campaign_dir}")
    config = summary.config
    populations = sorted({cell.group[1:] for cell in summary.cells}
                         | {(row["B"], row["K_d"]) for row in summary.phantoms})
    canvas = Canvas(arguments.out or campaign_dir / "figures",
                    f"E1 {campaign_dir.name}: {config['model_path'].rsplit('/', 1)[-1]}, "
                    f"{', '.join(config['grid']['layouts'])}, "
                    + " or ".join(f"B = {decodes} at {tokens(context)}" for decodes, context in populations)
                    + f", {len(summary.runs)}/{len(summary.planned)} runs")
    for population in populations:
        Figures(canvas, summary, population, "" if len(populations) == 1 else "_B{}_Kd{}".format(*population)).draw()
    canvas.write_index()


if __name__ == "__main__":
    main()
