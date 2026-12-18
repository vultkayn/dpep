"""E4's figures (PROTOCOL.md H4: under disaggregation the prefill pool's queue varies more under the closed loop than under
open-loop replay and a single-turn Poisson control of the same requests; each later turn pays recomputed tokens and bytes
sent), drawn where the logs are, from the logs (never from the CSVs) through summarize.py and metrics.py, whose docstrings
define every quantity. Needs matplotlib. From the repository root (native/figures.sh):
    python3 -m agentic_prefill.e4.figures <results>/e4/<campaign> [<results>/e4/<campaign> ...] [--out <directory>]
Several campaigns (small repeat) are read as one, as summarize.py reads them; a part_of campaign's name (first) is read from
the directory of the one it is a part of. It writes PNGs and figures.md (what each answers, its axes, its sample) to the
first campaign's figures/.

A mode keeps its color in every figure: closed loop blue circles, open loop orange squares, Poisson control gray triangles.
Panels: a cluster per column with the load on x; with one load, the clusters on x; with one cluster, a figure's rows side
by side (figures.md's "1st row" is then the first panel).
- queue_over_time: Q_P(t) over each run of one cluster: bursts around a level, or a drift;
- cv_vs_load: the CV of Q_P(t) by mode, and closed / Poisson against the 10% criterion and its chance range (H4's test);
- steady_state: the prefill pool's busy share, its offered load, the queue's growth and the demand's: did the cluster hold
  the load, and is the window stationary;
- queue_autocorrelation: how long a burst of the queue lasts;
- arrival_dispersion: D(w) over independent arrivals of the same sizes, against the window w;
- split_misfit: r*(w), the prefill share the demand of each window wants, against the static shares, and the windows missed;
- round_trip: per later turn, the tokens computed again, the KV bytes sent and the time to send them;
- first_token: TTFT by mode, and where the closed loop's first-token time goes.
A pilot (one mode, short windows, rates searched) gets queue_over_time, steady_state and first_token only.
"""
import argparse
import json
import math
import random
import statistics
import sys
import traceback
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy

from agentic_prefill import plotting
from agentic_prefill.e4 import metrics
from agentic_prefill.e4 import plan as e4_plan
from agentic_prefill.e4 import summarize

MODES = {"closed": ("closed loop", plotting.BLUE, "o"), "open": ("open loop (recorded times)", plotting.ORANGE, "s"),
         "poisson": ("Poisson control", plotting.GRAY, "^")}
EXTRA, EVICTED, BASE = plotting.AQUA, "#007a62", "#c9c9c9"   # what disaggregation adds; the evicted part; what it does not
KV_WAIT, PREFILL_WAIT = plotting.PARTS[4], plotting.PARTS[3]
MIN_WINDOWS = 3        # a window w is drawn where the measured window holds this many disjoint ones
BAND_DRAWS = 40        # redrawn independent arrivals per run (arrival_dispersion's band)
WRAP = 4               # panels per row of a figure of one mode
FIGURES = ("queue_over_time", "cv_vs_load", "steady_state", "queue_autocorrelation", "arrival_dispersion", "split_misfit",
           "round_trip", "first_token")
PILOT_FIGURES = {"queue_over_time", "steady_state", "first_token"}
SEED_MARK = {"linewidth": 0, "markersize": 4.5, "alpha": 0.45, "markeredgewidth": 0}   # one seed's, beside their mean


@dataclass
class Run:
    """What the figures need of a measured run."""
    campaign: int                  # its campaign's position in the arguments
    cluster: str
    mode: str
    rate: float
    factor: float | None           # of the pilot's knee
    seed: int
    warmup_s: float
    measured_s: float
    result: dict                   # summarize.analyse's, with add_ratio's; its requests without turn, done, chunks
    queue: numpy.ndarray           # Q_P(t), tokens, every sample_s from the run's start to the window's end
    window_queue: numpy.ndarray    # the same over the window, as summarize.py samples it
    stages: dict = field(default_factory=dict)   # mean s per measured request: kv, waiting, rest of its TTFT

    @property
    def window(self) -> tuple[int, int]:
        return self.result["window"]


@dataclass
class Group:
    """A panel's x positions: (x, tick label, cluster, rate) each."""
    title: str
    points: list
    categorical: bool


def first_token_parts(requests: list[metrics.PrefillRequest]) -> dict:
    """The measured requests' mean seconds from issue to first token, in three parts: kv, waiting for the decode server to
    allocate the KV (bootstrap); waiting, for the prefill server's first forward; rest, the forwards, the transfer and the
    first decode step. Over the completed turns whose prefill server sent their KV; {} without one."""
    parts = []
    for request in requests:
        turn, done = request.turn, request.done
        if (turn["phase"] != "measured" or turn.get("status") != "completed" or not turn.get("token_us") or not done
                or done["status"] != "sent" or None in (done["bootstrap_entry_ns"], done["wait_entry_ns"],
                                                        done["forward_entry_ns"])):
            continue
        kv = (done["wait_entry_ns"] - done["bootstrap_entry_ns"]) / metrics.NS
        waiting = (done["forward_entry_ns"] - done["wait_entry_ns"]) / metrics.NS
        parts.append((kv, waiting, turn["token_us"][0] * 1e-6 - kv - waiting))
    return dict(zip(("kv", "waiting", "rest"), (statistics.fmean(values) for values in zip(*parts)))) if parts else {}


def read_run(campaign: int, name: str, start: dict, cluster_dir: Path, analysis: dict) -> Run:
    result = summarize.analyse(name, start, cluster_dir, analysis)
    run_record, requests = result["run"], result["requests"]
    sample_s = analysis["sample_s"]
    queue, _ = metrics.queue_series(requests, run_record["start_ns"], run_record["measured_end_ns"], sample_s)
    window_queue, _ = metrics.queue_series(requests, *result["window"], sample_s)
    stages = first_token_parts(requests)
    for request in requests:   # what the figures read of them later is their arrival, work and output
        request.turn, request.done, request.chunks = {}, None, []
    return Run(campaign, run_record["engine"], run_record["mode"], run_record["rate"], run_record["load_factor"],
               run_record["seed"], run_record["warmup_s"], run_record["measured_s"], result, queue, window_queue, stages)


def load_runs(campaign_dirs: list[Path], analysis: dict) -> tuple[list[Run], dict]:
    """Every finished run of the campaigns, a cluster start at a time, and the unit costs of all of them (metrics.unit_costs),
    r*'s."""
    runs = []
    for position, campaign_dir in enumerate(campaign_dirs):
        by_start = defaultdict(list)
        for (_, name), cluster_dir in summarize.latest_runs(campaign_dir).items():
            by_start[cluster_dir].append(name)
        for cluster_dir, names in by_start.items():
            try:
                start = summarize.read_cluster(cluster_dir)
            except Exception:   # noqa: BLE001: a cluster start that does not read leaves the others
                traceback.print_exc()
                print(f"{cluster_dir.name}: not read (above), {len(names)} runs left out", flush=True)
                continue
            for name in names:
                try:
                    runs.append(read_run(position, name, start, cluster_dir, analysis))
                except Exception:   # noqa: BLE001: one run that does not read leaves the others
                    traceback.print_exc()
                    print(f"{cluster_dir.name} {name}: not read (above)", flush=True)
            print(f"read {cluster_dir.name}: {len(names)} runs", flush=True)
    costs = metrics.unit_costs([{"prefill_gpu_s": run.result["prefill_pool"]["gpu_s"],
                                 "prefill_tokens": run.result["prefill_pool"]["prefill_tokens"],
                                 "decode_gpu_s": run.result["decode_pool"]["gpu_s"],
                                 "decode_tokens": run.result["decode_pool"]["decode_tokens"]} for run in runs])
    for run in runs:
        summarize.add_ratio(run.result, costs, analysis)
    return runs, costs


# ----------------------------------------------------------------------------------------------- quantities of the figures


def detrended(series: numpy.ndarray) -> numpy.ndarray:
    """The series less its least-squares line (metrics.queue_statistics' cv_detrended's), its mean added back."""
    positions = numpy.arange(len(series))
    return series - numpy.polyval(numpy.polyfit(positions, series, 1), positions) + series.mean() \
        if len(series) > 2 else series


def autocorrelation_curve(run: Run, lags: list[int]) -> list[float | None]:
    """The window's Q_P(t), less its trend, at each lag in samples (metrics.autocorrelation)."""
    series = detrended(run.window_queue)
    return [metrics.autocorrelation(series, lag) for lag in lags]


def burst_s(lags_s: list[float], values: list[float | None]) -> float | None:
    """Where the autocorrelation first falls below 1/e, log-linear between the lags around it; None if it does not."""
    previous = None
    for lag, value in zip(lags_s, values):
        if value is None:
            continue
        if value < 1 / math.e:
            if previous is None or previous[1] == value:
                return lag
            fraction = (previous[1] - 1 / math.e) / (previous[1] - value)
            return math.exp(math.log(previous[0]) + fraction * (math.log(lag) - math.log(previous[0])))
        previous = (lag, value)
    return None


def dispersion_detrended(run: Run, widths: list[float]) -> dict:
    """D_rel(w) of the window's arrivals around their linear trend: metrics.dispersion's, the variance taken of N(w) less
    its least-squares line over the window's sliding windows; None where it has none."""
    start_ns, end_ns = run.window
    raw, result = metrics.dispersion(run.result["requests"], start_ns, end_ns, widths), {}
    for width in widths:
        work, _ = metrics.window_sums(run.result["requests"], start_ns, end_ns, width)
        entry = raw[f"{width:g}"]
        if entry["D"] is None or not entry["D_rel"] or len(work) < 3:
            result[f"{width:g}"] = None
            continue
        independent = entry["D"] / entry["D_rel"]
        result[f"{width:g}"] = float((detrended(work) - work.mean()).var() / work.mean()) / independent
    return result


def control_band(runs: list[Run], widths: list[float], draws: int) -> dict:
    """{w: (5th, 95th percentile)} of D_rel(w), the mean over runs, when each run's requests of the window arrive in their
    order at as many sorted uniform times in it, as the Poisson control redraws them (run.py poisson_requests): what
    chance gives the control."""
    rng, drawn = random.Random("e4-figures-band"), defaultdict(list)
    for _ in range(draws):
        values = defaultdict(list)
        for run in runs:
            start_ns, end_ns = run.window
            members = [request for request in run.result["requests"] if start_ns <= request.arrival_ns < end_ns]
            times = sorted(rng.randrange(start_ns, end_ns) for _ in members)
            moved = [metrics.PrefillRequest(request.rid, request.server, at, request.prompt_tokens, request.work_tokens,
                                            request.output_tokens, {}) for request, at in zip(members, times)]
            for width, entry in metrics.dispersion(moved, start_ns, end_ns, widths).items():
                if entry["D_rel"] is not None:
                    values[width].append(entry["D_rel"])
        for width, entries in values.items():
            drawn[width].append(statistics.fmean(entries))
    return {width: (float(numpy.percentile(entries, 5)), float(numpy.percentile(entries, 95)))
            for width, entries in drawn.items()}


def chance_range(noises: list[float]) -> float | None:
    """The sd of ln(mean ratio) over runs whose ratio has the sd of ln noises (metrics.control_noise): sqrt(sum sd^2) / n."""
    known = [noise for noise in noises if noise is not None]
    return math.sqrt(sum(noise ** 2 for noise in known)) / len(known) if known else None


# ----------------------------------------------------------------------------------------------- the figures


class Figures:
    def __init__(self, runs: list[Run], costs: dict, plans: list[dict], pilot: dict | None, canvas: plotting.Canvas):
        self.runs, self.costs, self.canvas, self.plt = runs, costs, canvas, canvas.plt
        self.analysis = plans[0]["analysis"]
        order = [engine["name"] for plan_data in plans for engine in plan_data["engines"]]
        self.clusters = sorted({run.cluster for run in runs}, key=lambda name: (order.index(name) if name in order
                                                                                 else len(order), name))
        self.rates = sorted({run.rate for run in runs})
        self.modes = [mode for mode in MODES if any(run.mode == mode for run in runs)]
        self.factor = {run.rate: run.factor for run in runs}
        self.pilot = pilot
        self.search = any("search" in plan_data["loads"] for plan_data in plans)
        self.shares = {run.cluster: run.result["share"] for run in runs}
        self.by = defaultdict(list)
        for run in sorted(runs, key=lambda run: (run.seed, run.campaign)):
            self.by[run.cluster, run.rate, run.mode].append(run)
        self.measured_s = min(run.measured_s for run in runs)

    # ------------------------------------------------------------------------------------------- layout

    def load_label(self, rate: float) -> str:
        """A panel's title: the load and its factor of the pilot's knee."""
        factor = self.factor.get(rate)
        return f"{rate:.3g}/s" + (f", {factor:g} x knee" if factor is not None else "")

    def load_tick(self, rate: float) -> str:
        factor = self.factor.get(rate)
        return f"{rate:.3g}" + (f"\n({factor:g} x)" if factor is not None else "")

    def groups(self) -> list[Group]:
        """A panel per cluster, the loads on x; with one load, one panel, the clusters on x."""
        if len(self.rates) == 1:
            rate = self.rates[0]
            return [Group(self.load_label(rate), [
                (index, cluster, cluster, rate) for index, cluster in enumerate(self.clusters)], True)]
        return [Group(cluster, [(rate, self.load_tick(rate), cluster, rate) for rate in self.rates
                                if any(self.by[cluster, rate, mode] for mode in self.modes)], False)
                for cluster in self.clusters]

    def log_rates(self) -> bool:
        return self.rates[-1] / self.rates[0] > 3

    def load_axis(self, axis, group: Group, label: bool = True) -> None:
        """The loads (or clusters) of a group on x; label: name the axis (always, with one group)."""
        positions, labels = [point[0] for point in group.points], [point[1] for point in group.points]
        if group.categorical:
            axis.set_xlim(-0.6, len(positions) - 0.4)
        elif self.log_rates():
            axis.set_xscale("log")
            axis.xaxis.set_minor_locator(self.canvas.ticker.NullLocator())
            axis.set_xlim(self.rates[0] / 1.25, self.rates[-1] * 1.25)
        else:
            span = self.rates[-1] - self.rates[0]
            margin = span * 0.55 / max(3, len(self.rates) - 1)   # half a bar and more
            axis.set_xlim(self.rates[0] - margin, self.rates[-1] + margin)
        axis.set_xticks(positions, labels)
        axis.grid(axis="x", visible=False)
        if (label or len(self.groups()) == 1) and not group.categorical:
            axis.set_xlabel("load, sessions/s" + (" (x the pilot's knee)" if any(self.factor.values()) else ""))

    def bar(self, group: Group, x: float) -> float:
        """A bar's width at x: the same share of the panel at every x, on a log axis too."""
        if group.categorical:
            return 0.6
        if self.log_rates():
            return x * 0.55 * math.log(self.rates[-1] / self.rates[0]) / max(3, len(self.rates) - 1)
        return 0.55 * (self.rates[-1] - self.rates[0]) / max(3, len(self.rates) - 1)

    def dodge(self, group: Group, x: float, slot: float) -> float:
        """x moved by slot (-1..1) of a mark's width, so that close marks do not hide each other."""
        if group.categorical or len(self.rates) == 1:
            return x + 0.14 * slot
        if self.log_rates():
            return x * math.exp(0.035 * slot * math.log(self.rates[-1] / self.rates[0]))
        return x + 0.035 * slot * (self.rates[-1] - self.rates[0])

    def metric_grid(self, rows: int, groups: list[Group], width: float = 3.4, height: float = 2.6):
        """axes[row][group]: a row per quantity, a column per group; with one group, the quantities side by side."""
        if len(groups) == 1:
            figure, axes = self.canvas.grid(1, rows, max(width, 4.0), height)
            return figure, [[axes[0][row]] for row in range(rows)]
        return self.canvas.grid(rows, len(groups), width, height)

    def save(self, figure, name: str, title: str, handles: list | None = None, **index) -> None:
        self.canvas.save(figure, name, title, handles=handles, **index)

    def mode_handles(self, modes: list[str] | None = None, **options) -> list:
        return [self.canvas.handle(MODES[mode][0], MODES[mode][1], **{"marker": MODES[mode][2], **options})
                for mode in (modes or self.modes)]

    def plot_modes(self, axis, group: Group, value, modes: list[str] | None = None) -> bool:
        """value(run) per mode over the group's x: each run a small pale mark if several seeds, their mean joined."""
        drawn = False
        for slot, mode in zip((-1, 0, 1), modes or self.modes):
            _, color, marker = MODES[mode]
            points = []
            for x, _, cluster, rate in group.points:
                values = [v for v in (value(run) for run in self.by[cluster, rate, mode]) if v is not None]
                if len(values) > 1:
                    axis.plot([self.dodge(group, x, slot)] * len(values), values, **SEED_MARK, color=color,
                              marker=marker)
                if values:
                    points.append((self.dodge(group, x, slot), statistics.fmean(values)))
            if points:
                axis.plot(*zip(*points), **self.canvas.style(color, marker, linewidth=0 if group.categorical else 2))
                drawn = True
        return drawn

    def reference_cluster(self) -> str:
        """The cluster that ran the most loads, the first of the plan among equals (2P2D: the pilot's)."""
        return max(self.clusters, key=lambda cluster: (sum(any(self.by[cluster, rate, mode] for mode in self.modes)
                                                           for rate in self.rates), -self.clusters.index(cluster)))

    def seeds_note(self) -> str:
        seeds = sorted({run.seed for run in self.runs})
        return f"seed {seeds[0]}" if len(seeds) == 1 else f"seeds {', '.join(map(str, seeds))}"

    # ------------------------------------------------------------------------------------------- 1. the queue

    def queue_over_time(self) -> None:
        sample_s = self.analysis["sample_s"]
        if len(self.rates) == 1:
            cluster, columns = None, [(cluster, self.rates[0]) for cluster in self.clusters]
        else:
            cluster = self.reference_cluster()
            columns = [(cluster, rate) for rate in self.rates if any(self.by[cluster, rate, m] for m in self.modes)]
        cells = [(mode, column) for mode in self.modes for column in columns]
        wrap = len(self.modes) == 1 and len(columns) > WRAP
        rows, width = (math.ceil(len(cells) / WRAP), WRAP) if wrap else (len(self.modes), len(columns))
        figure, axes = self.canvas.grid(rows, width, height=2.2)
        for index in range(rows * width):
            axes[index // width][index % width].set_visible(index < len(cells) if wrap else True)
        for index, (mode, (cluster_name, rate)) in enumerate(cells):
            axis = axes[index // width][index % width] if wrap else axes[self.modes.index(mode)][columns.index(
                (cluster_name, rate))]
            label, color, _ = MODES[mode]
            runs = self.by[cluster_name, rate, mode]
            title = self.load_label(rate) if cluster is not None else cluster_name
            if wrap or self.modes.index(mode) == 0:
                axis.set_title(title)
            if (index % width if wrap else columns.index((cluster_name, rate))) == 0:
                axis.set_ylabel(f"{label}\nQ_P(t), thousand tokens" if not wrap else "Q_P(t), thousand tokens")
            if index >= len(cells) - width:
                axis.set_xlabel("minutes since the run's start")
            if not runs:
                axis.text(0.5, 0.5, "not run", transform=axis.transAxes, ha="center", color=plotting.SECONDARY)
                continue
            run = runs[0]
            minutes = numpy.arange(len(run.queue)) * sample_s / 60
            axis.fill_between(minutes, run.queue / 1e3, color=color, alpha=0.18, linewidth=0)
            axis.plot(minutes, run.queue / 1e3, color=color, linewidth=0.8)
            window = numpy.arange(len(run.window_queue))
            if len(window) > 2:
                trend = numpy.polyval(numpy.polyfit(window, run.window_queue, 1), window)
                axis.plot(run.warmup_s / 60 + window * sample_s / 60, trend / 1e3, color=plotting.INK, linewidth=1.3,
                          dashes=(4, 2))
            axis.axvline(run.warmup_s / 60, color=plotting.SECONDARY, linewidth=1.0, dashes=(6, 4), zorder=1)
            statistics_of = run.result["tokens"]
            axis.text(0.02, 0.97, f"CV {format_value(statistics_of['cv'])}, detrended "
                                  f"{format_value(statistics_of['cv_detrended'])}", transform=axis.transAxes, va="top",
                      fontsize=8, color=plotting.INK, bbox={"facecolor": plotting.SURFACE, "edgecolor": "none",
                                                            "alpha": 0.8, "pad": 1})
            axis.set_ylim(bottom=0)
            axis.set_xlim(0, len(run.queue) * sample_s / 60)
        where = f"cluster {cluster}" if cluster is not None else "each cluster"
        self.save(
            figure, "queue_over_time", f"The prefill pool's queue Q_P(t) over each run, {where} (gray dashes: the measured "
                                       "window opens; black dashes: Q_P's linear trend over the window)",
            question="What does the prefill queue look like over a run: bursts around a level, or a drift that does not "
                     "end within the window?",
            x="minutes since the run's start (its warm-up, then the measured window, which ends at the right edge)",
            y="Q_P(t), the tokens that have reached the prefill pool and are not computed yet (thousands; requests waiting "
              f"for their decode server's KV included), every {sample_s * 1e3:g} ms; in each panel its CV over the window "
              "and its CV around the dashed trend",
            sample=f"one run per panel, its whole run (warm-up and window), of seed {min(run.seed for run in self.runs)}"
                   " (the lowest); a row per replay mode, " + ("a column per load" if cluster else "a column per cluster")
                   + "; each panel its own y scale",
            reading="A queue that rises through the window, with a steep trend line, measures the drift, not the "
                    "fluctuation: its CV is then a property of the window's length, and only the detrended CV and the "
                    "steady_state figure say whether the cluster held the load. A flat trend with spikes is the "
                    "fluctuation H4 is about.",
            handles=[*self.mode_handles(marker=""),
                     self.plt.Line2D([], [], color=plotting.INK, linewidth=1.3, dashes=(4, 2),
                                     label="linear trend over the window (fitted)")])

    # ------------------------------------------------------------------------------------------- 2. H4's test

    def cv_vs_load(self) -> None:
        if "closed" not in self.modes or "poisson" not in self.modes:
            return self.canvas.skip("cv_vs_load", "H4's test needs the closed loop and the Poisson control at the same "
                                                  f"load; the campaign has {', '.join(self.modes)}")
        groups, within = self.groups(), self.analysis["falsified_within"]
        figure, axes = self.metric_grid(2, groups, height=2.8)
        top, overloaded = 0.0, False
        for column, group in enumerate(groups):
            axis = axes[0][column]
            self.plot_modes(axis, group, lambda run: run.result["tokens"]["cv"])
            axis.set_ylim(bottom=0)
            axis.set_ylabel("CV of Q_P(t), tokens")
            axis.set_title(group.title)
            self.load_axis(axis, group, label=False)
            ratio_axis = axes[1][column]
            ratio_axis.axhspan(1 - within, 1 + within, color=plotting.GRID, alpha=0.7, linewidth=0, zorder=0)
            ratio_axis.axhline(1, color=plotting.SECONDARY, linewidth=1.0, zorder=1)
            series = [("poisson", "cv", True, -1), ("poisson", "cv_detrended", False, 0), ("open", "cv", True, 1)]
            for denominator, key, filled, slot in series:
                color = MODES["closed" if denominator == "poisson" else "open"][1]
                points = []
                for x, _, cluster, rate in group.points:
                    pairs, ratios, past = self.pairs(cluster, rate, denominator), [], []
                    for closed, other in pairs:
                        if closed.result["tokens"][key] and other.result["tokens"][key]:
                            (past if metrics.past_capacity(other.result["load"]) else ratios).append(
                                closed.result["tokens"][key] / other.result["tokens"][key])
                    if past and filled:
                        overloaded, top = True, max(top, *past)
                        ratio_axis.plot([self.dodge(group, x, slot)] * len(past), past, color=color, marker="x",
                                        markersize=7, markeredgewidth=1.6, linewidth=0, zorder=3)
                    if not ratios:
                        continue
                    mean = math.exp(statistics.fmean(math.log(ratio) for ratio in ratios))
                    points.append((self.dodge(group, x, slot), mean))
                    top = max(top, *ratios)
                    if len(ratios) > 1 and filled:
                        ratio_axis.plot([self.dodge(group, x, slot)] * len(ratios), ratios, **SEED_MARK, color=color,
                                        marker="D" if denominator == "open" else "o")
                    if (denominator, key) == ("poisson", "cv"):
                        spread = chance_range([closed.result["noise"] for closed, other in pairs
                                               if not metrics.past_capacity(other.result["load"])])
                        if spread is not None:
                            low, high = math.exp(-2 * spread), math.exp(2 * spread)
                            ratio_axis.errorbar([self.dodge(group, x, 2.2)], [1], yerr=[[1 - low], [high - 1]],
                                                fmt="none", ecolor=plotting.SECONDARY, elinewidth=1.6, capsize=4,
                                                zorder=2)
                            top = max(top, high)
                if points:
                    ratio_axis.plot(*zip(*points), **self.canvas.style(
                        color, "D" if denominator == "open" else "o", filled=filled,
                        linewidth=0 if group.categorical else (2 if filled else 1.2)))
            ratio_axis.set_ylabel("closed loop's CV over the other's")
            self.load_axis(ratio_axis, group)
        for column in range(len(groups)):
            axes[1][column].set_ylim(0, max(1.6, top * 1.1))
        handles = [*self.mode_handles(),
                   self.canvas.handle("closed / Poisson", MODES["closed"][1]),
                   self.canvas.handle("the same, around trends", MODES["closed"][1], filled=False, linewidth=1.2),
                   *([self.canvas.handle("closed / open", MODES["open"][1], marker="D")] if "open" in self.modes
                     else []),
                   self.plt.Line2D([], [], color=plotting.SECONDARY, marker="$\\mathrm{I}$", markersize=10, linewidth=0,
                                   label="chance, 2 sd (modelled)"),
                   self.canvas.patch(f"within {within:.0%}: falsified", plotting.GRID),
                   *([self.canvas.handle("control or open past capacity: no verdict", plotting.SECONDARY, marker="x",
                                         linewidth=0, markeredgecolor=plotting.SECONDARY, markeredgewidth=1.6)]
                     if overloaded else [])]
        self.save(
            figure, "cv_vs_load", "H4's test: the prefill queue's CV by replay mode, and the closed loop's over the "
                                  "Poisson control's",
            question="Is H4 true: does the prefill queue vary more under the closed loop than under the Poisson control "
                     "of the same requests (and the open loop), at which loads, and beyond chance?",
            x="load, sessions/s, with its factor of the pilot's knee (with one load: the cluster)",
            y=f"1st row: CV of Q_P(t) in tokens over the measured window (sd / mean, sampled every "
              f"{self.analysis['sample_s'] * 1e3:g} ms); 2nd row: closed loop's CV / the Poisson control's (filled), the "
              "same of the CVs around each queue's linear trend (hollow), and closed / open (diamonds); the shaded band "
              f"is the protocol's {within:.0%}; the gray bar is 1 +- 2 sd of the ratio between two Poisson controls of "
              "the same requests (metrics.control_noise, a queue model, not a measurement). A cross: a ratio whose other "
              "mode was offered more than the pool could compute (load >= 1, steady_state), left out of the marks",
            sample=f"each run's whole measured window; a mark is the mean over {self.seeds_note()} (geometric for the "
                   "ratios; each seed a small pale mark when several), the chance bar that of their mean",
            reading="H4 holds at a load where the filled mark is above the band and above the gray bar; inside the band it "
                    "is falsified there; above the band but within the gray bar one run cannot tell. If the filled mark "
                    "is high and the hollow one near 1, the difference is the closed loop's drift over the window (its "
                    "sessions accumulating), not burstier arrivals: read steady_state. A cross says nothing of H4, above or "
                    "below 1: past capacity the Poisson control and the open loop pile up, while the closed loop slows "
                    "itself down. If the open loop's CV is as high "
                    "as the closed loop's, the trace's own timing, not the feedback, makes the variance.",
            handles=handles)

    def pairs(self, cluster: str, rate: float, other: str) -> list[tuple[Run, Run]]:
        """The closed runs of a cell with the other mode's run of the same seed and campaign."""
        others = {(run.seed, run.campaign): run for run in self.by[cluster, rate, other]}
        return [(run, others[run.seed, run.campaign]) for run in self.by[cluster, rate, "closed"]
                if (run.seed, run.campaign) in others]

    # ------------------------------------------------------------------------------------------- 3. the load held

    def steady_state(self) -> None:
        groups = self.groups()
        figure, axes = self.metric_grid(4, groups, height=2.5)
        quantities = [
            ("prefill pool busy, % of the window", lambda run: run.result["prefill_pool"]["busy"] * 100, 100.0),
            ("offered load, tokens arrived /\ntokens the pool could compute", lambda run: run.result["load"], 1.0),
            ("queue growth, % of the tokens arrived", lambda run: none_or(run.result["growth"], 100), 0.0),
            ("tokens arriving per s,\nsecond half / first half", lambda run: run.result["demand"], 1.0)]
        for row, (label, value, reference) in enumerate(quantities):
            for column, group in enumerate(groups):
                axis = axes[row][column]
                self.plot_modes(axis, group, value)
                axis.axhline(reference, color=plotting.SECONDARY, linewidth=1.0, dashes=(6, 4), zorder=1)
                if row == 0:
                    axis.set_ylim(0, 105)
                elif row in (1, 3):
                    axis.set_ylim(bottom=0)
                axis.set_ylabel(label)
                axis.set_title(group.title if len(groups) > 1 or row == 0 else "")
                self.load_axis(axis, group)
                if self.pilot and self.pilot.get("knee_rate") and self.search and not group.categorical:
                    self.canvas.reference(axis, "knee", x=self.pilot["knee_rate"])
        self.save(
            figure, "steady_state", "Did the cluster hold the load: the prefill pool's busy share and load, the queue's growth "
                                    "over the window, and the demand's",
            question="Did the cluster hold each load, and was the measured window stationary, i.e. is the CV a property of "
                     "the queue's fluctuations or of an overload or a ramp?",
            x="load, sessions/s, with its factor of the pilot's knee (with one load: the cluster)",
            y="1st quantity: the prefill servers' mean share of the window with a forward on the GPU (device timer); 2nd: the "
              "tokens that reached the prefill pool in the window over those its servers would compute in it at their pace "
              "while they have work left; 3rd: Q_P at the window's end less at its start, over the tokens that reached "
              "the pool; 4th: tokens reaching the pool per second in the window's second half over its first half",
            sample=f"each run's whole measured window; mean over {self.seeds_note()}, each seed a small pale mark when "
                   "several",
            reading="A pool that holds the load has an offered load under 1 and its queue growth near 0 (dashed); past its "
                    "capacity (load >= 1) an open stream, the Poisson control too, leaves 1 - 1/load of its tokens behind, a "
                    "closed loop less, as its sessions slow down: cv_vs_load crosses those ratios out. Busy near 100% "
                    "with growth > 0: the prefill pool is the bottleneck; growth > 0 with the pool idle part of the time: "
                    "the requests wait for their decode server's KV (first_token shows it). Arrivals rising from the "
                    "first half to the second (the last quantity above 1) mean the sessions still accumulate: the window is not "
                    "stationary whatever the capacity, and the raw CV counts that ramp."
                    + (" The pilot's knee is marked: past it, look for growth." if self.search else ""),
            handles=self.mode_handles())

    # ------------------------------------------------------------------------------------------- 4. how long a burst lasts

    def cell_grid(self, height: float = 2.4):
        """Panels by cluster (rows) and load (columns), or with one load a row of clusters: (figure, {(cluster, rate):
        axis}); a panel without a run says so."""
        if len(self.rates) == 1:
            figure, axes = self.canvas.grid(1, len(self.clusters), height=height, sharey="row")
            return figure, {(cluster, self.rates[0]): axes[0][index] for index, cluster in enumerate(self.clusters)}
        figure, axes = self.canvas.grid(len(self.clusters), len(self.rates), height=height, sharey="row")
        panels = {(cluster, rate): axes[row][column] for row, cluster in enumerate(self.clusters)
                  for column, rate in enumerate(self.rates)}
        for (cluster, rate), axis in panels.items():
            if not any(self.by[cluster, rate, mode] for mode in self.modes):
                axis.text(0.5, 0.5, "not run", transform=axis.transAxes, ha="center", color=plotting.SECONDARY)
        return figure, panels

    def cell_titles(self, panels: dict, x_label: str, y_label: str) -> None:
        for (cluster, rate), axis in panels.items():
            axis.set_title(cluster if len(self.rates) == 1 else f"{cluster}, {self.load_label(rate)}")
            if len(self.rates) == 1 or rate == self.rates[0]:
                axis.set_ylabel(y_label)
            if len(self.rates) == 1 or cluster == self.clusters[-1]:
                axis.set_xlabel(x_label)

    def queue_autocorrelation(self) -> None:
        sample_s = self.analysis["sample_s"]
        highest = min(60.0, self.measured_s / 4)
        lags = sorted({max(1, round(lag / sample_s)) for lag in numpy.geomspace(sample_s, highest, 28)})
        lags_s = [lag * sample_s for lag in lags]
        figure, panels = self.cell_grid()
        self.cell_titles(panels, "lag, s", "autocorrelation of Q_P(t)")
        for (cluster, rate), axis in panels.items():
            for mode in self.modes:
                runs = self.by[cluster, rate, mode]
                curves = [autocorrelation_curve(run, lags) for run in runs]
                mean = [statistics.fmean(values) if None not in values else None for values in zip(*curves)]
                points = [(lag, value) for lag, value in zip(lags_s, mean) if value is not None]
                if not points:
                    continue
                color = MODES[mode][1]
                axis.plot(*zip(*points), color=color, linewidth=1.8)
                crossing = burst_s(lags_s, mean)
                if crossing is not None:
                    axis.plot([crossing], [1 / math.e], **self.canvas.style(color, MODES[mode][2], linewidth=0))
                axis.text(0.98, 0.95 - 0.1 * self.modes.index(mode), f"{mode}: " + (
                    f"{crossing:.2g} s" if crossing is not None else f"> {lags_s[-1]:.2g} s"), transform=axis.transAxes,
                    ha="right", va="top", color=color, fontsize=8,
                    bbox={"facecolor": plotting.SURFACE, "edgecolor": "none", "alpha": 0.8, "pad": 0.5})
            axis.axhline(1 / math.e, color=plotting.SECONDARY, linewidth=1.0, dashes=(6, 4), zorder=1)
            axis.axhline(0, color=plotting.SECONDARY, linewidth=0.8, zorder=1)
            axis.set_xscale("log")
            axis.set_xlim(sample_s * 0.9, highest * 1.1)
            self.canvas.log_axis(axis.xaxis)
            axis.set_ylim(-0.3, 1.02)
        self.save(
            figure, "queue_autocorrelation", "How long a burst of the prefill queue lasts: the autocorrelation of Q_P(t) "
                                             "around its trend (a mark where it falls below 1/e, dashed)",
            question="How long does a burst of the prefill queue last, hence could a reactive scheme (switching a GPU "
                     "between the pools, autoscaling) follow it?",
            x=f"lag, seconds, log scale, from one sample ({sample_s * 1e3:g} ms) to {highest:g} s",
            y="autocorrelation of Q_P(t) in tokens over the measured window, less its linear trend (so that a drift does "
              "not read as a long burst); the mark and its label: the lag where it first falls below 1/e, the queue's "
              "memory",
            sample=f"each run's whole measured window; mean of the curves over {self.seeds_note()}; a panel per cluster "
                   "and load",
            reading="A queue that forgets within a second or two moves faster than any role switch or new server (tens of "
                    "seconds to minutes): only a static split or a per-request scheme can serve it. A memory of tens of "
                    "seconds is what a reactive scheme could follow. A closed loop with a longer memory than its control "
                    "has its bursts made by the sessions' feedback. Past about a quarter of the window the estimate is "
                    "itself noisy.",
            handles=self.mode_handles(marker=""))

    # ------------------------------------------------------------------------------------------- 5. arrivals

    def widths(self) -> list[float]:
        """The analysis' windows w and a few between them, each fitting MIN_WINDOWS + 1 times in the window."""
        candidates = sorted({*self.analysis["windows_s"], 0.3, 3.0, 30.0})
        return [width for width in candidates if width * (MIN_WINDOWS + 1) <= self.measured_s]

    def arrival_dispersion(self) -> None:
        widths = self.widths()
        if not widths:
            return self.canvas.skip("arrival_dispersion", f"no window w fits {MIN_WINDOWS + 1} times in "
                                                          f"{self.measured_s:g} s")
        figure, panels = self.cell_grid()
        self.cell_titles(panels, "window w, s", "D_rel(w), log scale")
        lowest, highest = math.inf, 0.0
        for (cluster, rate), axis in panels.items():
            reference = self.by[cluster, rate, "closed"] or next(
                (self.by[cluster, rate, mode] for mode in self.modes if self.by[cluster, rate, mode]), [])
            band = control_band(reference, widths, BAND_DRAWS) if reference else {}
            if band:
                known = [width for width in widths if f"{width:g}" in band]
                axis.fill_between(known, [band[f"{w:g}"][0] for w in known], [band[f"{w:g}"][1] for w in known],
                                  color=plotting.GRID, alpha=0.9, linewidth=0, zorder=0)
                lowest = min(lowest, *(band[f"{w:g}"][0] for w in known))
            for mode in self.modes:
                runs = self.by[cluster, rate, mode]
                curves = [[run.result["dispersion_figure"][f"{w:g}"] for w in widths] for run in runs]
                values = [statistics.fmean(column) if None not in column else None for column in zip(*curves)]
                points = [(width, value) for width, value in zip(widths, values) if value]
                if points:
                    axis.plot(*zip(*points), **self.canvas.style(MODES[mode][1], MODES[mode][2], markersize=5.5))
                    lowest, highest = min(lowest, *(v for _, v in points)), max(highest, *(v for _, v in points))
                if mode == "closed":
                    curves = [[run.result["dispersion_detrended"][f"{w:g}"] for w in widths] for run in runs]
                    values = [statistics.fmean(column) if None not in column else None for column in zip(*curves)]
                    points = [(width, value) for width, value in zip(widths, values) if value]
                    if points:
                        axis.plot(*zip(*points), **self.canvas.style(MODES[mode][1], "o", filled=False, linewidth=1.0,
                                                                     markersize=5.5, dashes=(3, 2)))
                        lowest = min(lowest, *(v for _, v in points))
            axis.axhline(1, color=plotting.SECONDARY, linewidth=1.0, dashes=(6, 4), zorder=1)
            axis.set_xscale("log")
            axis.set_yscale("log")
        for axis in panels.values():
            if highest > 0:
                axis.set_ylim(min(0.8, lowest / 1.2), max(2.0, highest * 1.3))
            self.canvas.log_axis(axis.xaxis)
            self.canvas.log_axis(axis.yaxis)
        handles = [*self.mode_handles(markersize=5.5),
                   self.canvas.handle("closed loop around its trend", MODES["closed"][1], filled=False, linewidth=1.0,
                                      markersize=5.5, dashes=(3, 2)),
                   self.canvas.patch("control's chance, 5-95% (redrawn)", plotting.GRID)]
        self.save(
            figure, "arrival_dispersion", "How clustered the prefill tokens' arrivals are: D(w) over that of independent "
                                          "arrivals of the same sizes (1, dashed)",
            question="Are the prefill tokens' arrivals clustered, at which time scale, and does the closed loop's "
                     "feedback cluster them more than the open loop's recorded times or the control?",
            x="window length w, seconds, log scale (the analysis' 1, 10, 60 s and points between them, each fitting at "
              f"least {MIN_WINDOWS + 1} times in the window)",
            y="D_rel(w) = D(w) / (E[X^2] / E[X]), log scale: D(w) = Var N(w) / E N(w), N(w) the tokens to compute "
              "arriving at the prefill pool in a window of w sliding by min(w, 1 s); E[X^2] / E[X] of the requests' "
              "sizes, what independent arrivals give at every w. Hollow dashed: the closed loop's N(w) around its "
              "linear trend over the window. Gray band: the closed run's requests of the window in their order at sorted "
              f"uniform times in it, as the control draws them, 5th to 95th percentile of {BAND_DRAWS} draws (modelled)",
            sample=f"each run's measured window: every request reaching the pool in it; mean over {self.seeds_note()}; a "
                   "panel per cluster and load",
            reading="1 is independent arrivals of independent sizes. The gray band is what the control gives by chance "
                    "(its own line should lie in it); it rises above 1 where the requests' order carries a trend in their "
                    "sizes (later turns, larger contexts evicted). A closed line above the band is clustered beyond "
                    "chance at that w, and the w where it leaves the band is the bursts' time scale; below 1, the loop "
                    "spaces its requests (a saturated closed loop admits one turn as another ends). A closed line above "
                    "the open one: the feedback clusters; both above: the trace's sessions do. Where the solid closed "
                    "line rises with w and the hollow one does not, the excess is the window's ramp, not clustering. At "
                    "the largest w few disjoint windows fit: read it over loads.",
            handles=handles)

    # ------------------------------------------------------------------------------------------- 6. a static split

    def split_misfit(self) -> None:
        widths = [width for width in self.analysis["windows_s"] if width * MIN_WINDOWS <= self.measured_s
                  and any(run.result["ratio"].get(f"{width:g}") for run in self.runs)]
        if not widths:
            return self.canvas.skip("split_misfit", "no r*(w): the unit costs need prefill and decode tokens in the logs, "
                                                    f"and a window w fitting {MIN_WINDOWS} times")
        reference = self.reference_cluster()
        group = self.groups()[0] if len(self.rates) == 1 else next(g for g in self.groups() if g.title == reference)
        figure, axes = self.canvas.grid(2, len(widths), height=2.7, sharey="row")
        shares = defaultdict(list)
        for cluster, share in self.shares.items():
            shares[round(share, 3)].append(cluster)
        tolerance = self.analysis["ratio_tolerance"]
        for column, width in enumerate(widths):
            key = f"{width:g}"
            axis, miss_axis = axes[0][column], axes[1][column]
            for share, names in sorted(shares.items()):
                axis.axhline(share, color=plotting.SECONDARY, linewidth=1.0, dashes=(6, 4), zorder=1)
                if column == len(widths) - 1:   # named beyond the last panel's right edge
                    axis.annotate("\n".join(names), (1, share), xycoords=("axes fraction", "data"), xytext=(4, 0),
                                  textcoords="offset points", ha="left", va="center", color=plotting.SECONDARY,
                                  fontsize=7.5)
            for slot, mode in zip((-1, 0, 1), self.modes):
                _, color, marker = MODES[mode]
                for x, _, cluster, rate in group.points:
                    entries = [run.result["ratio"][key] for run in self.by[cluster, rate, mode]
                               if run.result["ratio"].get(key)]
                    if not entries:
                        continue
                    at = self.dodge(group, x, slot)
                    low, middle, high = (statistics.fmean(entry[name] for entry in entries) for name in ("p10", "p50",
                                                                                                          "p90"))
                    axis.vlines(at, low, high, color=color, linewidth=2.2)
                    axis.plot([at], [middle], **self.canvas.style(color, marker, linewidth=0))
            self.plot_modes(miss_axis, group, lambda run: none_or((run.result["ratio"].get(key) or {}).get("best_miss"),
                                                                  100))
            for slot, mode in zip((-1, 0, 1), self.modes):
                _, color, marker = MODES[mode]
                points = []
                for x, _, cluster, rate in group.points:
                    values = [run.result["ratio"][key]["own_miss"] * 100 for run in self.by[cluster, rate, mode]
                              if run.result["ratio"].get(key)]
                    if values:
                        points.append((self.dodge(group, x, slot), statistics.fmean(values)))
                if points:
                    miss_axis.plot(*zip(*points), **self.canvas.style(color, marker, filled=False, linewidth=0 if
                                                                       group.categorical else 1.2, dashes=(3, 2)))
            axis.set_title(f"windows of {width:g} s")
            axis.set_ylim(0, 1)
            miss_axis.set_ylim(0, 100)
            self.load_axis(axis, group, label=False)
            self.load_axis(miss_axis, group)
        axes[0][0].set_ylabel("r*(w): p10 - p90, median")
        axes[1][0].set_ylabel(f"% of windows missed by > {tolerance:.0%}")
        handles = [*self.mode_handles(), self.canvas.handle("missed by the best static share", plotting.INK),
                   self.canvas.handle(f"missed by {reference}'s own share" if len(self.rates) > 1 else
                                      "missed by each cluster's own share", plotting.INK, filled=False, linewidth=1.2,
                                      dashes=(3, 2))]
        self.save(
            figure, "split_misfit", "Can a fixed split serve the demand: the prefill share of the GPUs each window "
                                    "wants (top, dashed: the clusters' static shares), and the windows a static share "
                                    "misses (bottom)",
            question=f"Can any fixed P:D ratio serve this demand, at time scales of {', '.join(f'{w:g}' for w in widths)} s?",
            x="load, sessions/s, with its factor of the pilot's knee" + (f" ({reference}'s runs)" if len(self.rates) > 1
                                                                         else "; with one load: the cluster"),
            y="top: r*(w) = s_P N(w) / (s_P N(w) + s_D M(w)), the prefill share of the GPUs that matches the demand of a "
              "window of w (N(w) tokens to compute, M(w) tokens to decode, of the requests arriving in it; s_P and s_D, "
              f"GPU seconds per token computed and decoded over the campaign, here {self.costs['prefill_s'] * 1e6:.3g} and "
              f"{self.costs['decode_s'] * 1e6:.3g} GPU us, s_D at its cheapest run), its 10th to 90th "
              f"percentile over the windows (bar) and median (mark); bottom: the share of windows where a static share r "
              f"misses r* by more than {tolerance:.0%} of r*: the best of 0.01..0.99 (filled), the cluster's own (hollow)",
            sample=f"each run's measured window, windows sliding by min(w, 1 s), those with arrivals; mean over "
                   f"{self.seeds_note()}",
            reading="A bar that spans much more than +-25% around its median: no fixed share fits that time scale. The "
                    "best static share's misses are what any fixed split pays; a cluster's own misses beyond them are its "
                    "ratio being wrong on average, which a better fixed ratio fixes. Short windows always vary more "
                    "(fewer requests each): compare the modes at one w.",
            handles=handles)

    # ------------------------------------------------------------------------------------------- 7. the round trip

    def round_trip(self) -> None:
        mode = next((mode for mode in ("closed", "open") if mode in self.modes), None)
        if mode is None or not any(run.result["round_trip"]["n"] for run in self.runs if run.mode == mode):
            return self.canvas.skip("round_trip", "no measured later turn of a closed or open run whose KV was sent")
        groups = self.groups()
        figure, axes = self.metric_grid(3, groups, height=2.5)
        for column, group in enumerate(groups):
            token_axis, sent_axis, time_axis = (axes[row][column] for row in range(3))
            for x, _, cluster, rate in group.points:
                trips = [run.result["round_trip"] for run in self.by[cluster, rate, mode] if run.result["round_trip"]["n"]]
                if not trips:
                    continue
                bar = self.bar(group, x)

                def mean(name: str) -> float | None:
                    values = [trip[name] for trip in trips if trip.get(name) is not None]
                    return statistics.fmean(values) if values else None

                new, previous, recomputed = mean("new"), mean("previous_output"), mean("recomputed")
                evicted = max(0.0, recomputed - previous)
                bottom = 0.0
                for value, color in ((new, BASE), (min(previous, recomputed), EXTRA), (evicted, EVICTED)):
                    token_axis.bar(x, value / 1e3, bar, bottom=bottom, color=color, edgecolor=plotting.SURFACE,
                                   linewidth=1.5)
                    bottom += value / 1e3
                sent_axis.bar(x, mean("sent_gib"), bar, color=EXTRA, edgecolor=plotting.SURFACE, linewidth=1.5)
                if mean("sent_gib_p99") is not None:
                    sent_axis.plot([x], [mean("sent_gib_p99")], **self.canvas.style(
                        plotting.INK, "_", filled=False, markersize=14, linewidth=0, markeredgewidth=1.6))
                for name, filled in (("transfer_ms_p50", True), ("transfer_ms_p99", False)):
                    if mean(name) is not None:
                        time_axis.plot([x], [mean(name)], **self.canvas.style(EXTRA, "o", filled=filled, linewidth=0))
            for row, (axis, label) in enumerate(((token_axis, "tokens computed per later turn,\nthousands"),
                                                 (sent_axis, "KV sent per later turn, GiB\n(bar: mean; dash: p99)"),
                                                 (time_axis, "KV transfer, ms\n(filled: p50; hollow: p99)"))):
                axis.set_ylabel(label)
                axis.set_ylim(bottom=0)
                axis.set_title(group.title if len(groups) > 1 or row == 0 else "")
                self.load_axis(axis, group)
        handles = [self.canvas.patch("new tokens (colocated too)", BASE),
                   self.canvas.patch("previous output, computed again", EXTRA),
                   self.canvas.patch("rest of the context, evicted", EVICTED)]
        self.save(
            figure, "round_trip", "What each later turn pays to disaggregation: the tokens its prefill server computes "
                                  "(stacked), the KV it sends and the time to send it",
            question="What does each later turn of a session pay to disaggregation that colocation does not: tokens "
                     "computed again, bytes sent, time?",
            x="load, sessions/s, with its factor of the pilot's knee (with one load: the cluster)",
            y="1st row: mean tokens computed per later turn, stacked: its P new tokens, the previous turn's output (absent "
              "from the prefill server, which never decoded it), and beyond them the context evicted from its cache; "
              "2nd row: mean GiB of KV sent to the decode server (bar) and p99 (dash), all attention-TP ranks; 3rd row: "
              "transfer time from the prefill's end to the KV's arrival, p50 (filled) and p99 (hollow), ms",
            sample=f"the measured later turns (a session's turn > 0) of the {mode} loop's runs whose KV was sent, "
                   f"each run's whole window; mean over {self.seeds_note()} of each run's means and percentiles",
            reading="Colocated, a later turn computes only its new tokens and sends nothing. The aqua part is what the "
                    "prefill server recomputes because it never held the previous output; a dark part that grows with "
                    "the load is its cache thrashing, which colocation pays too only if its own cache is as small. The "
                    "bytes follow the context (the decode server's cache, if on, keeps part of it); the time, the link "
                    "and its contention.",
            handles=handles)

    # ------------------------------------------------------------------------------------------- 8. the user's side

    def first_token(self) -> None:
        groups = self.groups()
        figure, axes = self.metric_grid(2, groups, height=2.8)
        drawn, top = False, 0.0
        for column, group in enumerate(groups):
            axis, stage_axis = axes[0][column], axes[1][column]
            for key, filled in (("p90", True), ("p50", False)):
                for slot, mode in zip((-1, 0, 1), self.modes):
                    _, color, marker = MODES[mode]
                    points = []
                    for x, _, cluster, rate in group.points:
                        values = [run.result["run"]["metrics"]["ttft_p90_s" if key == "p90" else "ttft_s"]
                                  for run in self.by[cluster, rate, mode]]
                        values = [value if key == "p90" else (value or {}).get("p50") for value in values]
                        values = [value for value in values if value]
                        if values:
                            points.append((self.dodge(group, x, slot), statistics.fmean(values)))
                    if points:
                        axis.plot(*zip(*points), **self.canvas.style(color, marker, filled=filled, linewidth=0 if
                                                                     group.categorical else (2 if filled else 1.2)))
                        top = max(top, *(value for _, value in points))
                        drawn = True
            axis.set_yscale("log")
            axis.set_ylabel("TTFT, s, log scale")
            axis.set_title(group.title)
            self.load_axis(axis, group, label=False)
            stage_mode = "closed" if "closed" in self.modes else self.modes[0]
            for x, _, cluster, rate in group.points:
                parts = [run.stages for run in self.by[cluster, rate, stage_mode] if run.stages]
                if not parts:
                    continue
                mean = {name: statistics.fmean(part[name] for part in parts) for name in ("kv", "waiting", "rest")}
                total, bottom = sum(max(0.0, value) for value in mean.values()), 0.0
                for name, color in (("kv", KV_WAIT), ("waiting", PREFILL_WAIT), ("rest", BASE)):
                    share = max(0.0, mean[name]) / total * 100 if total else 0.0
                    stage_axis.bar(x, share, self.bar(group, x), bottom=bottom, color=color,
                                   edgecolor=plotting.SURFACE, linewidth=1.5)
                    bottom += share
            stage_axis.set_ylim(0, 100)
            stage_axis.set_ylabel(f"% of the {MODES[stage_mode][0]}'s mean TTFT")
            self.load_axis(stage_axis, group)
        if not drawn:
            self.plt.close(figure)
            return self.canvas.skip("first_token", "no completed measured turn")
        for column in range(len(groups)):
            self.canvas.log_axis(axes[0][column].yaxis)
        handles = [*self.mode_handles(), self.canvas.handle("p90 (filled), p50 (hollow)", plotting.INK),
                   self.canvas.patch("waiting for the decode server's KV", KV_WAIT),
                   self.canvas.patch("waiting for the prefill server", PREFILL_WAIT),
                   self.canvas.patch("computing, sending, first decode step", BASE)]
        self.save(
            figure, "first_token", "Does the queue reach the user: TTFT by replay mode, and where the closed loop's "
                                   "first-token time goes",
            question="Does the prefill queue's variance reach the user's first token, or does the time go elsewhere "
                     "(waiting for the decode server's KV, computing, sending)?",
            x="load, sessions/s, with its factor of the pilot's knee (with one load: the cluster)",
            y="1st row: time to first token of the measured turns, p90 (filled) and p50 (hollow), seconds, log scale; "
              "2nd row: the mean TTFT of the measured requests split by stage (pd_log's stamps): from arrival until the "
              "decode server has allocated the KV, then until the prefill server's first forward, then the rest "
              "(forwards, transfer, first decode step, HTTP), as % of their sum",
            sample=f"1st row: every completed measured turn of each run (run.py's metrics); 2nd row: those whose KV was sent, "
                   f"{'closed' if 'closed' in self.modes else self.modes[0]} loop; mean over {self.seeds_note()}",
            reading="If the closed loop's p90 is above the control's at a load where cv_vs_load says its queue varies "
                    "more, the variance reaches the user; equal TTFTs mean it does not, whatever the CV. A pink share "
                    "that grows with the load: the decode pool's KV, not the prefill queue, holds the requests; a yellow "
                    "one: the prefill queue, H4's subject.",
            handles=handles)

    # ------------------------------------------------------------------------------------------- all of them

    def draw(self) -> None:
        for run in self.runs:
            widths = self.widths()
            run.result["dispersion_figure"] = {f"{w:g}": entry["D_rel"] for w, entry in
                                               zip(widths, metrics.dispersion(run.result["requests"], *run.window,
                                                                              widths).values())}
            run.result["dispersion_detrended"] = dispersion_detrended(run, widths)
        for name in FIGURES:
            if self.search and name not in PILOT_FIGURES:
                self.canvas.skip(name, "a pilot: one mode in short windows, drawn only where it says whether the "
                                       "cluster holds each rate")
                continue
            try:
                getattr(self, name)()
            except Exception as error:   # noqa: BLE001: a figure that fails leaves the others
                traceback.print_exc()
                self.plt.close("all")
                self.canvas.skip(name, f"failed: {type(error).__name__}: {error}")


def format_value(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def none_or(value: float | None, scale: float) -> float | None:
    return None if value is None else value * scale


def campaign_directory(path: Path) -> Path:
    """The directory of a campaign's results; a part_of campaign's (first) is the one it is a part of (small)."""
    if not (path / "plan.json").exists():
        config = e4_plan.read_config()
        if path.name in config["campaigns"]:
            return path.parent / e4_plan.results_name(config, path.name)
    return path


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("campaign_dirs", type=Path, nargs="+", help="one campaign, or several read as one")
    parser.add_argument("--out", type=Path, help="in place of <first campaign>/figures")
    arguments = parser.parse_args(argv)
    campaign_dirs = [campaign_directory(path.resolve()) for path in arguments.campaign_dirs]
    missing = [str(path) for path in campaign_dirs if not (path / "plan.json").exists()]
    if missing:
        sys.exit(f"no plan.json in {', '.join(missing)}: not an E4 campaign's results")
    plans = [json.loads((path / "plan.json").read_text()) for path in campaign_dirs]
    canvas = plotting.Canvas(arguments.out or campaign_dirs[0] / "figures", "")
    pilot = plans[0].get("pilot") or e4_plan.read_pilot(campaign_dirs[0] / e4_plan.PILOT_FILE)
    runs, costs = load_runs(campaign_dirs, plans[0]["analysis"])
    canvas.heading = (f"E4 {' + '.join(path.name for path in campaign_dirs)}: {len(runs)} runs"
                      + (f"; the pilot's knee {pilot['knee_rate']:.3g} sessions/s" if (pilot or {}).get("knee_rate")
                         else ""))
    if runs:
        Figures(runs, costs, plans, pilot, canvas).draw()
    else:
        canvas.skip("every figure", "no measured run has finished")
    canvas.write_index()


if __name__ == "__main__":
    main(sys.argv[1:])
