"""E3's figures of a campaign, drawn where its raw results are (the node: nothing larger than a few KB leaves it), from
the turn logs and the step logs. Needs matplotlib. From the repository root (native/e3_figures.sh):
    python3 -m agentic_prefill.e3.figures <results>/e3/<campaign> [--out <directory>]

It writes PNGs to <campaign>/figures/. None uses a latency target: they show the metrics, whatever the objective chosen
afterwards. Measured turns only, the completed ones, except in active_sessions. Panels: a chunk size c per row, a load per
column (or the load on an axis). An arm keeps its color and marker in every figure: separate-none gray; mixed-none blue;
SGLang's delayer orange; ATOM's port aqua, hollow and dashed with its cost balancing (work_aware); sarathi-tcp-slo
yellow, hollow and dashed at its 2 s TTFT objective. The settings of one delayer share its color. The reference is the
campaign's (plan.reference_arm).

- active_sessions: the active sessions over the run; they level off if the engine holds the load;
- prefill_overlap: of the forwards with a prefill, the share where 1..d replicas run one (d: perfect alignment); beside
  each bar, the share of all forwards that have a prefill;
- prefill_forwards: over the load, that share, and the mean number of replicas prefilling together;
- hold_vs_ttft: per delayer and load, the mean TTFT added to the turns that the reference (same c, load, seed) served
  too, against the mean time the delayer held them: on the dashed line, the hold is all the delayer did; below it,
  holding gave some of the time back;
- ttft_vs_gap: the trade-off: TTFT p90 against the p99 of the turns' largest token gaps;
- ttft_by_new_tokens: the median TTFT by a turn's new tokens, bins of at least MIN_BIN_TURNS turns;
- ttft_vs_throughput: TTFT p90 against the output tokens/s, a point per load, joined;
- ttft_distribution, gap_distribution: the share of the turns whose TTFT (largest token gap) exceeds x.
"""
import argparse
import json
import math
import statistics
import sys
import textwrap
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from agentic_prefill.e2.summarize import percentile
from agentic_prefill.e3 import metrics
from agentic_prefill.e3 import plan as e3_plan
from agentic_prefill.e3 import sessions as e3_sessions
from agentic_prefill.e3 import summarize

INK, SECONDARY, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
OVERLAP_RAMP = ("#84b9f3", "#519ced", "#2370cd", "#0e3d7e")   # 1..d replicas, light to dark
# family → (color, marker, filled; hollow markers have dashed lines): blue, orange and aqua are told apart by every
# reader, and so is yellow from blue and aqua (from orange less well: there the marker helps); gray is SGLang's default.
STYLES = {"separate-none": (SECONDARY, "o", True), "mixed-none": ("#257de0", "s", True),
          "sglang": ("#f47230", "^", True), "atom": ("#00b894", "D", True), "work_aware": ("#00b894", "D", False),
          "tcpslo-s5000": ("#f2a600", "v", True), "tcpslo-s2000": ("#f2a600", "v", False)}
OTHER_STYLE = ("#6a4ce2", "v", True)
MIN_BIN_TURNS = 5
SAMPLE_S = 10.0


@dataclass
class RunData:
    """What the figures need of a measured run."""
    arm: str                      # <batching>-<alignment label>, without its chunk size
    family: str                   # STYLES' key
    c: int
    rate: float
    load: str                     # L0.67, H1.3 or the rate
    seed: int
    warmup_s: float
    active: list[int]             # every SAMPLE_S from the run's start to the window's end
    shares: list[float] | None    # of the window's forwards, with 0..d replicas prefilling
    tokens_per_s: float
    turns: dict = field(default_factory=dict)   # (seed, session, turn) → {new, ttft_ms, gap_ms, held_ms}


def family(arm: str, alignment: str) -> str:
    """STYLES' key: an arm without a delayer by its batching, sarathi-tcp-slo's by its objective."""
    return arm if alignment == "none" else arm.split("-", 1)[1] if alignment == "tcp_slo" else alignment


def load_runs(campaign_dir: Path) -> list[RunData]:
    """The campaign's measured runs. The step logs are read an engine at a time: the largest files of the results."""
    plan_data = json.loads((campaign_dir / "plan.json").read_text())
    config = e3_plan.read_config(campaign_dir / "e3.yaml")
    engines = {spec["name"]: spec for spec in plan_data["engines"]}
    by_engine = defaultdict(list)
    for (engine_name, run_name), record in sorted(summarize.latest_runs(campaign_dir).items()):
        by_engine[engine_name, record["engine_dir"]].append((run_name, record))
    sessions = {session.pool_index: session for session in e3_sessions.load_pool(config["workload"])}
    loaded = []
    for (engine_name, engine_dir), records in by_engine.items():
        spec = engines[engine_name]
        steps = summarize.step_rows(engine_dir, spec["attn_dp_size"])
        holds = metrics.prefill_holds(summarize.read_decisions(engine_dir)) if spec["alignment"] != "none" else None
        first_chunk_ns = summarize.first_chunks_ns(steps) if spec["alignment"] == "sglang" else None
        arm = engine_name[len(spec["layout"]) + 1:engine_name.rindex("-c")]
        for run_name, record in records:
            turns = summarize.read_turns(engine_dir / "turns" / f"{run_name}.jsonl.gz")
            mechanism = summarize.mechanism(steps, record, spec["attn_dp_size"], None, None)
            held = metrics.turn_holds_ms(holds, turns, record, first_chunk_ns) if holds else {}
            run = RunData(
                arm=arm, family=family(arm, spec["alignment"]), c=spec["chunk_tokens"], rate=record["rate"],
                load=run_name.rsplit("-s", 1)[0], seed=record["seed"], warmup_s=record["warmup_s"],
                active=metrics.active_sessions(metrics.session_spans(turns, sessions), 0.0,
                                               record["warmup_s"] + record["measured_s"], SAMPLE_S),
                shares=mechanism.get("carrying_share"),
                tokens_per_s=metrics.run_metrics(turns, record, [], record["t_dec_s"])["output_tokens_per_s"])
            for turn in turns:
                if turn["phase"] == "measured" and not metrics.censored(turn):
                    values = metrics.turn_metrics(turn)
                    run.turns[run.seed, turn["session"], turn["turn"]] = {
                        "new": turn["new_tokens"], "ttft_ms": values["ttft_s"] * 1e3,
                        "gap_ms": None if values["gap_max_s"] is None else values["gap_max_s"] * 1e3,
                        "held_ms": held.get(turn["rid"], 0.0)}
            loaded.append(run)
        print(f"read {engine_name}: {len(records)} runs", flush=True)
    return loaded


# ----------------------------------------------------------------------------------------------- the panels


class Figures:
    def __init__(self, runs: list[RunData], title: str, out: Path, reference: str):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import ticker
        plt.rcParams.update({
            "font.size": 9, "axes.titlesize": 9, "axes.titlelocation": "left", "text.color": INK,
            "axes.labelcolor": SECONDARY, "axes.edgecolor": GRID, "axes.linewidth": 1.0, "xtick.color": SECONDARY,
            "ytick.color": SECONDARY, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
            "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round"})
        self.plt, self.ticker, self.runs, self.title, self.out, self.reference = plt, ticker, runs, title, out, reference
        self.chunks = sorted({run.c for run in runs})
        self.rates = sorted({run.rate for run in runs})
        order = list(STYLES)
        self.arms = sorted({(run.family, run.arm) for run in runs}, key=lambda item: (
            order.index(item[0]) if item[0] in order else len(order), summary_order(item[1])))
        self.load_name = {run.rate: run.load for run in runs}
        self.by_key = defaultdict(list)
        for run in runs:
            self.by_key[run.arm, run.c, run.rate].append(run)

    def grid(self, rows: int, columns: int, width: float = 3.4, height: float = 2.6, **options):
        figure, axes = self.plt.subplots(rows, columns, figsize=(max(width * columns, 6.4), height * rows + 1.0),
                                         squeeze=False, constrained_layout=True, **options)
        return figure, axes

    def panel_title(self, c: int, rate: float) -> str:
        name = self.load_name[rate]
        factor = f"\n({name[1:]} x the {'highest' if name[0] == 'H' else 'lowest'} knee)" if name[0] in "LH" else ""
        return f"c = {c}, {rate:.3g} sessions/s{factor}"

    def log_axis(self, axis) -> None:
        """A matplotlib axis (x or y) in log scale: evenly spaced labels over a factor 5, 1, 2 and 5 of each decade over
        100, else each decade."""
        low, high = axis.get_view_interval()   # every panel's, where they share the axis
        ratio = high / low if low > 0 else math.inf
        axis.set_major_locator(self.ticker.MaxNLocator(4) if ratio < 5 else
                               self.ticker.LogLocator(subs=(1, 2, 5) if ratio < 100 else (1,)))
        axis.set_minor_locator(self.ticker.NullLocator())
        axis.set_major_formatter(lambda value, _: f"{value / 1000:g}K" if value >= 10_000 else f"{value:g}"
                                 if value < 1000 else f"{value:,.0f}")

    def style(self, name: str, linewidth: float = 2, **options) -> dict:
        color, marker, filled = STYLES.get(name, OTHER_STYLE)
        return {"color": color, "marker": marker, "markerfacecolor": color if filled else SURFACE,
                "markeredgecolor": SURFACE if filled else color, "markeredgewidth": 1.2 if filled else 1.6,
                "markersize": 8.5, "linewidth": linewidth,
                "linestyle": "none" if not linewidth else "-" if filled else (0, (4, 2)), **options}

    def save(self, figure, name: str, title: str, families: list[str] | None = None, lines: bool = True) -> None:
        """Title, legend (the families shown, if more than one) and the file."""
        width = figure.get_size_inches()[0]
        figure.suptitle("\n".join([*textwrap.wrap(title, int(width * 12)), self.title]), x=0.01, ha="left", fontsize=10)
        if families and len(families) > 1:
            names = {"sglang": "SGLang's delayer", "atom": "ATOM's delayer", "work_aware": "ATOM's, cost balancing",
                     "tcpslo-s5000": "tcp-slo, TTFT 5 s", "tcpslo-s2000": "tcp-slo, TTFT 2 s"}
            handles = [self.plt.Line2D([], [], label=names.get(name_, name_),
                                       **self.style(name_, **({} if lines else {"linewidth": 0})))
                       for name_ in [*(f for f in STYLES if f in families), *(f for f in families if f not in STYLES)]]
            figure.legend(handles=handles, loc="outside lower left", ncols=max(1, int(width / (1.9 if lines else 1.7))),
                          handlelength=3.6 if lines else 2, labelcolor=INK)
        self.out.mkdir(parents=True, exist_ok=True)
        path = self.out / f"{name}.png"
        figure.savefig(path, dpi=150)
        self.plt.close(figure)
        print(f"wrote {path}", flush=True)

    def families(self) -> list[str]:
        return list(dict.fromkeys(name for name, _ in self.arms))

    def members(self, arm: str, c: int, rate: float) -> list[RunData]:
        return self.by_key.get((arm, c, rate), [])

    def values(self, arm: str, c: int, rate: float, key: str) -> list[float]:
        return [turn[key] for run in self.members(arm, c, rate) for turn in run.turns.values() if turn[key] is not None]

    def panels(self, y_label: str, x_label: str, **options):
        """A figure of c per row, load per column, and its panels {(c, rate): axes}."""
        figure, axes = self.grid(len(self.chunks), len(self.rates), **options)
        result = {}
        for row, c in enumerate(self.chunks):
            for column, rate in enumerate(self.rates):
                axis = axes[row][column]
                axis.set_title(self.panel_title(c, rate))
                if row == len(self.chunks) - 1:
                    axis.set_xlabel(x_label)
                if column == 0:
                    axis.set_ylabel(y_label)
                result[c, rate] = axis
        return figure, result

    # ------------------------------------------------------------------------------------------- the figures

    def active_sessions(self) -> None:
        figure, panels = self.panels("active sessions", "minutes since the run's start")
        for (c, rate), axis in panels.items():
            for name, arm in self.arms:
                for run in self.members(arm, c, rate):
                    minutes = [index * SAMPLE_S / 60 for index in range(len(run.active))]
                    axis.plot(minutes, run.active, **self.style(name, marker="", linewidth=2 if name != "separate-none"
                                                                else 2.5))
                    axis.axvline(run.warmup_s / 60, color=SECONDARY, linewidth=1.0, dashes=(6, 4), zorder=1)
            axis.set_ylim(bottom=0)
            axis.yaxis.set_major_locator(self.ticker.MaxNLocator(6, integer=True))
        self.save(figure, "active_sessions", "Active sessions over the run (dashed: the measured window opens)",
                  self.families())

    def prefill_overlap(self) -> None:
        runs = [run for run in self.runs if run.shares and sum(run.shares[1:]) > 0]
        if not runs:
            return skipped("prefill_overlap", "no forward with a prefill in the step logs")
        replicas = len(runs[0].shares) - 1
        ramp = OVERLAP_RAMP[-replicas:] if replicas <= len(OVERLAP_RAMP) else None
        if ramp is None:
            return skipped("prefill_overlap", f"{replicas} replicas, {len(OVERLAP_RAMP)} colors")
        per_chunk = {c: [arm for _, arm in self.arms if any(self.members(arm, c, rate) for rate in self.rates)]
                     for c in self.chunks}
        figure, axes = self.grid(len(self.chunks), len(self.rates), width=3.8,
                                 height=0.9 + 0.3 * max(len(arms) for arms in per_chunk.values()), sharex=True)
        for row, c in enumerate(self.chunks):
            for column, rate in enumerate(self.rates):
                axis = axes[row][column]
                axis.set_title(self.panel_title(c, rate))
                for position, arm in enumerate(per_chunk[c]):
                    shares = [run.shares for run in self.members(arm, c, rate) if run.shares and sum(run.shares[1:]) > 0]
                    if not shares:
                        continue
                    mean = [statistics.fmean(values) for values in zip(*shares)]
                    prefill, left = sum(mean[1:]), 0.0
                    for share, color in zip(mean[1:], ramp):
                        axis.barh(position, share / prefill * 100, left=left, height=0.62, color=color,
                                  edgecolor=SURFACE, linewidth=1.5)
                        left += share / prefill * 100
                    axis.text(102, position, f"{prefill * 100:.3g}%", va="center", color=INK, fontsize=8)
                axis.set_yticks(range(len(per_chunk[c])), per_chunk[c] if column == 0 else [""] * len(per_chunk[c]))
                axis.set_ylim(len(per_chunk[c]) - 0.5, -0.5)
                axis.set_xlim(0, 118)
                axis.set_xticks(range(0, 101, 25))
                axis.grid(axis="y", visible=False)
                if row == len(self.chunks) - 1:
                    axis.set_xlabel("% of the forwards with a prefill")
        handles = [self.plt.Rectangle((0, 0), 1, 1, color=color, label=f"{count} replica{'s' if count > 1 else ''}")
                   for count, color in enumerate(ramp, 1)]
        figure.legend(handles=handles, loc="outside lower left", ncols=replicas, labelcolor=INK)
        self.save(figure, "prefill_overlap", "Replicas prefilling in the same forward (beside a bar: the share of all "
                                             "forwards that have a prefill)")

    def prefill_forwards(self) -> None:
        figure, axes = self.grid(2, len(self.chunks), sharex=True, sharey="row")
        for column, c in enumerate(self.chunks):
            for name, arm in self.arms:
                points = []
                for rate in self.rates:
                    shares = [run.shares for run in self.members(arm, c, rate) if run.shares]
                    if shares:
                        mean = [statistics.fmean(values) for values in zip(*shares)]
                        prefill = sum(mean[1:])
                        points.append((rate, prefill * 100, sum(k * share for k, share in enumerate(mean)) / prefill
                                       if prefill else None))
                for row in (0, 1):
                    known = [(point[0], point[row + 1]) for point in points if point[row + 1] is not None]
                    if known:
                        axes[row][column].plot(*zip(*known), **self.style(name))
            axes[0][column].set_title(f"c = {c}")
            axes[1][column].set_xlabel("sessions/s")
            axes[0][column].set_ylim(bottom=0)
        axes[0][0].set_ylabel("% of forwards with a prefill")
        axes[1][0].set_ylabel("replicas prefilling in them, mean")
        self.save(figure, "prefill_forwards", "Forwards with a prefill, over the load", self.families())

    def hold_vs_ttft(self) -> None:
        figure, panels = self.panels("TTFT added, mean ms", "time held before the first token, mean ms", height=2.9)
        drawn = []
        for (c, rate), axis in panels.items():
            points = [(name, self.paired(arm, c, rate)) for name, arm in self.arms if not name.endswith("-none")]
            points = [(name, point) for name, point in points if point is not None]
            for name, (held, added) in points:
                axis.plot([held], [added], **self.style(name, linewidth=0))
                drawn.append(name)
            if points:
                top = max(max(point) for _, point in points)
                axis.plot([0, max(top, 0)], [0, max(top, 0)], color=SECONDARY, linewidth=1.5, dashes=(6, 4), zorder=1)
                axis.margins(0.14)
            else:
                axis.set(xticks=[], yticks=[])
                axis.text(0.5, 0.5, "no delayer to compare", transform=axis.transAxes, ha="center", color=SECONDARY)
        if not drawn:
            self.plt.close(figure)
            return skipped("hold_vs_ttft", f"no delayer's run with the same load under {self.reference}")
        self.save(figure, "hold_vs_ttft", f"What a delayer's holds cost the first token, over {self.reference} on the "
                                          "same turns (dashed: all of the hold)", list(dict.fromkeys(drawn)), lines=False)

    def paired(self, arm: str, c: int, rate: float) -> tuple[float, float] | None:
        """(mean time held, mean TTFT added) in ms, over the turns that the reference completed too."""
        reference = {key: turn for run in self.members(self.reference, c, rate) for key, turn in run.turns.items()}
        pairs = [(turn["held_ms"], turn["ttft_ms"] - reference[key]["ttft_ms"])
                 for run in self.members(arm, c, rate) for key, turn in run.turns.items() if key in reference]
        return tuple(statistics.fmean(values) for values in zip(*pairs)) if pairs else None

    def ttft_vs_gap(self) -> None:
        figure, panels = self.panels("a turn's largest token gap, p99 ms", "TTFT p90, s", height=2.9)
        for (c, rate), axis in panels.items():
            for name, arm in self.arms:
                ttft, gaps = self.values(arm, c, rate, "ttft_ms"), self.values(arm, c, rate, "gap_ms")
                if not ttft or not gaps:
                    continue
                x, y = percentile(ttft, 90) / 1e3, percentile(gaps, 99)
                axis.plot([x], [y], **self.style(name, linewidth=0))
            axis.margins(0.25)
        self.save(figure, "ttft_vs_gap", "First token against the worst stall (lower left is better; the axes do not "
                                         "start at 0)", self.families(), lines=False)

    def ttft_by_new_tokens(self) -> None:
        figure, panels = self.panels("median TTFT, s", "new tokens of the turn")
        for (c, rate), axis in panels.items():
            for name, arm in self.arms:
                bins = defaultdict(list)
                for run in self.members(arm, c, rate):
                    for turn in run.turns.values():
                        bins[max(6, turn["new"].bit_length())].append(turn)   # <= 63, then powers of 2
                points = [(statistics.median(turn["new"] for turn in members),
                           statistics.median(turn["ttft_ms"] for turn in members) / 1e3)
                          for _, members in sorted(bins.items()) if len(members) >= MIN_BIN_TURNS]
                if points:
                    axis.plot(*zip(*points), **self.style(name, markersize=6.5))
            axis.set_xscale("log")
            self.log_axis(axis.xaxis)
            axis.set_ylim(bottom=0)
        self.save(figure, "ttft_by_new_tokens", "First token by the turn's new tokens", self.families())

    def ttft_vs_throughput(self) -> None:
        figure, axes = self.grid(1, len(self.chunks), width=4.2, height=3.4, sharey=True)
        for column, c in enumerate(self.chunks):
            for name, arm in self.arms:
                points = [(statistics.fmean(run.tokens_per_s for run in self.members(arm, c, rate)),
                           percentile(self.values(arm, c, rate, "ttft_ms"), 90) / 1e3)
                          for rate in self.rates if self.values(arm, c, rate, "ttft_ms")]
                if points:
                    axes[0][column].plot(*zip(*points), **self.style(name))
            axes[0][column].set_title(f"c = {c}")
            axes[0][column].set_xlabel("output tokens/s")
        axes[0][0].set_ylabel("TTFT p90, s")
        axes[0][0].set_yscale("log")
        self.log_axis(axes[0][0].yaxis)
        self.save(figure, "ttft_vs_throughput", "First token against throughput, a point per load", self.families())

    def distribution(self, key: str, name: str, title: str, x_label: str) -> None:
        figure, panels = self.panels("% of turns above", x_label)
        for (c, rate), axis in panels.items():
            for style_name, arm in self.arms:
                values = sorted(value for value in self.values(arm, c, rate, key) if value > 0)
                if values:
                    above = [(len(values) - index) / len(values) * 100 for index in range(len(values))]
                    axis.plot(values, above, **self.style(style_name, marker=""), drawstyle="steps-post")
            axis.set_xscale("log")
            axis.set_yscale("log")
            self.log_axis(axis.xaxis)
            self.log_axis(axis.yaxis)
        self.save(figure, name, title, self.families())

    def draw(self) -> None:
        self.active_sessions()
        self.prefill_overlap()
        if len(self.rates) > 1:
            self.prefill_forwards()
            self.ttft_vs_throughput()
        else:
            skipped("prefill_forwards, ttft_vs_throughput", "one load only")
        self.hold_vs_ttft()
        self.ttft_vs_gap()
        self.ttft_by_new_tokens()
        self.distribution("ttft_ms", "ttft_distribution", "Time to first token: the share of turns above x", "TTFT, ms")
        self.distribution("gap_ms", "gap_distribution", "A turn's largest token gap: the share of turns above x",
                          "largest token gap, ms")


def summary_order(arm: str) -> list:
    """atom-f0.9-t30 before atom-f0.9-t200: the settings by value."""
    parts = []
    for part in arm.split("-"):
        digits = part.lstrip("abcdefghijklmnopqrstuvwxyz_")
        try:
            parts.append((part[:len(part) - len(digits)], float(digits)))
        except ValueError:
            parts.append((part, 0.0))
    return parts


def skipped(name: str, why: str) -> None:
    print(f"{name}: not drawn, {why}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("campaign_dir", type=Path)
    parser.add_argument("--out", type=Path, help="in place of <campaign>/figures")
    arguments = parser.parse_args()
    try:
        import matplotlib  # noqa: F401
    except ModuleNotFoundError:
        sys.exit(f"matplotlib is not installed: uv pip install --python {sys.executable} matplotlib")
    campaign_runs = load_runs(arguments.campaign_dir)
    if not campaign_runs:
        sys.exit(f"no measured run in {arguments.campaign_dir}")
    campaign = arguments.campaign_dir.name
    Figures(campaign_runs, f"E3 {campaign}: {len(campaign_runs)} runs", arguments.out or arguments.campaign_dir / "figures",
            e3_plan.reference_arm(e3_plan.read_config(arguments.campaign_dir / "e3.yaml"), campaign)).draw()
