"""What the experiments' figures share (e1, e1b, e2, e4 figures.py): E3's look, the files, and figures.md, the index that
says for each figure what it answers, its axes and its sample. Needs matplotlib.

Colors: at most three categories in a panel, BLUE, ORANGE, AQUA in this order, told apart by every reader (with a marker or
a line end each, never by the color alone), GRAY for a reference. Ordered values (a context, a chunk size, a load) take
ramp(n), one hue, light to dark. Four or five parts of a stacked bar take PARTS in order, neighbors told apart. A color
means the same thing in every figure of an experiment.
Text is plain ASCII: "x" for times, words or T_dec, S_gap for symbols.
"""
import math
import sys
import textwrap
from pathlib import Path

INK, SECONDARY, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", SECONDARY
PARTS = (BLUE, ORANGE, AQUA, "#f2a600", "#ee7fac")
RAMP = ("#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e")
INDEX = "figures.md"


def ramp(count: int) -> list[str]:
    """count steps of one hue, light to dark, for ordered values (up to 6 are told apart side by side)."""
    if count == 1:
        return [RAMP[4]]
    return [RAMP[round(index * (len(RAMP) - 1) / (count - 1))] for index in range(count)]


def tokens(value: float) -> str:
    """A token count as the configs speak of it: 0, 64, 512, 2,000, 16K (1,024 each)."""
    return f"{value / 1024:g}K" if value >= 1024 and value % 1024 == 0 else f"{value:,g}"


class Canvas:
    """A campaign's figures: one directory of PNGs and its index."""

    def __init__(self, out: Path, heading: str):
        try:
            import matplotlib
        except ModuleNotFoundError:
            sys.exit(f"matplotlib is not installed: uv pip install --python {sys.executable} matplotlib")
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import ticker
        plt.rcParams.update({
            "font.size": 9, "axes.titlesize": 9, "axes.titlelocation": "left", "text.color": INK,
            "axes.labelcolor": SECONDARY, "axes.edgecolor": GRID, "axes.linewidth": 1.0, "xtick.color": SECONDARY,
            "ytick.color": SECONDARY, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
            "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round"})
        self.plt, self.ticker, self.out, self.heading = plt, ticker, out, heading
        self.entries, self.skips = [], []

    def grid(self, rows: int, columns: int, width: float = 3.4, height: float = 2.6, **options):
        """(figure, axes[row][column]), width x height inches a panel."""
        return self.plt.subplots(rows, columns, figsize=(max(width * columns, 6.4), height * rows + 1.0), squeeze=False,
                                 constrained_layout=True, **options)

    @staticmethod
    def style(color: str, marker: str = "o", filled: bool = True, **options) -> dict:
        """A series' line and marker; hollow if not filled. linewidth=0 for points alone, marker="" for a line alone."""
        return {"color": color, "marker": marker, "markerfacecolor": color if filled else SURFACE,
                "markeredgecolor": SURFACE if filled else color, "markeredgewidth": 1.2 if filled else 1.6,
                "markersize": 7.5, "linewidth": 2, **options}

    @staticmethod
    def reference(axis, label: str = "", x: float | None = None, y: float | None = None) -> None:
        """A dashed gray line at x or y, a target or a threshold, named inside the panel at its end."""
        line = {"color": SECONDARY, "linewidth": 1.2, "dashes": (6, 4), "zorder": 1}
        if y is not None:
            axis.axhline(y, **line)
            axis.annotate(label, (1, y), xycoords=("axes fraction", "data"), xytext=(-2, 2), textcoords="offset points",
                          ha="right", va="bottom", color=SECONDARY, fontsize=8)
        if x is not None:
            axis.axvline(x, **line)
            axis.annotate(label, (x, 1), xycoords=("data", "axes fraction"), xytext=(3, -2), textcoords="offset points",
                          ha="left", va="top", color=SECONDARY, fontsize=8)

    def handle(self, label: str, color: str, **options):
        """A legend entry in a series' style."""
        return self.plt.Line2D([], [], label=label, **self.style(color, **options))

    def patch(self, label: str, color: str):
        """A legend entry of a bar's part."""
        return self.plt.Rectangle((0, 0), 1, 1, color=color, label=label)

    def log_axis(self, axis) -> None:
        """A matplotlib axis (x or y) already in log scale: evenly spaced labels over a factor 5, 1, 2 and 5 of each decade
        over 100, else each decade."""
        low, high = axis.get_view_interval()   # every panel's, where they share the axis
        ratio = high / low if low > 0 else math.inf
        axis.set_major_locator(self.ticker.MaxNLocator(4) if ratio < 5 else
                               self.ticker.LogLocator(subs=(1, 2, 5) if ratio < 100 else (1,)))
        axis.set_minor_locator(self.ticker.NullLocator())
        axis.set_major_formatter(lambda value, _: f"{value / 1000:g}K" if value >= 10_000 else f"{value:g}"
                                 if value < 1000 else f"{value:,.0f}")

    def save(self, figure, name: str, title: str, *, question: str, x: str, y: str, sample: str, reading: str = "",
             handles: list | None = None) -> None:
        """Title, legend and <name>.png, and its entry in the index: the question it answers, what x and y are (the metric,
        its unit), the sample behind each mark, and how to read it (what each outcome would mean)."""
        width = figure.get_size_inches()[0]
        figure.suptitle("\n".join([*textwrap.wrap(title, int(width * 12)), *textwrap.wrap(self.heading, int(width * 12))]),
                        x=0.01, ha="left", fontsize=10)
        if handles:   # as many columns as the longest label lets fit in the figure's width
            columns = int(width / (0.55 + 0.072 * max(len(handle.get_label()) for handle in handles)))
            figure.legend(handles=handles, loc="outside lower left", ncols=max(1, min(len(handles), columns)),
                          labelcolor=INK)
        self.out.mkdir(parents=True, exist_ok=True)
        figure.savefig(self.out / f"{name}.png", dpi=150)
        self.plt.close(figure)
        self.entries.append({"name": name, "title": title, "question": question, "x": x, "y": y, "reading": reading,
                             "sample": sample})
        print(f"wrote {self.out / name}.png", flush=True)

    def skip(self, name: str, why: str) -> None:
        self.skips.append((name, why))
        print(f"{name}: not drawn, {why}", flush=True)

    def write_index(self) -> None:
        """figures.md: every figure drawn, in order, and those not drawn with the reason."""
        lines = [f"# {self.heading}", ""]
        for entry in self.entries:
            lines += [f"## {entry['name']}.png", "", entry["title"], "", f"- Answers: {entry['question']}",
                      f"- x: {entry['x']}", f"- y: {entry['y']}", *([f"- Reading: {entry['reading']}"]
                                                                  if entry["reading"] else []),
                      f"- Sample: {entry['sample']}", ""]
        if self.skips:
            lines += ["## Not drawn", "", *(f"- {name}: {why}" for name, why in self.skips), ""]
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / INDEX).write_text("\n".join(lines))
        print(f"wrote {self.out / INDEX}", flush=True)
