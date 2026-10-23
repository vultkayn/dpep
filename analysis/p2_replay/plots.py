"""P2's replay plots (PLAN §6.3, C3): latency distributions, percentiles and the policies' ranking, iteration times,
ceilings, and the laws on the replays' traced forwards, each real replay next to its simulated twins.

Every plot states its sample: "whole run" and the count of requests, gaps or iterations where it takes every one of
them; "sampled" and the traced forwards out of the run's steps, in how many windows, where it takes the real replay's
sampled windows only (replay_forwards.png); the probe's completions for the measured ceilings.

Run after twins.py, from the repository root, with numpy, matplotlib and pyyaml:
  PYTHONPATH=. python analysis/p2_replay/plots.py <work dir>
Reads twins.json next to this file, configs/replay.yaml (the ceiling probe), <work dir>/distributions/ and the real
replays' traces in <work dir>/traces/; writes the PNGs next to this file.
"""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy  # noqa: E402
import yaml  # noqa: E402

OUT = Path(__file__).resolve().parent
CEILING_PROBE = yaml.safe_load((OUT.parents[1] / "configs" / "replay.yaml").read_text())["ceiling_probe"]
POLICY_NAMES = {"baseline": "baseline (SGLang default)", "prefill_delayer": "PrefillDelayer", "sarathi": "Sarathi (512 per rank)"}

# The reference palette (dataviz skill), slots in fixed order; the real run in primary ink.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, BAND = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#f0efec"
RUNS = {"real": dict(color=INK, marker="o", label="real replay"),
        "wave": dict(color=BLUE, marker="D", label="simulated, wave law"),
        "pairs": dict(color=ORANGE, marker="s", label="simulated, pairs law (pod's fit)"),
        "wave-total-tokens": dict(color=AQUA, marker="^", label="simulated, wave law, simulator's total_tokens")}
TWIN_LAWS = ("wave", "pairs")

plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 10.5, "axes.titlelocation": "left",
                     "legend.frameon": False, "legend.fontsize": 8.5, "figure.dpi": 150, "savefig.dpi": 150})


def plain_log_ticks(axis, ticks: list[float]) -> None:
    """Major ticks at the given values on a log axis, plainly labelled, no minor ones."""
    axis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value, _: f"{value:g}"))
    axis.set_minor_locator(matplotlib.ticker.NullLocator())


def run_legend(fig, labels: tuple[str, ...], with_markers: bool = False) -> None:
    handles = [plt.Line2D([], [], color=RUNS[label]["color"], lw=0 if with_markers else 1.8,
                          marker=RUNS[label]["marker"] if with_markers else None, markersize=7, label=RUNS[label]["label"])
               for label in labels]
    fig.legend(handles=handles, loc="outside lower center", ncols=len(labels))


def whole_run(by_label: dict, metric: str, labels: tuple[str, ...], what: str) -> str:
    """The sample of a distribution taking every request or gap of each run: its count, per run when they differ."""
    counts = {label: len(by_label[f"{label}.{metric}"]) for label in labels}
    if len(set(counts.values())) == 1:
        return f"whole run: {next(iter(counts.values())):,} {what} per run"
    return f"whole run, {what}: " + ", ".join(f"{label} {count:,}" for label, count in counts.items())


def real_sample(work_dir: Path, policy: str) -> tuple[int, int]:
    """The real replay's steps and its sampled windows (runs of consecutive traced steps), from its trace."""
    traced = json.loads(gzip.decompress((work_dir / "traces" / f"{policy.replace('_', '')}_real.json.gz").read_bytes())
                        )["steps"]["traced"]
    return len(traced), sum(1 for index, step in enumerate(traced) if step and (index == 0 or not traced[index - 1]))


def save(fig, name: str) -> None:
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def latency_plot(summary: dict, distributions: dict) -> None:
    """9. TTFT and TPOT CDFs, and the TBT gaps' survival function, per policy: real against the twins."""
    rows = (("ttft", "TTFT (ms)", "cumulative share of requests"), ("tpot", "TPOT (ms per token)", "cumulative share of requests"),
            ("tbt", "gap between tokens (ms)", "share of gaps longer"))
    fig, axes = plt.subplots(3, 3, figsize=(12.5, 9.2), sharex="row", sharey="row", layout="constrained")
    for column, (policy, by_label) in enumerate(distributions.items()):
        for row, (metric, xlabel, ylabel) in enumerate(rows):
            ax = axes[row, column]
            for label in ("pairs", "wave", "real"):
                values = numpy.sort(by_label[f"{label}.{metric}"])
                share = numpy.arange(1, len(values) + 1) / len(values)
                if metric == "tbt":
                    keep = numpy.unique(numpy.geomspace(1, len(values), 3000).astype(int)) - 1   # thinned, the tail kept
                    ax.plot(values[keep], 1 - share[keep] + 1 / len(values), color=RUNS[label]["color"],
                            lw=2.2 if label == "real" else 1.6, zorder=3 if label == "real" else 2)
                else:
                    ax.step(values, share, where="post", color=RUNS[label]["color"], lw=2.2 if label == "real" else 1.6,
                            zorder=3 if label == "real" else 2)
            ax.set_xscale("log")
            if metric == "tbt":
                ax.set_yscale("log")
                ax.set_ylim(1e-5, 1.2)
                plain_log_ticks(ax.xaxis, [10, 100, 1000])
            elif metric == "ttft":
                plain_log_ticks(ax.xaxis, [100, 1000, 10000])
            else:
                plain_log_ticks(ax.xaxis, [30, 50, 100, 200])
            if row == 0:
                ax.set_title(POLICY_NAMES[policy])
            ax.text(0.02, 0.03 if metric == "tbt" else 0.97, whole_run(by_label, metric, ("real", "wave", "pairs"),
                                                                        "gaps" if metric == "tbt" else "requests"),
                    transform=ax.transAxes, va="bottom" if metric == "tbt" else "top", fontsize=8, color=INK2)
            ax.set_xlabel(xlabel)
            if column == 0:
                ax.set_ylabel(ylabel)
    stalls = [stall for entry in summary["policies"].values() for stall in entry["export_stalls_ms"]]
    fig.suptitle("Latencies of the 240 measured requests (whole run), P2 at 0.307 req/s (85 % of the lowest measured "
                 "ceiling)\n"
                 f"Real replays only: {len(stalls) // len(summary['policies'])} trace exports of the sampled windows each, "
                 f"{min(stalls) / 1000:.1f}-{max(stalls) / 1000:.1f} s, stall every request in flight",
                 x=0.01, ha="left", fontsize=10)
    run_legend(fig, ("real", "wave", "pairs"))
    save(fig, "latency_distributions.png")


def ranking(values: dict[str, float]) -> tuple[str, ...]:
    return tuple(sorted(values, key=values.get))


def percentile_plot(summary: dict) -> None:
    """10. p50, p90, p99 of TTFT, TBT, TPOT and E2E per policy, real against the twins, and whether each twin ranks
    the policies as the real system does."""
    metrics = (("ttft", "TTFT"), ("tbt", "TBT"), ("tpot", "TPOT"), ("e2e", "E2E"))
    policies = list(summary["policies"])
    labels = ("real", "wave", "pairs", "wave-total-tokens")
    fig, axes = plt.subplots(len(metrics), 3, figsize=(12.5, 9.6), layout="constrained")
    for row, (metric, name) in enumerate(metrics):
        for column, quantile in enumerate((50, 90, 99)):
            ax = axes[row, column]
            key = f"{metric}_p{quantile}"
            values = {label: {policy: summary["policies"][policy]["metrics"][label][key] for policy in policies}
                      for label in labels}
            for y, policy in enumerate(policies):
                for offset, label in zip((0.0, -0.12, 0.12, 0.24), labels):
                    style = RUNS[label]
                    ax.scatter(values[label][policy], y + offset, s=48 if label == "real" else 34, marker=style["marker"],
                               color=style["color"], edgecolors="white", linewidths=0.9, zorder=4 if label == "real" else 3)
            real_order = ranking(values["real"])
            verdict = "  ".join(f"{label}: {'same' if ranking(values[label]) == real_order else 'differs'}"
                                for label in ("wave", "pairs"))
            ax.set_title(f"{name} p{quantile}   ranking — {verdict}", fontsize=9)
            ax.set_yticks(range(len(policies)), [POLICY_NAMES[policy].split(" (")[0] for policy in policies] if column == 0
                          else [""] * len(policies))
            ax.set_ylim(len(policies) - 0.5, -0.5)
            ax.grid(axis="y", visible=False)
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value, _: f"{value:g}"))
            if row == len(metrics) - 1:
                ax.set_xlabel("ms")
    measured = {entry["metrics"][label]["measured"] for entry in summary["policies"].values() for label in labels}
    fig.suptitle("Percentiles per policy (ms); ranking: whether the twin orders the three policies as the real replay\n"
                 "Whole run: " + (f"the {measured.pop()} measured requests of each run" if len(measured) == 1 else
                                  "every measured request of each run"), x=0.01, ha="left", fontsize=10.5)
    run_legend(fig, labels, with_markers=True)
    save(fig, "latency_percentiles.png")


def step_plot(summary: dict, distributions: dict) -> None:
    """11. The iteration (step) times between the first and last measured arrival: survival, real against the twins."""
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), sharey=True, layout="constrained")
    for ax, (policy, by_label) in zip(axes, distributions.items()):
        for label in ("pairs", "wave", "real"):
            values = numpy.sort(by_label[f"{label}.step"])
            share = 1 - numpy.arange(len(values)) / len(values)
            mean = summary["policies"][policy]["metrics"][label]["iteration_mean"]
            ax.step(values, share, where="pre", color=RUNS[label]["color"], lw=2.2 if label == "real" else 1.6,
                    zorder=3 if label == "real" else 2, label=f"{RUNS[label]['label'].split(',')[0]}"
                    f"{', ' + label + ' law' if label != 'real' else ''}: mean {mean:.1f} ms, n = {len(values)}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        plain_log_ticks(ax.xaxis, [10, 20, 50, 100, 200, 500, 1000, 2000])
        ax.set_ylim(1e-4, 1.2)
        ax.set_title(POLICY_NAMES[policy])
        ax.set_xlabel("iteration time (ms)")
        ax.legend(loc="lower left", fontsize=7.5)
    axes[0].set_ylabel("share of iterations longer")
    stalls = [stall for entry in summary["policies"].values() for stall in entry["export_stalls_ms"]]
    fig.suptitle("Iteration times, whole run: every iteration between the first and last measured arrival, n per run "
                 "(real: step time, result to result).\nReal replays only: "
                 f"{len(stalls) // len(summary['policies'])} steps of {min(stalls) / 1000:.1f}-{max(stalls) / 1000:.1f} s "
                 "each are the sampled windows' trace exports", x=0.01, ha="left", fontsize=10)
    save(fig, "iteration_times.png")


def ceiling_plot(summary: dict) -> None:
    """12. Each policy's ceiling: measured with its 90 % interval, simulated by both laws, and the replay rates."""
    policies = list(summary["policies"])
    fig, ax = plt.subplots(figsize=(8.4, 3.6), layout="constrained")
    for name, rate in summary["rates_per_ms"].items():
        ax.axvline(rate * 1000, color=INK2 if name == "high" else MUTED, lw=1.0)
        ax.text(rate * 1000, -0.62, f" {name} rate {rate * 1000:.3f}" + (" (replayed)" if name == "high" else ""),
                fontsize=8, color=INK2, va="bottom")
    for y, policy in enumerate(policies):
        ceiling = summary["policies"][policy]["ceiling_per_ms"]
        ax.plot([ceiling["lower"] * 1000, ceiling["upper"] * 1000], [y, y], color=INK, lw=1.4, zorder=2)
        completions = round(ceiling["measured"] * 1000 * CEILING_PROBE["window_s"])   # the batch rates' mean
        ax.text(ceiling["upper"] * 1000, y, f"  n = {completions} completions", va="center", fontsize=8, color=INK2)
        for key, label, offset in (("measured", "real", 0.0), ("simulated_wave", "wave", -0.18),
                                   ("simulated_pairs_pod", "pairs", 0.18)):
            style = RUNS[label]
            ax.scatter(ceiling[key] * 1000, y + offset, s=52, marker=style["marker"], color=style["color"],
                       edgecolors="white", linewidths=1.0, zorder=4)
    ax.set_yticks(range(len(policies)), [POLICY_NAMES[policy] for policy in policies])
    ax.set_ylim(len(policies) - 0.4, -0.7)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("completions per second")
    ax.set_title("Ceilings: measured by the closed-loop probe (90 % interval), simulated by each law")
    handles = [plt.Line2D([], [], color=INK, marker="o", lw=1.4, markersize=7,
                          label=f"measured, with its 90 % interval: n completions in the probe's "
                                f"{CEILING_PROBE['window_s']} s ({CEILING_PROBE['batch_count']} batches)"),
               *(plt.Line2D([], [], lw=0, marker=RUNS[label]["marker"], color=RUNS[label]["color"], markersize=7,
                            label=text) for label, text in (("wave", "simulated, wave law"),
                                                             ("pairs", "simulated, pairs law (pod, chose the rates)")))]
    fig.legend(handles=handles, loc="outside lower center", ncols=3)
    save(fig, "ceilings.png")


def forwards_plot(summary: dict, work_dir: Path) -> None:
    """13. The laws' step against the measured GPU time on the replays' traced forwards, chunk forwards apart."""
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.6), sharey=True, layout="constrained")
    for ax, (policy, entry) in zip(axes, summary["policies"].items()):
        rows = entry["traced_forwards"]
        steps, windows = real_sample(work_dir, policy)
        ax.axhspan(-10, 10, color=BAND, zorder=0)
        ax.axhline(0, color=INK2, lw=0.8)
        decode = [r for r in rows if not r["chunk"]]
        for tiny in (False, True):
            subset = [r for r in decode if (r["tokens"] <= 8) == tiny]
            ax.scatter([r["gpu_ms"] for r in subset], [(r["predicted_wave_ms"] / r["gpu_ms"] - 1) * 100 for r in subset],
                       s=12, marker="o", color=MUTED, facecolors="white" if tiny else MUTED, linewidths=0.8, zorder=2)
        chunks = [r for r in rows if r["chunk"]]
        notes = []
        for law in TWIN_LAWS:
            errors = numpy.array([r[f"predicted_{law}_ms"] / r["gpu_ms"] - 1 for r in chunks]) * 100
            ax.scatter([r["gpu_ms"] for r in chunks], errors, s=26, marker=RUNS[law]["marker"], color=RUNS[law]["color"],
                       linewidths=0, alpha=0.85, zorder=3)
            notes.append(f"{law}: median {numpy.median(errors):+.0f} %")
        ax.text(0.98, 0.04, f"{len(chunks)} chunk forwards — " + ", ".join(notes), transform=ax.transAxes, ha="right",
                fontsize=8, color=INK2)
        ax.set_xscale("log")
        plain_log_ticks(ax.xaxis, [10, 20, 50, 100, 200, 500, 1000, 2000])
        ax.set_ylim(-60, 60)
        ax.set_title(f"{POLICY_NAMES[policy]}\nsampled: {len(rows)} traced forwards in {windows} windows,\n"
                     f"of the run's {steps:,} steps ({len(rows) / steps:.1%})", fontsize=9.5)
        ax.set_xlabel("measured GPU time (ms)")
    axes[0].set_ylabel("predicted step / GPU time − 1 (%)")
    handles = [plt.Line2D([], [], lw=0, marker="o", color=MUTED, markersize=5, label="decode-only forward (wave law)"),
               plt.Line2D([], [], lw=0, marker="o", color=MUTED, markerfacecolor="white", markersize=5,
                          label="decode-only, Σ ≤ 8 tokens: MoE law above the engine"),
               *(plt.Line2D([], [], lw=0, marker=RUNS[law]["marker"], color=RUNS[law]["color"], markersize=6,
                            label=f"chunk forward, {law} law") for law in TWIN_LAWS)]
    fig.legend(handles=handles, loc="outside lower center", ncols=4)
    fig.suptitle("The laws on the replays' sampled windows (band ±10 %)", x=0.01, ha="left", fontsize=10.5)
    save(fig, "replay_forwards.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("work_dir", type=Path, help="twins.py's work dir (its distributions/)")
    arguments = parser.parse_args()
    summary = json.loads((OUT / "twins.json").read_text())
    distributions = {policy: dict(numpy.load(arguments.work_dir / "distributions" / f"{policy}.npz"))
                     for policy in summary["policies"]}
    latency_plot(summary, distributions)
    percentile_plot(summary)
    step_plot(summary, distributions)
    ceiling_plot(summary)
    forwards_plot(summary, arguments.work_dir)


if __name__ == "__main__":
    main()
