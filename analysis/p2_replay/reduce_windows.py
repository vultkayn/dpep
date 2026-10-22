"""P2's replay windows reduced again, with the prefill kernels the wave law reads, into a working copy of each
replay's run directory (symlinks to the results, a fresh trace_costs.jsonl). The results directory is only read.

The pod reduced them before the wave law (traces.py without prefill_attention), and could not reduce
sarathi-high-w6: rank 1's profiler lost 14 layers' kernels in its 29th forward (a 12.1 ms hole, 28 collectives
fewer than 30 forwards x 96), and traces.split_iterations refuses a rank short of collectives. A window whose
rank lost collectives is reduced over its forwards before the loss, the first collective run whose end differs
from a complete rank's by more than LOSS_TOLERANCE_US (collective ends agree across ranks, PLAN §9 PF8); the
later forwards stay untraced. Run from the repository root, with numpy on PYTHONPATH:
  PYTHONPATH=. python analysis/p2_replay/reduce_windows.py <results>/a100 <work dir>
Writes windows_reduced.json next to this file: per window, the forwards reduced and those left untraced.
"""
import argparse
import json
from pathlib import Path

import yaml

from analysis import traces

OUT = Path(__file__).resolve().parent
REPLAY_RUNS = {"prefill_delayer-high": "6-prefill_delayer-1", "baseline-high": "7-baseline-1",
               "sarathi-high": "8-sarathi-2"}
LOSS_TOLERANCE_US = 1000.0


def run_ends_us(kernels: list[dict], kernel_classes: list) -> list[float]:
    """The end of each MoE collective run of one rank's kernels (traces.collective_runs), in us."""
    grouped = [{**kernel, "group": traces.kernel_group(kernel["name"], kernel_classes)} for kernel in kernels]
    return [max(k["start_us"] + k["duration_us"] for k in grouped[first:last + 1])
            for _, first, last in traces.collective_runs(grouped)]


def intact_forwards(kernels_by_rank: dict[int, list[dict]], kernel_classes: list, forward_count: int,
                    moe_layers: int) -> tuple[int, dict[int, int]]:
    """How many of the window's forwards, from its first, every rank traced whole; and per rank the number of
    collective runs those forwards end at (its excess at the window's start included). A rank short of
    collectives is matched to a complete one by its first run's end, and its loss is the first run whose end
    differs by more than LOSS_TOLERANCE_US."""
    per_forward = 2 * moe_layers
    ends = {rank: run_ends_us(kernels, kernel_classes) for rank, kernels in kernels_by_rank.items()}
    needed = forward_count * per_forward
    complete = [rank for rank in ends if len(ends[rank]) >= needed]
    excess = {rank: len(ends[rank]) - needed for rank in complete}
    kept = forward_count
    reference = ends[complete[0]]
    for rank in set(ends) - set(complete):
        offset = min(range(len(reference)), key=lambda index: abs(reference[index] - ends[rank][0]))
        loss = next((index for index, end_us in enumerate(ends[rank])
                     if abs(end_us - reference[offset + index]) > LOSS_TOLERANCE_US), len(ends[rank]))
        kept = min(kept, (offset + loss - excess[complete[0]]) // per_forward)
        excess[rank] = offset - excess[complete[0]]
    return kept, {rank: excess[rank] + kept * per_forward for rank in ends}


def reduce_window(window: dict, kernel_classes: list, moe_layers: int, output_path: Path) -> dict:
    """Append the window's intact forwards to output_path as traces.reduce_traces does; returns what was
    reduced (forwards, and those left untraced)."""
    forward_cts = list(range(window["first_forward_ct"], window["last_forward_ct"] + 1))
    kernels_by_rank = {rank: traces.read_gpu_kernels(path)
                       for rank, path in traces.window_trace_paths(Path(window["trace_dir"])).items()}
    kept, runs_kept = intact_forwards(kernels_by_rank, kernel_classes, len(forward_cts), moe_layers)
    split = {}
    for rank, kernels in kernels_by_rank.items():
        grouped = [{**kernel, "group": traces.kernel_group(kernel["name"], kernel_classes)} for kernel in kernels]
        last_kernel_index = traces.collective_runs(grouped)[runs_kept[rank] - 1][2]
        split[rank] = traces.split_iterations(kernels[:last_kernel_index + 1], forward_cts[:kept], kernel_classes,
                                              moe_layers)
    with output_path.open("a") as output_file:
        for forward_ct in forward_cts[:kept]:
            costs = traces.iteration_costs({rank: split[rank][forward_ct] for rank in split})
            output_file.write(json.dumps({"forward_ct": forward_ct, "profile_id": window["profile_id"], **costs}) + "\n")
    return {"profile_id": window["profile_id"], "forwards": len(forward_cts), "reduced": kept,
            "untraced_forward_cts": forward_cts[kept:]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", type=Path, help="P2's results, e.g. results/a100")
    parser.add_argument("work_dir", type=Path, help="where the reduced copies of the replay run directories go")
    arguments = parser.parse_args()
    results_dir = arguments.results_dir.resolve()
    summary = {}
    for replay, run_name in REPLAY_RUNS.items():
        run_dir, copy_dir = results_dir / run_name, arguments.work_dir / run_name
        copy_dir.mkdir(parents=True, exist_ok=True)
        for entry in run_dir.iterdir():
            link = copy_dir / entry.name
            if entry.name != traces.TRACE_COSTS_FILE and not link.exists():
                link.symlink_to(entry.resolve())
        output_path = copy_dir / traces.TRACE_COSTS_FILE
        output_path.unlink(missing_ok=True)
        kernel_classes = traces.load_kernel_classes(run_dir / "configs" / "kernel_classes.yaml")
        moe_layers = yaml.safe_load((run_dir / "configs" / "engine.yaml").read_text())["moe_layers"]
        summary[replay] = []
        for window in map(json.loads, (run_dir / "replays" / f"{replay}.windows.jsonl").read_text().splitlines()):
            pod_trace_dir = Path(window["trace_dir"])
            window["trace_dir"] = str(results_dir / pod_trace_dir.relative_to(pod_trace_dir.parents[2]))
            summary[replay].append(reduce_window(window, kernel_classes, moe_layers, output_path))
    (OUT / "windows_reduced.json").write_text(json.dumps(summary, indent=1) + "\n")
    for replay, windows in summary.items():
        print(replay, [(window["profile_id"], window["reduced"], window["forwards"]) for window in windows])


if __name__ == "__main__":
    main()
