"""The kernel names of one trace, for configs/kernel_classes.yaml when a window's traces do not split
(analysis/traces.py split_iterations): every kernel the classes put in the MoE gather or combine, and every
unmatched one launched at least min_count times, by count, with its group ("-": unmatched). An unmatched kernel is a
GEMM by design (traces.py classes it by position), or a collective the classes miss, which breaks the split: per-layer
kernels run forwards x MoE layers times in a window. Short enough to type back by hand: names cut to width.
    python -m analysis.kernel_census <trace.json.gz, or a directory: its first trace> [--min-count N] [--width W]
"""
import argparse
import collections
from pathlib import Path

from analysis import traces

REPOSITORY = Path(__file__).resolve().parent.parent


def first_trace(path: Path) -> Path:
    """path if a file, else the first trace under it (sorted), the first GPU's of its window."""
    if path.is_file():
        return path
    found = sorted(path.rglob("*.trace.json.gz"), key=lambda trace: (trace.parent, "-TP-0-" not in trace.name, trace))
    assert found, f"no *.trace.json.gz under {path}"
    return found[0]


def census(trace_path: Path, kernel_classes_path: Path, min_count: int) -> list[tuple[int, str, str]]:
    """(count, group or "-", name) of the trace's kernels: the gathers' and combines', and the unmatched launched at
    least min_count times; by count, most first."""
    kernel_classes = traces.load_kernel_classes(kernel_classes_path)
    counts = collections.Counter(kernel["name"] for kernel in traces.read_gpu_kernels(trace_path))
    rows = []
    for name, count in counts.items():
        group = traces.kernel_group(name, kernel_classes)
        if group in (traces.GATHER, traces.COMBINE) or (group is None and count >= min_count):
            rows.append((count, group or "-", name))
    return sorted(rows, key=lambda row: (-row[0], row[2]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", type=Path)
    parser.add_argument("--min-count", type=int, default=200, help="the unmatched kernels shown: at least this many")
    parser.add_argument("--width", type=int, default=100, help="the names' characters shown")
    arguments = parser.parse_args()
    trace_path = first_trace(arguments.path)
    print(f"{trace_path} ({sum(1 for _ in traces.read_gpu_kernels(trace_path))} kernels)")
    for count, group, name in census(trace_path, REPOSITORY / "configs" / "kernel_classes.yaml", arguments.min_count):
        print(f"{count:7d}  {group:11s}  {name.removeprefix('void ')[:arguments.width]}")


if __name__ == "__main__":
    main()
