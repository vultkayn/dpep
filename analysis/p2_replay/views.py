"""visualize.py's views of P2's replays (PLAN §7.4): each policy's real replay next to its wave-law and pairs-law
twins, then timeline_focus and attention_slack once more on each policy's most prefill-heavy sampled window, the
only stretch where the real replay has measured costs (D17: outside the windows a real step is its latency and
host). The twins come first, so that visualize.py colours them as plots.py does (wave blue, pairs orange); the real
replay is its third colour, aqua.

Run after twins.py, from the repository root, with numpy and matplotlib, thunderagent-replay's checkout on
PYTHONPATH (its visualize.py is run):
  PYTHONPATH=<thunderagent-replay>:. python analysis/p2_replay/views.py <work dir>
Draws into <work dir>/visualize/ and copies the PNGs and their provenance next to this file, visualize/<view>/.
"""
import argparse
import gzip
import json
import shutil
import subprocess
import sys
from pathlib import Path

import simulator

OUT = Path(__file__).resolve().parent / "visualize"
VISUALIZE = Path(simulator.__file__).parent / "visualize.py"
GROUPS = ("baseline", "prefilldelayer", "sarathi")   # twins.py's trace groups
LABELS = ("wave", "pairs", "real")
WINDOW_MARGIN_MS = 100


def sampled_window_ms(trace_path: Path) -> tuple[float, float]:
    """The real replay's run of consecutive traced steps with the most prefill tokens, from its first step's start
    to its last step's end, WINDOW_MARGIN_MS wider on each side."""
    steps = json.loads(gzip.decompress(trace_path.read_bytes()))["steps"]
    step_end = lambda index: steps["start"][index] + sum(steps[part][index] or 0.0 for part in
                                                         ("latency", "attn_max", "ep_transfer", "moe", "host"))
    runs, current = [], []
    for index, traced in enumerate(steps["traced"]):
        if traced:
            current.append(index)
        elif current:
            runs.append(current)
            current = []
    runs += [current] if current else []
    best = max(runs, key=lambda run: sum(steps["prefill_tokens"][index] for index in run))
    return steps["start"][best[0]] - WINDOW_MARGIN_MS, step_end(best[-1]) + WINDOW_MARGIN_MS


def draw(trace_paths: list[Path], output_dir: Path, *options: str) -> None:
    subprocess.run([sys.executable, str(VISUALIZE), *map(str, trace_paths), "-o", str(output_dir), "--stamp", "",
                    *options], check=True, stdout=subprocess.DEVNULL)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("work_dir", type=Path, help="twins.py's work dir (its traces/)")
    arguments = parser.parse_args()
    traces_dir, drawn_dir = arguments.work_dir / "traces", arguments.work_dir / "visualize"
    shutil.rmtree(drawn_dir, ignore_errors=True)
    group_traces = {group: [traces_dir / f"{group}_{label}.json.gz" for label in LABELS] for group in GROUPS}
    draw([path for paths in group_traces.values() for path in paths], drawn_dir)
    for group, paths in group_traces.items():
        start_ms, end_ms = sampled_window_ms(paths[LABELS.index("real")])
        draw(paths, drawn_dir, "--only", "timeline_focus,attention_slack", "--window", f"{start_ms:.0f}:{end_ms:.0f}")
        print(group, f"sampled window {start_ms / 1000:.1f}-{end_ms / 1000:.1f} s")
    shutil.rmtree(OUT, ignore_errors=True)
    for drawn in sorted(drawn_dir.glob("*/png/*.png")) + sorted(drawn_dir.glob("*/provenance/*.json")):
        target = OUT / drawn.parents[1].name / drawn.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(drawn, target)
    print("copied", sum(1 for _ in OUT.rglob("*.png")), "PNGs to", OUT)


if __name__ == "__main__":
    main()
