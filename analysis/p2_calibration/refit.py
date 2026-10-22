"""P2's cost fit again, on the dev box, with the wave law of a chunk batch's attention (decision E).

The pod reduced P2's cell traces with traces.py before the wave law, without the prefill kernels' grids
it needs, so this script reduces the kept traces again into a working copy of each cell run directory
(symlinks to the results, a fresh trace_costs.jsonl), then runs fit.fit_platform on loads 2 and 1 as
run_stages' fit step does. The results directory is only read. Run from the repository root, with numpy
and thunderagent-replay's checkout (wave model and logt family) on PYTHONPATH:
  PYTHONPATH=<thunderagent-replay>:. python analysis/p2_calibration/refit.py <results>/a100 <work dir>
Writes qwen3_30b_a100_4w.yaml (PLAN §6.5's C2 output) and its report next to this file.
"""
import argparse
import json
from pathlib import Path

import yaml

from analysis import fit, traces

OUT = Path(__file__).resolve().parent
CONFIGS = OUT.parents[1] / "configs"
CELL_RUNS = ("3-large_chunk-2", "4-sarathi-5")   # loads 2 and 1: the fit's cells
CHECK_RUNS = ("9-sarathi_256-1",)               # I-256 (stage 9), feeds no fit
MOE_SCAN = "0-no_engine-2/moe_scan.csv"


def reduced_copy(results_dir: Path, run_name: str, work_dir: Path) -> Path:
    """work_dir/run_name: the run directory's entries as symlinks, but trace_costs.jsonl, reduced again
    from the run's cell traces. Their trace_dir is the pod's path; the part from the run's name on is
    kept, under results_dir."""
    run_dir, copy_dir = results_dir / run_name, work_dir / run_name
    copy_dir.mkdir(parents=True, exist_ok=True)
    for entry in run_dir.iterdir():
        link = copy_dir / entry.name
        if entry.name != traces.TRACE_COSTS_FILE and not link.exists():
            link.symlink_to(entry.resolve())
    windows = [record for record in map(json.loads, (run_dir / "cells.jsonl").read_text().splitlines())
               if record["record"] == "profile_window"]
    for window in windows:
        pod_trace_dir = Path(window["trace_dir"])
        window["trace_dir"] = str(results_dir / pod_trace_dir.relative_to(pod_trace_dir.parents[2]))
    output_path = copy_dir / traces.TRACE_COSTS_FILE
    output_path.unlink(missing_ok=True)
    engine_config = yaml.safe_load((run_dir / "configs" / "engine.yaml").read_text())
    traces.reduce_traces(windows, run_dir / "configs" / "kernel_classes.yaml", engine_config["moe_layers"],
                         output_path, delete_traces=False)
    return copy_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", type=Path, help="P2's results, e.g. results/a100")
    parser.add_argument("work_dir", type=Path, help="where the reduced copies of the cell run directories go")
    arguments = parser.parse_args()
    results_dir = arguments.results_dir.resolve()
    copies = [reduced_copy(results_dir, run_name, arguments.work_dir) for run_name in CELL_RUNS + CHECK_RUNS]
    preflight_config = yaml.safe_load((CONFIGS / "preflight.yaml").read_text())
    platform_config = yaml.safe_load((CONFIGS / "platform_a100.yaml").read_text())
    constants = fit.fit_platform(copies[:len(CELL_RUNS)], results_dir / MOE_SCAN,
                                 range(*preflight_config["moe_scan"]["staircase_width_candidates"]),
                                 preflight_config["attention_waves"], platform_config["kv_pool_tokens"],
                                 OUT / "qwen3_30b_a100_4w.yaml")
    print({name: round(value, 6) for name, value in constants.items() if isinstance(value, float)})


if __name__ == "__main__":
    main()
