"""E2's summary (PROTOCOL.md E2, "Measure"): per run, from its measured window of the step log and its records; per
cell (engine, M), the two arms over the repeats. Standard library only (analysis.traces, with yaml, for I(t)):
    python3 -m agentic_prefill.e2.summarize <results_dir>/<campaign> [--traces]
Writes runs.csv, cells.csv and summary.txt into the campaign directory and prints summary.txt.

Sample, stated in every output: each run's whole measured window (every forward of it, n given), not sampled
forwards. A traced run's window stops a round earlier: SGLang's overlap loop launches the next forward before it
processes a forward's result, and the profiler starts in the launch that follows the window (~2 s for an engine's first
trace), which would count in the window's last iteration, and in the TTFT of a staggered prefill that ends there. TTFT
over the injections of that window's rounds (n given), so without a traced run's last one; I(t) over the traced period
of the traced runs only (repeat 0), which follows the measured window: its n forwards, given.

Per run (runs.csv), over its measured window:
- forwards: n; window_s: from the result of the forward before the window to that of its last;
- f: share of forwards in which a replica runs an injection chunk; f_predicted: n_c / M aligned, min(1, d n_c / M)
  staggered, n_c = ceil(P / c) the chunks of one injection (PROTOCOL.md H2: d times more in the staggered arm);
- rho: injection chunks per forward summed over the replicas; carriers: forwards by how many replicas ran one;
- iteration_ms_*: rank 0's result-to-result interval of each forward (the replicas run in lockstep), its mean,
  p50, p99, p99.9 and max; T_dec_ms: its median over the forwards without a chunk; chunk_iteration_ms: over
  those with one. The same overlap puts an eager chunk forward's launch (~100 ms on Qwen3.5) in the iteration
  before it: a chunk forward's own cost is its GPU time. Every population request decodes one token per forward, so
  its gaps between tokens (TBT) are these intervals: tbt_* are them, and tpot_ms, the time per output token, is
  window_s / forwards;
- decode_tok_s: the decodes of every rank's rows over window_s;
- ttft_ms_*: per injection of the window's rounds, from the launch of its target forward (when the forward gate
  released it) to the result of its last chunk's forward, which emits its first token, on its rank;
- padding_share: share of the DP-gathered rows that are padding, sum(padded - local) / sum(padded) over the
  ranks and forwards; decode_graph_share: share of the forwards that replayed the decode CUDA graph (rank 0);
  chunk_graph_share: of the forwards with a chunk, those that replayed a prefill graph (the others ran eagerly);
  gpu_ms_mean: rank 0's GPU time per forward (device timer); each empty if the step log lacks the field;
- I_mean, I_p99, I_forwards (--traces): I(t) = max_r tau_r / mean_r tau_r, tau_r rank r's worker cost before
  the MoE gathers (analysis/traces.py), over the traced period. The kernel split was validated at attention TP 1
  (P2); at t > 1 the attention-TP all-reduce is classed with the gathers (configs/kernel_classes.yaml), so check
  the smoke campaign's traces first: a window that does not split is reported in I_error, not guessed.

Per cell (cells.csv): both arms' means over the repeats (min and max), the staggered/aligned ratio of decode
throughput paired by repeat, and PROTOCOL.md's falsification test at d = 4 (arms within 10% in throughput).
"""
import argparse
import csv
import json
import math
import statistics
import traceback
from collections import Counter, defaultdict
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]
RECORDS_FILE = "records.jsonl"
NS_PER_MS = 1e6
FALSIFICATION_D, FALSIFICATION_GAP = 4, 0.10   # PROTOCOL.md E2: falsified if throughput differs < 10% at d = 4


def percentile(values: list[float], q: float) -> float | None:
    """The q-th percentile (0-100) of values, linear between the closest ranks; None if empty."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_step_log(engine_dir: Path, n_ranks: int) -> tuple[list[dict[int, dict]], dict[int, float]]:
    """Each rank's step rows by forward_ct, and rank 0's GPU ms by forward_ct."""
    rows, gpu_ms = [], {}
    for rank in range(n_ranks):
        by_forward = {}
        for record in read_jsonl(engine_dir / "plugin_logs" / "steplog" / f"rank{rank}.jsonl"):
            if record["record"] == "step":
                by_forward[record["forward_ct"]] = record
            elif record["record"] == "device_time" and rank == 0:
                gpu_ms[record["forward_ct"]] = record["gpu_ms"]
        rows.append(by_forward)
    return rows, gpu_ms


def window_rounds(run: dict) -> int:
    """The rounds of a run's window: its measured ones, less a traced run's last (module docstring)."""
    rounds = run["measured_rounds"] - (1 if run["traced_iterations"] else 0)
    assert rounds > 0, (run["name"], "its only measured round ends in the profiler's start")
    return rounds


def window_ttft_ms(run: dict, injections: list[dict], rows: list[dict[int, dict]]) -> list[float]:
    """The TTFT of every injection of the window's rounds (module docstring)."""
    rounds = range(run["warmup_rounds"], run["warmup_rounds"] + window_rounds(run))
    return [(rows[record["rank"]][record["chunks"][-1][0]]["result_ns"]
             - rows[record["rank"]][record["target_forward_ct"]]["launch_ns"]) / NS_PER_MS
            for record in injections if record["round"] in rounds]


def summarize_run(run: dict, injections: list[dict], engine: dict, rows: list[dict[int, dict]],
                  gpu_ms: dict[int, float]) -> dict:
    """runs.csv's row of one run (module docstring)."""
    d = engine["attn_dp_size"]
    first = run["window_first_forward_ct"]
    last = run["window_last_forward_ct"] - (run["measured_rounds"] - window_rounds(run)) * run["interval"]
    forwards = range(first, last + 1)
    for rank, by_forward in enumerate(rows):
        missing = [forward for forward in range(first - 1, last + 1) if forward not in by_forward]
        assert not missing, (run["name"], f"rank {rank} logged no row for forwards {missing[:5]}")
    rids = {record["rid"] for record in injections}
    carriers, chunk_counts = [], []
    for forward in forwards:
        per_rank = [sum(chunk["rid"] in rids for chunk in rows[rank][forward]["chunks"]) for rank in range(d)]
        carriers.append(sum(count > 0 for count in per_rank))
        chunk_counts.append(sum(per_rank))
    intervals = [(rows[0][forward]["result_ns"] - rows[0][forward - 1]["result_ns"]) / NS_PER_MS for forward in forwards]
    window_s = (rows[0][last]["result_ns"] - rows[0][first - 1]["result_ns"]) / 1e9
    decodes = sum(rows[rank][forward]["decodes"] for rank in range(d) for forward in forwards)
    n_chunks = run["chunks_per_prefill"]
    f_predicted = n_chunks / run["interval"] if run["arm"] == "aligned" else min(1.0, d * n_chunks / run["interval"])
    ttft = window_ttft_ms(run, injections, rows)
    padded = [(rows[rank][forward].get("padded_tokens"), rows[rank][forward].get("local_tokens"))
              for rank in range(d) for forward in forwards]
    padding_share = (sum(p - l for p, l in padded) / sum(p for p, _ in padded)
                     if all(p is not None and l is not None for p, l in padded) and sum(p for p, _ in padded) else None)
    graph_modes = [rows[0][forward].get("graph_mode") for forward in forwards]
    chunk_graph_modes = [mode for mode, count in zip(graph_modes, carriers) if count > 0]
    gpu = [gpu_ms[forward] for forward in forwards if forward in gpu_ms]
    decode_only = [interval for interval, count in zip(intervals, carriers) if count == 0]
    with_chunk = [interval for interval, count in zip(intervals, carriers) if count > 0]
    return {
        "engine": run["engine"], "layout": engine["layout"], "d": d, "t": engine["tp_size"] // d,
        "batching": engine["batching"], "c": engine["chunk_tokens"], "B_r": engine["decodes_per_replica"],
        "M": run["interval"], "arm": run["arm"], "repeat": run["repeat"], "run": run["name"],
        "sample": "whole measured window", "forwards": len(forwards), "window_s": window_s,
        "n_c": n_chunks, "f": sum(count > 0 for count in carriers) / len(forwards), "f_predicted": f_predicted,
        "rho": sum(chunk_counts) / len(forwards),
        "carriers": "|".join(f"{k}:{v}" for k, v in sorted(Counter(carriers).items())),
        "iteration_ms_mean": statistics.fmean(intervals), "iteration_ms_p50": percentile(intervals, 50),
        "iteration_ms_p99": percentile(intervals, 99), "iteration_ms_p999": percentile(intervals, 99.9),
        "iteration_ms_max": max(intervals),
        "T_dec_ms": statistics.median(decode_only) if decode_only else None,
        "chunk_iteration_ms": statistics.median(with_chunk) if with_chunk else None,
        "tbt_ms_p50": percentile(intervals, 50), "tbt_ms_p99": percentile(intervals, 99),
        "tbt_ms_p999": percentile(intervals, 99.9), "tbt_ms_max": max(intervals),
        "tpot_ms": window_s * 1000 / len(forwards), "decode_tok_s": decodes / window_s,
        "ttft_n": len(ttft), "ttft_ms_p50": percentile(ttft, 50), "ttft_ms_p99": percentile(ttft, 99),
        "ttft_ms_max": max(ttft) if ttft else None,
        "padding_share": padding_share,
        "decode_graph_share": (sum(mode == "decode_graph" for mode in graph_modes) / len(graph_modes)
                               if all(mode is not None for mode in graph_modes) else None),
        "chunk_graph_share": (sum(mode == "prefill_graph" for mode in chunk_graph_modes) / len(chunk_graph_modes)
                              if chunk_graph_modes and all(mode is not None for mode in chunk_graph_modes) else None),
        "gpu_ms_mean": statistics.fmean(gpu) if len(gpu) == len(forwards) else None,
        "late_injections": run["late_injections"], "injections": run["injections"],
    }


def trace_imbalance(engine_dir: Path, window: dict, moe_layers: int) -> dict:
    """I_mean, I_p99 and I_forwards over a profile window's forwards, reduced once into trace_costs.jsonl;
    I_error instead if the window's traces do not split (module docstring)."""
    from analysis import traces
    costs_path = engine_dir / f"trace_costs-{window['profile_id']}.jsonl"
    try:
        if not costs_path.exists():
            traces.reduce_traces([window], REPOSITORY / "configs" / "kernel_classes.yaml", moe_layers,
                                 costs_path, delete_traces=False)
        imbalance = []
        for row in traces.read_trace_costs(costs_path).values():
            tau = [rank["worker_cost_ms"] for rank in row["ranks"]]
            imbalance.append(max(tau) / statistics.fmean(tau))
    except Exception:   # noqa: BLE001: reported, not guessed
        costs_path.unlink(missing_ok=True)
        return {"I_error": traceback.format_exc().strip().splitlines()[-1]}
    return {"I_mean": statistics.fmean(imbalance), "I_p99": percentile(imbalance, 99), "I_forwards": len(imbalance)}


def summarize_campaign(campaign_dir: Path, with_traces: bool) -> tuple[list[dict], list[dict]]:
    """runs.csv's and cells.csv's rows: every measured run with a run record (a run appears in the engine start
    where it finished)."""
    moe_layers = None
    if with_traces:
        import yaml
        moe_layers = (yaml.safe_load((campaign_dir / "e2.yaml").read_text()).get("moe_layers")   # another model's
                      or yaml.safe_load((campaign_dir / "engine.yaml").read_text())["moe_layers"])
    run_rows = []
    for records_path in sorted(campaign_dir.glob(f"*/{RECORDS_FILE}")):
        records = read_jsonl(records_path)
        engine = next(record for record in records if record["record"] == "engine")
        runs = [record for record in records if record["record"] == "run" and not record["warmup"]]
        if not runs:
            continue
        rows, gpu_ms = read_step_log(records_path.parent, engine["attn_dp_size"])
        for run in runs:
            injections = [record for record in records if record["record"] == "injection" and record["run"] == run["name"]]
            row = summarize_run(run, injections, engine, rows, gpu_ms)
            window = next((record for record in records
                           if record["record"] == "profile_window" and record["run"] == run["name"]), None)
            if with_traces and window is not None:
                row.update(trace_imbalance(records_path.parent, window, moe_layers))
            row["engine_dir"] = records_path.parent.name
            run_rows.append(row)
    return run_rows, summarize_cells(run_rows)


def summarize_cells(run_rows: list[dict]) -> list[dict]:
    """cells.csv's rows (module docstring)."""
    by_cell = defaultdict(list)
    for row in run_rows:
        by_cell[(row["engine"], row["M"])].append(row)
    cells = []
    for (engine_name, interval), rows in sorted(by_cell.items(), key=lambda item: (item[1][0]["d"], item[1][0]["c"], item[0][1])):
        arms = {arm: sorted((row for row in rows if row["arm"] == arm), key=lambda row: row["repeat"])
                for arm in ("aligned", "staggered")}
        cell = {"engine": engine_name, "d": rows[0]["d"], "c": rows[0]["c"], "M": interval, "n_c": rows[0]["n_c"],
                "repeats_aligned": len(arms["aligned"]), "repeats_staggered": len(arms["staggered"]),
                "sample": "whole measured windows"}
        for arm, arm_rows in arms.items():
            for key in ("decode_tok_s", "f", "tbt_ms_p99", "tbt_ms_p999", "ttft_ms_p50", "iteration_ms_mean",
                        "chunk_graph_share"):
                values = [row[key] for row in arm_rows if row[key] is not None]
                cell[f"{arm}_{key}"] = statistics.fmean(values) if values else None
                if key == "decode_tok_s" and values:
                    cell[f"{arm}_{key}_min"], cell[f"{arm}_{key}_max"] = min(values), max(values)
            cell[f"{arm}_f_predicted"] = arm_rows[0]["f_predicted"] if arm_rows else None
        paired = {row["repeat"]: row["decode_tok_s"] for row in arms["aligned"]}
        ratios = [row["decode_tok_s"] / paired[row["repeat"]] for row in arms["staggered"] if row["repeat"] in paired]
        cell["throughput_ratio_staggered_aligned"] = statistics.fmean(ratios) if ratios else None
        cell["paired_repeats"] = len(ratios)
        cell["falsification_test"] = (None if cell["d"] != FALSIFICATION_D or not ratios
                                      else ("falsified" if abs(1 - cell["throughput_ratio_staggered_aligned"])
                                            < FALSIFICATION_GAP else "not falsified"))
        cells.append(cell)
    return cells


def format_number(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3g}" if abs(value) < 1000 else f"{value:.0f}"
    return str(value)


def describe(campaign_dir: Path, run_rows: list[dict], cells: list[dict]) -> str:
    forwards = sorted({row["forwards"] for row in run_rows})
    lines = [f"E2 summary of {campaign_dir}: {len(run_rows)} measured runs; sample: each run's whole measured window "
             f"({forwards[0] if forwards else 0}-{forwards[-1] if forwards else 0} forwards), not sampled forwards", "",
             "per cell, means over the repeats (decode throughput in tokens/s, times in ms):"]
    columns = ["engine", "M", "n_c", "paired_repeats", "aligned_decode_tok_s", "staggered_decode_tok_s",
               "throughput_ratio_staggered_aligned", "aligned_f", "aligned_f_predicted", "staggered_f",
               "staggered_f_predicted", "aligned_chunk_graph_share", "staggered_chunk_graph_share",
               "aligned_tbt_ms_p99", "staggered_tbt_ms_p99", "aligned_ttft_ms_p50",
               "staggered_ttft_ms_p50", "falsification_test"]
    table = [columns] + [[format_number(cell.get(column)) for column in columns] for cell in cells]
    widths = [max(len(row[index]) for row in table) for index in range(len(columns))]
    lines += ["  ".join(value.rjust(width) for value, width in zip(row, widths)) for row in table]
    traced = [row for row in run_rows if "I_mean" in row or "I_error" in row]
    if traced:
        lines += ["", "I(t) over the traced periods (repeat 0, after the measured window):"]
        lines += [f"  {row['engine']} M{row['M']} {row['arm']}: " +
                  (f"I mean {row['I_mean']:.3f}, p99 {row['I_p99']:.3f} over {row['I_forwards']} forwards"
                   if "I_mean" in row else f"not split: {row['I_error']}") for row in traced]
    return "\n".join(lines)


def write_csv(path: Path, rows: list[dict]) -> None:
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, columns)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("campaign_dir", type=Path)
    parser.add_argument("--traces", action="store_true", help="I(t) from the traced runs' kernel traces")
    arguments = parser.parse_args()
    run_rows, cells = summarize_campaign(arguments.campaign_dir, arguments.traces)
    write_csv(arguments.campaign_dir / "runs.csv", run_rows)
    write_csv(arguments.campaign_dir / "cells.csv", cells)
    text = describe(arguments.campaign_dir, run_rows, cells)
    (arguments.campaign_dir / "summary.txt").write_text(text + "\n")
    print(text)
