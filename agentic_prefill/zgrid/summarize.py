"""The z-grid's measurements (run.py's results) as the simulator's (simulate.py): CSVs, the bilinear analysis of
bilinear.py, the same plots with the simulator's iso lines beside them, a summary. On the node, from the checkout
(native/zgrid_summarize.sh); numpy, and matplotlib for the plots (skipped without it):
    python -m agentic_prefill.zgrid.summarize <results_dir>/<campaign> [--out <dir>]
On the dev box, from grid.txt's lines typed back from the node (the medians per cell), the same CSVs and plots:
    python -m agentic_prefill.zgrid.summarize --from-grid grid.txt --out <dir>

z of a cell is the median over its repeats of the chunk forward's worker cost A_w on the chunk's replica
(chunk_costs.jsonl worker_cost_ms: per layer, its first kernel to its gather's start, summed; analysis/traces.py).
Its new-token kernel is FlashInfer's ragged prefill kernel (the chunk's causal attention, quadratic in c), its
prefix kernel the paged one (the cached prefix, bilinear in (c, π)). The simulator's lines are the two-segment fits
of sim/sim_grid.csv's z (the wave law, carried to the same layout) on the measured cells; simulator / measured z per
cell are sim/sim_grid.csv's over the medians.
A window reduce_chunk_windows did not reduce yet (a stopped driver) is reduced first, if its traces are there.

Writes into --out (default: the campaign directory): measured.csv (one row per traced chunk forward: layout, pi, c,
repeat, z_ms, its kernels, the step log's graph and padding modes and padded tokens, the forward's GPU time),
measured_grid.csv (per layout and cell: medians, n, repeat spread, the simulator's z), measured_pairs.csv,
measured_slices.csv, measured_fits.csv, measured_segments.csv, measured_z_vs_c.png (z itself),
measured_dz_vs_dc.png, measured_dz_vs_dc_signed.png (z₁ - z₂ against c₁ - c₂, each pair both ways),
measured_dz_vs_dpi.png (linear axes: every level, then the short ones zoomed),
measured_quadratic_share.png, summary.txt (printed: type it back) and grid.txt (the medians, to redraw all of this on
the dev box).
"""
import argparse
import csv
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from agentic_prefill.zgrid import bilinear
from agentic_prefill.zgrid import run as zgrid_run
from client import engine

SIM_DIR = Path(__file__).resolve().parent / "sim"
REFERENCE_MODEL = "wave"   # the simulator's current fit
GRID_LINE = re.compile(r"^(?P<layout>\S+) (?P<value>z_ms|ragged_ms|paged_ms) pi=(?P<pi>\d+): (?P<cells>.*)$")


def read_jsonl(path: Path) -> list[dict]:
    return zgrid_run.read_jsonl(path)


def step_rows(run_dir: Path, rank: int) -> tuple[dict[int, dict], dict[int, float]]:
    """The rank's step log (ivsg.steplog): its step rows and its forwards' GPU times (device_time), by forward_ct."""
    steps, gpu_ms = {}, {}
    for row in read_jsonl(run_dir / engine.PLUGIN_LOGS_SUBDIR / "steplog" / f"rank{rank}.jsonl"):
        if row.get("record") == "step":
            steps[row["forward_ct"]] = row
        elif row.get("record") == "device_time":
            gpu_ms.setdefault(row["forward_ct"], row["gpu_ms"])
    return steps, gpu_ms


def layout_shape(config: dict, layout: str) -> tuple[int, int]:
    flags = config["layouts"][layout]
    return flags["attn_dp_size"], flags["tp_size"] // flags["attn_dp_size"]


def measured_samples(campaign_dir: Path, config: dict, moe_layers: int) -> tuple[list[dict], dict]:
    """One row per profiled injection of every engine start (measured.csv's), the windows not reduced yet reduced
    first; and the counts: injections, windows without a split (by error), cells measured, per layout."""
    samples, counts = [], {}
    for layout in config["layouts_run"]:
        d, t = layout_shape(config, layout)
        errors, cells = Counter(), set()
        for run_dir in zgrid_run.engine_dirs(campaign_dir, layout):
            if (run_dir / engine.TRACES_SUBDIR).exists():
                zgrid_run.reduce_chunk_windows(run_dir, moe_layers, config["keep_traces"])
            costs = {row["profile_id"]: row for row in read_jsonl(run_dir / zgrid_run.CHUNK_COSTS_FILE)}
            steps_by_rank: dict[int, tuple] = {}
            for record in read_jsonl(run_dir / zgrid_run.CELLS_FILE):
                if record["record"] == "config":
                    cells.add(tuple(record["injections"][0][1:]))
                if record["record"] != "injection" or record["profile_id"] is None:
                    continue
                cost = costs.get(record["profile_id"])
                if cost is None or "error" in cost:
                    errors[cost["error"].split(":")[0] if cost else "not reduced (traces gone)"] += 1
                    continue
                rank = record["rank"]
                steps, gpu_ms = steps_by_rank.setdefault(rank, step_rows(run_dir, rank))
                step = steps.get(record["forward_ct"], {})
                kernels = cost["prefill_attention"]
                samples.append({"layout": layout, "d": d, "t": t, "engine_dir": run_dir.name, "pi": cost["pi"],
                                "c": cost["c"], "repeat": cost["repeat"], "forward_ct": cost["forward_ct"],
                                "z_ms": cost["worker_cost_ms"],
                                "ragged_ms": kernels.get("ragged", {}).get("ms"),
                                "paged_ms": kernels.get("paged", {}).get("ms"),
                                "attention_ms": cost["kernel_group_ms"].get("attention"),
                                "moe_ms": cost["moe_ms"], "layers": cost["layers"],
                                "forward_mode": step.get("forward_mode"), "graph_mode": step.get("graph_mode"),
                                "padding_mode": step.get("padding_mode"), "padded_tokens": step.get("padded_tokens"),
                                "forward_gpu_ms": gpu_ms.get(record["forward_ct"])})
        counts[layout] = {"injections": sum(1 for sample in samples if sample["layout"] == layout),
                          "errors": dict(errors), "cells": len(cells)}
    return samples, counts


def grid_rows(samples: list[dict]) -> list[dict]:
    """measured_grid.csv's rows: per layout and cell the medians of z, the ragged (new-token) and paged (prefix)
    kernels, n, and the repeats' spread (max - min) / median; new_kernel_ms and prefix_kernel_ms for bilinear.py."""
    rows = bilinear.median_rows(samples, ("layout", "d", "t", "pi", "c"), ("z_ms", "ragged_ms", "paged_ms"))
    for row in rows:
        values = [sample["z_ms"] for sample in samples
                  if (sample["layout"], sample["pi"], sample["c"]) == (row["layout"], row["pi"], row["c"])]
        row["spread"] = (max(values) - min(values)) / row["z_ms"] if row["z_ms"] else math.nan
        row["new_kernel_ms"], row["prefix_kernel_ms"] = row["ragged_ms"], row["paged_ms"]
    return rows


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as source:
        return [{key: (float(value) if re.fullmatch(r"-?[\d.]+(e[-+]?\d+)?|nan", value or "") else value)
                 for key, value in row.items()} for row in csv.DictReader(source)]


def simulator_reference(sim_dir: Path) -> dict:
    """sim_grid.csv's z of the reference model per (layout, π, c)."""
    return {(row["layout"], int(row["pi"]), int(row["c"])): row["z_ms"] for row in read_csv(sim_dir / "sim_grid.csv")
            if row["model"] == REFERENCE_MODEL}


def format_value(value) -> str:
    return "-" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.4g}"


def grid_text(rows: list[dict], header: str) -> str:
    """grid.txt: per layout the chunk sizes, then per π the medians of z, ragged and paged, a cell missing as -."""
    lines = [header]
    for layout in dict.fromkeys(row["layout"] for row in rows):
        members = {(row["pi"], row["c"]): row for row in rows if row["layout"] == layout}
        chunks = sorted({c for _, c in members})
        lines.append(f"{layout} c: {' '.join(map(str, chunks))}")
        for value in ("z_ms", "ragged_ms", "paged_ms"):
            for pi in sorted({pi for pi, _ in members}):
                lines.append(f"{layout} {value} pi={pi}: "
                             + " ".join(format_value(members.get((pi, c), {}).get(value)) for c in chunks))
    return "\n".join(lines) + "\n"


def parse_grid_text(text: str, config: dict) -> list[dict]:
    """grid_text's rows back (z_ms, ragged_ms, paged_ms per layout and cell; n unknown)."""
    chunks, values = {}, defaultdict(dict)
    for line in text.splitlines():
        line = line.strip()
        if " c: " in line and not line.startswith(("zgrid", "#")):
            layout, cells = line.split(" c: ")
            chunks[layout] = [int(cell) for cell in cells.split()]
        elif match := GRID_LINE.match(line):
            layout, pi = match["layout"], int(match["pi"])
            for c, cell in zip(chunks[layout], match["cells"].split(), strict=True):
                values[(layout, pi, c)][match["value"]] = None if cell == "-" else float(cell)
    rows = []
    for (layout, pi, c), cell in sorted(values.items()):
        if cell.get("z_ms") is None:
            continue
        d, t = layout_shape(config, layout)
        rows.append({"layout": layout, "d": d, "t": t, "pi": pi, "c": c, "n": None, **cell,
                     "new_kernel_ms": cell.get("ragged_ms"), "prefix_kernel_ms": cell.get("paged_ms")})
    return rows


def failure_cell(campaign_dir: Path, config: dict, record: dict) -> str | None:
    """The cell in progress at a failed run: the record's, or for a record without one (written by run.py before it
    recorded cells, which ran them in grid order), the grid's first cell that neither this engine start nor an
    earlier one measured."""
    if record.get("cell") or record["status"] != "failed":
        return record.get("cell")
    attempt = record["attempt"]
    dirs = zgrid_run.engine_dirs(campaign_dir, record["layout"])
    done = set().union(*(zgrid_run.run_measured(run_dir) for run_dir in dirs
                         if int(run_dir.name.rsplit("-", 1)[1]) <= attempt))
    spec = zgrid_run.engine_spec(config, record["layout"])
    return next((cell["name"] for cell in zgrid_run.grid_cells(config, spec) if zgrid_run.cell_key(cell) not in done),
                None)


STEP_PAIRS = ((384, 448), (832, 896), (1536, 2048))   # c either side of the wave law's step at attention TP 1, 2, 4


def step_line(members: list[dict], sim_z: dict, layout: str) -> str | None:
    """The wave law's staircase (README "Z-grid"), checked: at the largest π holding both cells of a STEP_PAIRS pair,
    z's ratio across each such pair, measured, the simulator's (sim_z: (layout, π, c) → z, the wave law's) and c's.
    The simulator's is ~2 across the pair that straddles the layout's wave unit; z linear in c gives about c's.
    None without a pair."""
    z = {(row["pi"], row["c"]): row["z_ms"] for row in members}
    complete = [pi for pi in sorted({pi for pi, _ in z}, reverse=True)
                if any((pi, a) in z and (pi, b) in z for a, b in STEP_PAIRS)]
    if not complete:
        return None
    pi = complete[0]
    parts = []
    for a, b in STEP_PAIRS:
        if (pi, a) in z and (pi, b) in z:
            sim = (f"×{sim_z[(layout, pi, b)] / sim_z[(layout, pi, a)]:.2f}"
                   if sim_z.get((layout, pi, a)) and sim_z.get((layout, pi, b)) else "-")
            parts.append(f"{a}→{b} ×{z[(pi, b)] / z[(pi, a)]:.2f} ({sim}; ×{b / a:.2f})")
    return (f"  z across the wave law's steps at π {bilinear.tokens_label(pi)}, measured (simulator; c's ratio): "
            + ", ".join(parts))


NOT_MEASURED_NAMES = 6   # campaign_lines names a layout's cells not measured up to this many, else counts them


def failure_resolved(campaign_dir: Path, record: dict, cell: str | None, measured_now: set) -> bool:
    """Whether a failure no longer stands: its cell has been measured since (measured_now: (layout, π, c) of the
    measured cells), or, for a failure at no cell (an engine start, a readback), a later engine start of its layout
    measured cells."""
    if cell is not None:
        pi, c = cell_grid_key(cell)
        return pi is not None and (record["layout"], pi, c) in measured_now
    later = [run_dir for run_dir in zgrid_run.engine_dirs(campaign_dir, record["layout"])
             if int(run_dir.name.rsplit("-", 1)[1]) > record["attempt"]]
    return any(zgrid_run.run_measured(run_dir) for run_dir in later)


def cell_grid_key(name: str) -> tuple[int | None, int | None]:
    """(π, c) of a cell named by zgrid_run.cell_name, (None, None) for another name."""
    match = re.fullmatch(r"Z-pi(\d+)-c(\d+)", name)
    return (int(match[1]), int(match[2])) if match else (None, None)


def campaign_lines(campaign_dir: Path, config: dict, rows: list[dict]) -> list[str]:
    """The summary's end: the grid's cells not measured, by layout (named up to NOT_MEASURED_NAMES, else counted);
    the failures (failures.jsonl, the campaign's whole history): those resolved since (failure_resolved), one line per
    layout, status and cell; each standing one with its engine start, status, cell, the driver's error and
    server.log's lines on it (run.py server_error_lines)."""
    lines = []
    measured = {(row["layout"], row["pi"], row["c"]) for row in rows}
    grid = [(pi, c) for pi in config["grid"]["context_tokens"] for c in config["grid"]["chunk_tokens"]]
    missing = {layout: [zgrid_run.cell_name(pi, c) for pi, c in grid if (layout, pi, c) not in measured]
               for layout in config["layouts_run"]}
    if any(missing.values()):
        lines.append("not measured: " + "; ".join(
            f"{layout} {', '.join(names)}" if len(names) <= NOT_MEASURED_NAMES
            else f"{layout} {len(names)} of {len(grid)} cells"
            for layout, names in missing.items() if names))
    failures = zgrid_run.read_jsonl(campaign_dir / "failures.jsonl")
    standing, resolved = [], {}
    for record in failures:
        cell = failure_cell(campaign_dir, config, record)
        if failure_resolved(campaign_dir, record, cell, measured):
            resolved.setdefault((record["layout"], record["status"], cell), []).append(record["attempt"])
        else:
            standing.append((record, cell))
    if failures:
        lines.append(f"failures (failures.jsonl): {len(failures)}"
                     + (f", {len(failures) - len(standing)} resolved since" if resolved else ""))
    for (layout, status, cell), attempts in resolved.items():
        lines.append(f"  {layout} attempt{'s' * (len(attempts) > 1)} {', '.join(map(str, attempts))} {status}"
                     + (f" at {cell}: resolved, the cell measured since" if cell
                        else ": resolved, a later engine start measured cells"))
    for record, cell in standing:
        run_dir = campaign_dir / Path(record["engine_dir"]).name
        lines.append(f"  {run_dir.name} {record['status']}" + (f" at {cell}" if cell else "")
                     + f": {record['traceback'].strip().splitlines()[-1]}")
        server_log = record.get("server_log")
        if server_log is None:   # a record of run.py before server_error_lines
            server_log = zgrid_run.server_error_lines(run_dir / "server.log")
        lines += [f"    server.log: {line}" for line in server_log]
    return lines


def write_outputs(rows: list[dict], samples: list[dict], counts: dict, config: dict, out: Path, header: str,
                  sim_dir: Path = SIM_DIR, end_lines: list[str] = ()) -> str:
    """The CSVs, plots and summary (module docstring) of the grid rows, the summary closed by end_lines; returns the
    summary."""
    fit_min = config["fit_min_context_tokens"]
    sim_z = simulator_reference(sim_dir)
    for row in rows:
        row["sim_z_ms"] = sim_z.get((row["layout"], row["pi"], row["c"]))
        row["sim_over_measured"] = row["sim_z_ms"] / row["z_ms"] if row["sim_z_ms"] else None
    layouts = sorted(dict.fromkeys(row["layout"] for row in rows), key=lambda layout: -layout_shape(config, layout)[0])
    analysis = bilinear.analyse(rows, ("layout",), fit_min)
    pairs, slices, fits, segments = bilinear.flat_tables(analysis, ("layout",))
    out.mkdir(parents=True, exist_ok=True)
    if samples:
        bilinear.write_csv(out / "measured.csv", samples)
    bilinear.write_csv(out / "measured_grid.csv", rows)
    bilinear.write_csv(out / "measured_pairs.csv", pairs)
    bilinear.write_csv(out / "measured_slices.csv", slices)
    bilinear.write_csv(out / "measured_fits.csv", fits)
    bilinear.write_csv(out / "measured_segments.csv", segments)
    (out / "grid.txt").write_text(grid_text(rows, header))

    lines = [header]
    for layout in layouts:
        result = analysis[(layout,)]
        d, t = layout_shape(config, layout)
        members = result["rows"]
        n_forwards = sum(row["n"] for row in members) if all(row["n"] for row in members) else None
        line = f"{layout} (d {d}, t {t}): {len(members)} cells"
        if n_forwards is not None:
            spreads = [row["spread"] for row in members if not math.isnan(row["spread"])]
            line += (f", {n_forwards} traced chunk forwards (every repeat of every cell, one chunk alone per forward), "
                     f"repeat spread median {statistics.median(spreads):.1%}, max {max(spreads):.1%}")
        layout_counts = counts.get(layout, {})
        if layout_counts.get("errors"):
            line += f"; windows without a split: {layout_counts['errors']}"
        lines.append(line)
        modes = Counter(sample["graph_mode"] for sample in samples if sample["layout"] == layout)
        if modes:
            lines.append("  chunk forwards' graph modes: " + ", ".join(f"{mode} {n}" for mode, n in modes.most_common()))
        lines += bilinear.summary_lines(result, fit_min)
        if (steps := step_line(members, sim_z, layout)) is not None:
            lines.append(steps)
        ratios = [row["sim_over_measured"] for row in members if row["sim_over_measured"]]
        long_ratios = [row["sim_over_measured"] for row in members if row["sim_over_measured"] and row["pi"] >= fit_min]
        if ratios:
            lines.append(f"  simulator ({REFERENCE_MODEL} law) / measured z: median {statistics.median(ratios):.2f}, "
                         f"range {min(ratios):.2f}-{max(ratios):.2f}"
                         + (f"; at π >= {bilinear.tokens_label(fit_min)}: median {statistics.median(long_ratios):.2f}, "
                            f"range {min(long_ratios):.2f}-{max(long_ratios):.2f}" if long_ratios else ""))
    summary = "\n".join([*lines, *end_lines]) + "\n"
    (out / "summary.txt").write_text(summary)

    try:
        import matplotlib  # noqa: F401
    except ModuleNotFoundError:
        print("matplotlib is not installed: no plots (the CSVs and grid.txt are written; `uv pip install --python "
              "<this python> matplotlib` adds it, or redraw on the dev box from grid.txt)")
        return summary
    n_total = sum(row["n"] for row in rows) if all(row["n"] for row in rows) else None
    sample_note = (f"n = {n_total} traced chunk forwards, median of the repeats per cell; every cell of the grid, "
                   "one chunk alone in its replica's batch per forward (not a sample of a run)" if n_total
                   else "medians per cell typed back from the node (grid.txt)")
    caption = (f"Measured on the 8×A100 node, Qwen3-Coder-30B-A3B: z = the chunk replica's worker cost A_w from its "
               f"kernel trace. {sample_note}.")
    dashed = f" Dashed: the simulator's ({REFERENCE_MODEL} law) two-segment fits on the same cells."

    def panels(with_note: bool = True) -> list[dict]:
        out_panels = []
        for layout in layouts:
            result = analysis[(layout,)]
            d, t = layout_shape(config, layout)
            reference = [{"pi": row["pi"], "c": row["c"], "z_ms": sim_z[(layout, row["pi"], row["c"])]}
                         for row in result["rows"] if sim_z.get((layout, row["pi"], row["c"]))]
            out_panels.append({"title": f"{layout} (d = {d}, attention TP {t})", "rows": result["rows"],
                               "reference_rows": reference or None,
                               "note": bilinear.headline_note(result) if with_note else ""})
        return out_panels

    bilinear.plot_z_vs_c(panels(), out / "measured_z_vs_c.png",
                         "Pre-barrier latency vs chunk size at fixed cached context, measured",
                         caption=caption + f" Dashed: the simulator's ({REFERENCE_MODEL} law) z on the same cells.")
    bilinear.plot_pairs(panels(), "c", out / "measured_dz_vs_dc.png",
                        "Pre-barrier latency shift vs chunk-size difference at fixed cached context, measured",
                        caption=caption + dashed)
    bilinear.plot_pairs(panels(), "c", out / "measured_dz_vs_dc_signed.png",
                        "Pre-barrier latency shift vs chunk-size difference at fixed cached context, signed, measured",
                        caption=caption + dashed, signed=True)
    bilinear.plot_pairs(panels(), "pi", out / "measured_dz_vs_dpi.png",
                        "Pre-barrier latency shift vs cached-context difference at fixed chunk size, measured",
                        caption=caption + dashed)
    if any(row.get("new_kernel_ms") is not None for row in rows):
        bilinear.plot_quadratic_share(panels(with_note=False), out / "measured_quadratic_share.png",
                                      "Share of z in the new-token (causal) attention kernel, measured",
                                      caption=caption)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("campaign_dir", type=Path, nargs="?")
    parser.add_argument("--from-grid", type=Path, help="grid.txt typed back from the node, instead of a campaign")
    parser.add_argument("--config", type=Path, default=zgrid_run.DEFAULT_CONFIG,
                        help="with --from-grid: the zgrid.yaml for the layouts and the fit range")
    parser.add_argument("--out", type=Path)
    arguments = parser.parse_args()
    if arguments.from_grid:
        assert arguments.out, "--from-grid needs --out"
        config = zgrid_run.read_config(arguments.config)
        text = arguments.from_grid.read_text()
        header = next((line for line in text.splitlines() if line.startswith("zgrid")), "zgrid (typed back)")
        rows = parse_grid_text(text, config)
        print(write_outputs(rows, [], {}, config, arguments.out, header), end="")
        return
    campaign_dir = arguments.campaign_dir
    plan = json.loads((campaign_dir / "plan.json").read_text())
    config = plan["config"]
    moe_layers = yaml.safe_load((campaign_dir / "engine.yaml").read_text())["moe_layers"]
    samples, counts = measured_samples(campaign_dir, config, moe_layers)
    assert samples, (campaign_dir, "no reduced chunk forward", counts)
    checkout = (campaign_dir / "checkout.txt").read_text().strip() if (campaign_dir / "checkout.txt").exists() else "?"
    header = (f"zgrid {config['campaign']} (checkout {checkout}): π {config['grid']['context_tokens']}, "
              f"c {config['grid']['chunk_tokens']}")
    rows = grid_rows(samples)
    summary = write_outputs(rows, samples, counts, config, arguments.out or campaign_dir, header,
                            end_lines=campaign_lines(campaign_dir, config, rows))
    print(summary, end="")


if __name__ == "__main__":
    main()
