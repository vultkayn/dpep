"""The z-grid from the simulator's cost model (zgrid.yaml): z(c, π) = CostModel.pre_barrier_latency([(c, π)], []) on
every layout, by both A100 fits (wave law and pairs law), broken into its parts; the bilinear analysis of bilinear.py;
CSVs and plots. On the dev box, with numpy and matplotlib, and a thunderagent-replay checkout:
    python -m agentic_prefill.zgrid.simulate [--simulator ~/thunderagent-replay] [--out agentic_prefill/zgrid/sim]

z's parts (they sum to it, checked):
- prefix_kernel_ms: the cached-prefix attention, bilinear in (c, π): wave law, FlashInfer's paged kernel's walk and
  waves (beta_wave x walk + omega_wave x waves); pairs law, beta c π;
- new_kernel_ms: the new tokens' causal attention, quadratic in c: wave law, the ragged kernel's (alpha_wave x the
  longest chunk x its waves, ~c²/432 per wave of 108 CTAs, + omega_wave x waves); pairs law, alpha c (c + 1) / 2;
- linear_ms: gamma c, the attention layer's GEMMs and the rest of the worker's per-token work;
- attn_tp_ms: the attention-TP group's collectives (attn_tp > 1), linear in c.

Writes into --out: sim_grid.csv (one row per model, layout, π, c), sim_pairs.csv (every pair of a slice),
sim_slices.csv (z linear in c at each π, in π at each c), sim_fits.csv (the bilinear law at several π ranges, and
with a c² term), and per model sim_<model>_dz_vs_dc.png (log axes), sim_<model>_dz_vs_dc_linear.png,
sim_<model>_dz_vs_dpi.png, sim_<model>_quadratic_share.png; prints a summary.
"""
import argparse
import math
import subprocess
import sys
from dataclasses import fields, replace
from pathlib import Path

import yaml

from agentic_prefill.zgrid import bilinear

ZGRID_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = ZGRID_DIR / "zgrid.yaml"
DEFAULT_OUT = ZGRID_DIR / "sim"
DEFAULT_SIMULATOR = Path.home() / "thunderagent-replay"


def read_config(path: Path = DEFAULT_CONFIG) -> dict:
    return yaml.safe_load(path.read_text())


def layout_shape(config: dict, layout: str) -> tuple[int, int]:
    """(d, t): the layout's attention-DP replicas and attention TP."""
    flags = config["layouts"][layout]
    return flags["attn_dp_size"], flags["tp_size"] // flags["attn_dp_size"]


def cost_model(simulator, files: list[Path], workers: int, attn_tp: int):
    """The simulator's CostModel from its config files, carried to workers x attn_tp GPUs, as simulator.py's main
    builds it (CostModel of the config's fields, then for_deployment)."""
    merged = simulator.load_config(files)
    names = {field.name for field in fields(simulator.CostModel)}
    fitted = simulator.CostModel(**{name: value for name, value in merged.items() if name in names})
    return replace(fitted, attn_tp=attn_tp).for_deployment(workers)


def z_parts(cm, c: int, pi: int) -> dict:
    """z of one chunk alone (CostModel.pre_barrier_latency) and its parts (module docstring). Fails if they do not
    sum to it."""
    if cm.attn_wave_slots:
        prefix_walk, new_walk, prefix_waves, new_waves = cm.wave_attention_terms([(c, pi)], [])
        prefix = cm.attn_scale * (cm.beta_wave * prefix_walk + cm.omega_wave * prefix_waves)
        new = cm.attn_scale * (cm.alpha_wave * new_walk + cm.omega_wave * new_waves)
    else:
        prefix = cm.attn_scale * cm.beta * c * pi
        new = cm.attn_scale * cm.alpha * c * (c + 1) / 2
    parts = {"prefix_kernel_ms": prefix, "new_kernel_ms": new, "linear_ms": cm.gamma * c,
             "attn_tp_ms": cm.attn_tp_transfer(c)}
    z = cm.pre_barrier_latency([(c, pi)], [])
    assert math.isclose(sum(parts.values()), z, rel_tol=1e-9), (c, pi, parts, z)
    return {"z_ms": z, **parts}


def simulate_grid(config: dict, simulator, simulator_dir: Path) -> list[dict]:
    """One row per model, layout, π and c of zgrid.yaml's grid: model, layout, d, t, pi, c, z_ms and its parts."""
    grid = config["grid"]
    rows = []
    for model, files in config["simulator"].items():
        for layout in config["layouts"]:
            d, t = layout_shape(config, layout)
            cm = cost_model(simulator, [simulator_dir / file for file in files], d, t)
            for pi in grid["context_tokens"]:
                for c in grid["chunk_tokens"]:
                    rows.append({"model": model, "layout": layout, "d": d, "t": t, "pi": pi, "c": c,
                                 **z_parts(cm, c, pi)})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--simulator", type=Path, default=DEFAULT_SIMULATOR, help="a thunderagent-replay checkout")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    arguments = parser.parse_args()
    sys.path.insert(0, str(arguments.simulator))
    import simulator
    config = read_config(arguments.config)
    fit_min = config["fit_min_context_tokens"]
    arguments.out.mkdir(parents=True, exist_ok=True)

    rows = simulate_grid(config, simulator, arguments.simulator)
    analysis = bilinear.analyse(rows, ("model", "layout"), fit_min)
    pairs, slices, fits = bilinear.flat_tables(analysis, ("model", "layout"), fit_min)
    bilinear.write_csv(arguments.out / "sim_grid.csv", rows)
    bilinear.write_csv(arguments.out / "sim_pairs.csv", pairs)
    bilinear.write_csv(arguments.out / "sim_slices.csv", slices)
    bilinear.write_csv(arguments.out / "sim_fits.csv", fits)

    layouts = list(config["layouts"])
    layouts.sort(key=lambda layout: -layout_shape(config, layout)[0])   # S-D8, S-D4, S-D2
    commit = subprocess.run(["git", "-C", str(arguments.simulator), "describe", "--always", "--abbrev=12", "--dirty"],
                            capture_output=True, text=True).stdout.strip() or "unknown"
    lines = [f"z-grid from the simulator (thunderagent-replay {commit}): {len(config['grid']['context_tokens'])} π x "
             f"{len(config['grid']['chunk_tokens'])} c per layout, one chunk alone in its batch"]
    for model in config["simulator"]:
        def panels(note_fit: bool = True):
            out = []
            for layout in layouts:
                result = analysis[(model, layout)]
                d, t = layout_shape(config, layout)
                fit = result["fits"][f"pi>={fit_min}"]
                out.append({"title": f"{layout} (d = {d}, attention TP {t})", "rows": result["rows"], "fit": fit,
                            "note": (f"fit over π ≥ {bilinear.tokens_label(fit_min)}: R² {fit['r2']:.4f}, "
                                     f"|rel err| median {fit['rel_err_median']:.1%}, max {fit['rel_err_max']:.1%}")
                            if note_fit else ""})
            return out
        caption = (f"Simulator, {model} law (thunderagent-replay cost-calibration, Qwen3-30B-A3B on A100, carried to "
                   f"each layout): z = CostModel.pre_barrier_latency of one chunk alone. "
                   f"Grid: c ∈ {{{', '.join(map(bilinear.tokens_label, config['grid']['chunk_tokens']))}}}, "
                   f"π ∈ {{{', '.join(map(bilinear.tokens_label, config['grid']['context_tokens']))}}}.")
        bilinear.plot_pairs(panels(), "c", arguments.out / f"sim_{model}_dz_vs_dc.png",
                            f"Pre-barrier latency shift vs chunk-size difference at fixed cached context, "
                            f"simulator ({model} law)", caption=caption)
        bilinear.plot_pairs(panels(), "c", arguments.out / f"sim_{model}_dz_vs_dc_linear.png",
                            f"Pre-barrier latency shift vs chunk-size difference at fixed cached context, "
                            f"simulator ({model} law), linear axes", linear_axes=True, caption=caption)
        bilinear.plot_pairs(panels(), "pi", arguments.out / f"sim_{model}_dz_vs_dpi.png",
                            f"Pre-barrier latency shift vs cached-context difference at fixed chunk size, "
                            f"simulator ({model} law)", caption=caption)
        bilinear.plot_quadratic_share(panels(note_fit=False), arguments.out / f"sim_{model}_quadratic_share.png",
                                      f"Share of z in the new-token (causal) attention, simulator ({model} law)",
                                      caption=caption)
        for layout in layouts:
            d, t = layout_shape(config, layout)
            lines += [f"{model} law, {layout} (d {d}, t {t}):", *bilinear.summary_lines(analysis[(model, layout)], fit_min)]
    summary = "\n".join(lines)
    (arguments.out / "summary.txt").write_text(summary + "\n")
    print(summary)
    print(f"in {arguments.out}: sim_grid.csv, sim_pairs.csv, sim_slices.csv, sim_fits.csv, summary.txt, sim_*.png")


if __name__ == "__main__":
    main()
