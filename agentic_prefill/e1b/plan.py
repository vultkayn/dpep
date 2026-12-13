"""E1b's plan (e1b.yaml): a campaign's engines and runs, in the order run.py runs them, the KV each engine's replicas
need, each run's trace window, and a time estimate. CPU only, no SGLang; from the repository root:
    python3 -m agentic_prefill.e1b.plan <campaign> [--config agentic_prefill/e1b/e1b.yaml]

An engine is one SGLang start (e2/plan.py EngineSpec) per layout, batching mode and chunk size c, since the
per-replica chunk budget is a launch flag. Every replica decodes B_r = population.decodes_per_gpu x t requests at
K_d (t = the layout's attention TP), so a mixed engine's budget is c + B_r per replica (SGLang counts the running
decodes against a mixed batch's budget), a separate engine's c. Its runs are E1's injection runs (e1/plan.py RunSpec,
make_run, with decodes = B_r): one per (P, K), each with a fresh population on every replica and
injections_per_run append-prefills of P new tokens after K cached ones on the active replica, the first after the
baseline's decode-only forwards, each next one period = n + gap forwards later (n = ceil(P / c) chunk forwards). With
pacing.trace, every rank is traced over the window around a measured run's last injection (trace_window). An
engine's warm-up run comes first: server_warmup_injections injections at its largest (P, K), not measured, not
traced. Within an engine the runs go by (P, K).
"""
import argparse
import copy
from pathlib import Path

import yaml

from agentic_prefill.e1 import plan as e1_plan
from agentic_prefill.e2.plan import BATCHING_MODES, EngineSpec

DEFAULT_CONFIG = Path(__file__).resolve().parent / "e1b.yaml"
GRID_KEYS = ("layouts", "batching", "chunk_tokens", "new_tokens", "cached_tokens", "injections_per_run")
Plan = e1_plan.Plan
RunSpec = e1_plan.RunSpec
chunk_split = e1_plan.chunk_split
capacity_tokens = e1_plan.capacity_tokens   # the active replica's need: its population, then one injection
mem_fraction_static = e1_plan.mem_fraction_static


def read_config(path: Path = DEFAULT_CONFIG) -> dict:
    return yaml.safe_load(path.read_text())


def campaign_config(config: dict, campaign: str) -> dict:
    """e1b.yaml with the campaign's grid under `grid` and its pacing overrides applied. Fails if the pacing cannot
    trace a clean baseline: the window's lead forwards must fall in the gap before the traced injection, after the
    two forwards that follow the previous one, and a traced run needs an untraced injection beside it."""
    assert campaign in config["campaigns"], (campaign, "not in", list(config["campaigns"]))
    resolved = copy.deepcopy(config)
    overrides = copy.deepcopy(config["campaigns"][campaign])
    resolved["pacing"].update(overrides.pop("pacing", {}))
    assert set(overrides) == set(GRID_KEYS), (campaign, sorted(overrides), "expected", sorted(GRID_KEYS))
    resolved["grid"] = overrides
    resolved["campaign"] = campaign
    pacing = resolved["pacing"]
    if pacing["trace"]:
        assert pacing["trace_lead_iterations"] >= 2, ("a baseline needs the window's first forward and one more",
                                                      pacing["trace_lead_iterations"])
        assert pacing["trace_lead_iterations"] + 2 <= pacing["gap_iterations"], (
            "trace_lead_iterations + 2 > gap_iterations: the window's baseline would hold the previous injection")
        assert overrides["injections_per_run"] >= 2, ("a traced run's last injection is traced: the step log's "
                                                      "statistics need another", campaign)
    return resolved


def replica_decodes(config: dict, layout: str) -> int:
    """B_r on the layout: decodes_per_gpu x the attention TP of a replica."""
    flags = config["layouts"][layout]
    assert flags["tp_size"] % flags["attn_dp_size"] == 0, (layout, flags)
    return config["population"]["decodes_per_gpu"] * (flags["tp_size"] // flags["attn_dp_size"])


def engine_specs(config: dict) -> list[EngineSpec]:
    """The campaign's engines: per layout, batching and c, every one with B_r decodes per replica."""
    grid = config["grid"]
    engines = []
    for layout in grid["layouts"]:
        flags = config["layouts"][layout]
        assert 0 <= config["active_rank"] < flags["attn_dp_size"], (config["active_rank"], layout)
        assert flags["attn_dp_size"] >= 2, (layout, "E1b needs another replica than the active one")
        decodes = replica_decodes(config, layout)
        for batching in grid["batching"]:
            assert batching in BATCHING_MODES, batching
            for chunk_tokens in grid["chunk_tokens"]:
                engines.append(EngineSpec(
                    name=e1_plan.engine_name(layout, batching, chunk_tokens, decodes), layout=layout,
                    attn_dp_size=flags["attn_dp_size"], tp_size=flags["tp_size"], ep_size=flags["ep_size"],
                    batching=batching, chunk_tokens=chunk_tokens, decodes_per_replica=decodes))
    return engines


def plan(config: dict, campaign: str) -> Plan:
    """The campaign's engines and runs (module docstring)."""
    config = campaign_config(config, campaign)
    grid, decode_context = config["grid"], config["population"]["context_tokens"]
    result = Plan(campaign, config, engine_specs(config))
    for spec in result.engines:
        runs = [e1_plan.make_run(config, spec, "injection", spec.decodes_per_replica, decode_context, new_tokens,
                                 cached_tokens)
                for new_tokens in sorted(grid["new_tokens"]) for cached_tokens in sorted(grid["cached_tokens"])]
        if runs and config["pacing"]["server_warmup_injections"]:
            runs.insert(0, e1_plan.make_run(config, spec, "warmup", spec.decodes_per_replica, decode_context,
                                            max(grid["new_tokens"]), max(grid["cached_tokens"])))
        result.runs[spec.name] = runs
    return result


def traced(config: dict, run: RunSpec) -> bool:
    """Whether the run is traced: every measured run's last injection, with pacing.trace."""
    return bool(config["pacing"]["trace"]) and not run.warmup


def trace_window(config: dict, run: RunSpec, base_forward_ct: int) -> tuple[int, int, int]:
    """The traced injection's index, and the first and last forward of its window: trace_lead_iterations forwards
    before its target forward, its n chunks, trace_tail_iterations after its last planned chunk."""
    pacing = config["pacing"]
    index = run.events - 1
    target = base_forward_ct + index * run.period
    return (index, target - pacing["trace_lead_iterations"],
            target + run.chunks_per_prefill - 1 + pacing["trace_tail_iterations"])


def window_forwards(config: dict, run: RunSpec) -> int:
    first_index, first, last = trace_window(config, run, 0)
    return last - first + 1


def population_capacity_tokens(run: RunSpec) -> int:
    """The KV tokens a replica without the injection must hold: its decodes' contexts and reserved outputs, the
    running batch, one page (e1/plan.py run_capacity_tokens without the event)."""
    return run.decodes * (run.decode_context_tokens + run.population_max_new_tokens) + run.decodes + 1


def run_forwards(config: dict, run: RunSpec) -> int:
    """The run's forwards: E1's, and the forward that writes its trace."""
    return e1_plan.run_forwards(run) + int(traced(config, run))


def estimate_s(config: dict, result: Plan) -> dict[str, float]:
    """Seconds per engine: its start, then each run's forwards at estimates.iteration_s, its prefilled tokens at
    estimates.prefill_token_s, run_overhead_s, and its window's reduction (forwards x ranks at
    estimates.reduce_forward_rank_s)."""
    estimates = config["estimates"]
    seconds = {}
    for spec in result.engines:
        total = estimates["engine_start_s"]
        for run in result.runs[spec.name]:
            total += (run_forwards(config, run) * estimates["iteration_s"]
                      + run.events * run.new_tokens * estimates["prefill_token_s"] + estimates["run_overhead_s"])
            if traced(config, run):
                total += window_forwards(config, run) * spec.attn_dp_size * estimates["reduce_forward_rank_s"]
        seconds[spec.name] = total
    return seconds


def describe(result: Plan) -> str:
    """The plan: per engine its flags, population, KV need and runs, and the estimate."""
    config, grid = result.config, result.config["grid"]
    seconds = estimate_s(config, result)
    measured = [run for runs in result.runs.values() for run in runs if not run.warmup]
    traced_runs = sum(traced(config, run) for run in measured)
    lines = [f"E1b campaign '{result.campaign}': {len(result.engines)} engines, {len(measured)} measured runs "
             f"({traced_runs} traced); replica {config['active_rank']} receives the prefills, every replica decodes "
             f"{config['population']['decodes_per_gpu']} per GPU at K_d {config['population']['context_tokens']}",
             f"grid: c {grid['chunk_tokens']}, P {grid['new_tokens']}, K {grid['cached_tokens']}, "
             f"{grid['injections_per_run']} injections per run" + (", the last traced" if traced_runs else ""), ""]
    for spec in result.engines:
        runs = result.runs[spec.name]
        fraction = mem_fraction_static(config, spec)
        lines.append(f"{spec.name}: (d, t, e) = ({spec.attn_dp_size}, {spec.attn_tp_size}, {spec.ep_size}), "
                     f"B_r {spec.decodes_per_replica}, chunk budget {spec.chunk_budget_per_replica}/replica "
                     f"(--chunked-prefill-size {spec.load_flags()['chunked_prefill_size']}), KV need "
                     f"{capacity_tokens(runs):,} tokens on the active replica, "
                     f"{max(population_capacity_tokens(run) for run in runs):,} on the others"
                     + (f" (mem_fraction_static {fraction})" if fraction is not None else "")
                     + f", ~{seconds[spec.name] / 60:.0f} min")
        for run in runs:
            window = (f", traced: injection {run.events - 1}'s {window_forwards(config, run)} forwards"
                      if traced(config, run) else "")
            lines.append(f"    {run.name}{' (not measured)' if run.warmup else ''}: {run.events} injections of n = "
                         f"{run.chunks_per_prefill} chunks, period {run.period}{window}, "
                         f"~{run_forwards(config, run)} forwards, population max_new_tokens "
                         f"{run.population_max_new_tokens}")
    lines += ["", f"estimate: {sum(seconds.values()) / 3600:.1f} h (e1b.yaml estimates; the first engine start adds "
                  "~10 min of JIT compiles)"]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("campaign")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    arguments = parser.parse_args()
    print(describe(plan(read_config(arguments.config), arguments.campaign)))
