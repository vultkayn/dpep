"""E3's plan (e3.yaml): a campaign's engines and runs, in the order run.py runs them, and a time estimate. CPU only, no
SGLang; from the repository root:
    python3 -m agentic_prefill.e3.plan <campaign> [--config agentic_prefill/e3/e3.yaml] [--pilot <pilot.json>]

An engine is one SGLang start: a layout, a batching mode, an alignment policy at one setting, and a chunk size c, all
launch flags. Its chunk budget per replica is c in both modes (--chunked-prefill-size d c): a separate engine's
prefill-only batch holds a chunk of up to c tokens; a mixed engine's batch counts its running decodes against the same
budget (v0.5.22 schedule_policy.py:623-624), so its chunk holds c - B_r tokens, Sarathi-Serve's token budget (the
budget P1 and P2 gave the Sarathi load, configs/engine.yaml). An engine's arm is <batching>-<alignment label>.

A run is one load λ (sessions per second) and one seed on its engine (sessions.py draws the sessions). Its λ comes from
the campaign's `loads`:
- rates: the λ listed;
- knee_factors (from: pilot): factor x the knee of pilot.json (the pilot campaign's, in the same results directory),
  resolved when the campaign starts (resolve_rates); the plan names its runs by factor (L0.6-s0);
- search (the pilot): no fixed runs; run.py doubles or halves λ from search.start until the strict target's attainment
  crosses analysis.attainment, then bisects (metrics.search_next).
Within an engine the runs go by λ, then by seed.
"""
import argparse
import copy
import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent / "e3.yaml"
REPOSITORY = Path(__file__).resolve().parents[2]
FILE_FLAGS = ("tcp_slo_cost_model",)   # launch flags naming a file, relative to the repository in e3.yaml
BATCHING_MODES = ("separate", "mixed")
GRID_KEYS = ("layouts", "batching", "alignments", "chunk_tokens", "seeds", "loads")
OPTIONAL_KEYS = ("arms", "exclude", "pacing", "checks", "reference_arm")
PILOT_FILE = "pilot.json"


@dataclass(frozen=True)
class EngineSpec:
    """One SGLang start of a campaign."""
    name: str                     # <layout>-<batching>-<alignment label>-c<c>, e.g. S-D4-mixed-atom-f0.9-t200-c512
    layout: str
    attn_dp_size: int             # d
    tp_size: int
    ep_size: int
    batching: str
    alignment: str                # none, sglang, atom, work_aware, tcp_slo
    setting: tuple                # the alignment's setting, ((key, value), ...)
    alignment_flags: tuple        # its launch flags, ((flag, value), ...)
    chunk_tokens: int             # c, the per-replica chunk budget

    @property
    def attn_tp_size(self) -> int:
        return self.tp_size // self.attn_dp_size

    @property
    def arm(self) -> str:
        return self.name[len(self.layout) + 1:self.name.rindex("-c")]

    @property
    def chunk_budget_per_replica(self) -> int:
        return self.chunk_tokens

    def load_flags(self) -> dict:
        """The launch flags of this engine over e3.yaml's engine.server_flags: --chunked-prefill-size is global and
        divided by attn_dp_size per replica (arg_groups/parallel_hook.py:314-323)."""
        return {"chunked_prefill_size": self.attn_dp_size * self.chunk_tokens,
                "enable_mixed_chunk": self.batching == "mixed", **dict(self.alignment_flags)}


@dataclass(frozen=True)
class RunSpec:
    name: str                     # L<factor>-s<seed>, r<rate>-s<seed>
    engine: str
    seed: int
    rate: float | None            # λ, sessions/s; None until resolve_rates (knee_factors)
    load_factor: float | None     # the knee's factor, knee_factors only
    warmup_s: float
    measured_s: float
    drain_s: float
    warmup_mode: str              # reference or closed


@dataclass
class Plan:
    campaign: str
    config: dict                  # e3.yaml with the campaign's grid, pacing and checks resolved
    engines: list[EngineSpec]
    runs: dict[str, list[RunSpec]] = field(default_factory=dict)   # engine name → its runs (empty for a search)

    @property
    def loads(self) -> dict:
        return self.config["grid"]["loads"]

    @property
    def is_search(self) -> bool:
        return "search" in self.loads

    @property
    def from_pilot(self) -> bool:
        return self.loads.get("from") == "pilot"


def read_config(path: Path = DEFAULT_CONFIG) -> dict:
    return yaml.safe_load(path.read_text())


def campaign_config(config: dict, campaign: str) -> dict:
    """e3.yaml with the campaign's grid under `grid`, its pacing and reference arm in place of the general ones and its
    checks under `checks`."""
    assert campaign in config["campaigns"], (campaign, "not in", list(config["campaigns"]))
    resolved = copy.deepcopy(config)
    overrides = copy.deepcopy(config["campaigns"][campaign])
    resolved["pacing"].update(overrides.pop("pacing", {}))
    resolved["checks"] = overrides.pop("checks", {})
    resolved["arms"] = overrides.pop("arms", None)
    resolved["exclude"] = overrides.pop("exclude", [])
    resolved["analysis"]["reference_arm"] = reference_arm(config, campaign)
    overrides.pop("reference_arm", None)
    assert set(overrides) == set(GRID_KEYS), (campaign, sorted(overrides), "expected", sorted(GRID_KEYS))
    loads = overrides["loads"]
    assert sum(key in loads for key in ("rates", "knee_factors", "search")) == 1, (campaign, loads)
    assert "knee_factors" not in loads or loads.get("from") == "pilot", (campaign, loads)
    assert resolved["pacing"]["warmup_mode"] in ("reference", "closed"), resolved["pacing"]["warmup_mode"]
    resolved["grid"] = overrides
    resolved["campaign"] = campaign
    return resolved


def reference_arm(config: dict, campaign: str) -> str:
    """The arm the campaign's others are compared with: its own `reference_arm`, else the analysis's."""
    return config["campaigns"].get(campaign, {}).get("reference_arm", config["analysis"]["reference_arm"])


def alignment_label(config: dict, alignment: str, setting: dict) -> str:
    """The alignment and its setting's values (e3.yaml alignments' label), e.g. atom-f0.9-t200."""
    labels = config["alignments"][alignment].get("label", {})
    assert set(setting) == set(labels), (alignment, sorted(setting), "expected the keys", sorted(labels))
    return "-".join([alignment.replace("_", "")] + [f"{labels[key]}{setting[key]:g}" for key in labels])


def alignment_flags(config: dict, alignment: str, setting: dict) -> dict:
    entry = config["alignments"][alignment]
    flags = {**entry["flags"], **{entry["setting_flags"][key]: value for key, value in setting.items()}}
    return {flag: str(REPOSITORY / value) if flag in FILE_FLAGS else value for flag, value in flags.items()}


def excluded_by(spec: EngineSpec, entry: dict) -> bool:
    """Whether an entry of a campaign's `exclude` names the engine: {key: [values]} on layout, batching, alignment,
    chunk_tokens and the alignment's setting keys, the engine's value being listed for every one of them."""
    values = {"layout": spec.layout, "batching": spec.batching, "alignment": spec.alignment,
              "chunk_tokens": spec.chunk_tokens, **dict(spec.setting)}
    return all(key in values and values[key] in listed for key, listed in entry.items())


def engine_specs(config: dict) -> list[EngineSpec]:
    """The campaign's engines: per c, batching, alignment and setting, those of `arms` only if the campaign lists
    some, without those its `exclude` names. Fails if an entry of `exclude` names none."""
    grid, engines = config["grid"], []
    for layout in grid["layouts"]:
        flags = config["layouts"][layout]
        assert flags["tp_size"] % flags["attn_dp_size"] == 0, (layout, flags)
        for chunk_tokens in grid["chunk_tokens"]:
            for batching in grid["batching"]:
                assert batching in BATCHING_MODES, batching
                for alignment, settings in grid["alignments"].items():
                    assert alignment in config["alignments"], (alignment, "not in e3.yaml alignments")
                    if config["arms"] is not None and f"{batching}-{alignment}" not in config["arms"]:
                        continue
                    for setting in settings:
                        label = alignment_label(config, alignment, setting)
                        engines.append(EngineSpec(
                            name=f"{layout}-{batching}-{label}-c{chunk_tokens}", layout=layout,
                            attn_dp_size=flags["attn_dp_size"], tp_size=flags["tp_size"], ep_size=flags["ep_size"],
                            batching=batching, alignment=alignment, setting=tuple(sorted(setting.items())),
                            alignment_flags=tuple(alignment_flags(config, alignment, setting).items()),
                            chunk_tokens=chunk_tokens))
    assert len({spec.name for spec in engines}) == len(engines), [spec.name for spec in engines]
    for entry in config["exclude"]:
        assert any(excluded_by(spec, entry) for spec in engines), (config["campaign"], entry, "excludes no engine")
    return [spec for spec in engines if not any(excluded_by(spec, entry) for entry in config["exclude"])]


def run_name(rate: float | None, load_factor: float | None, seed: int) -> str:
    return f"L{load_factor:g}-s{seed}" if load_factor is not None else f"r{rate:.4g}-s{seed}"


def make_run(config: dict, spec: EngineSpec, seed: int, rate: float | None, load_factor: float | None) -> RunSpec:
    pacing = config["pacing"]
    return RunSpec(name=run_name(rate, load_factor, seed), engine=spec.name, seed=seed, rate=rate,
                   load_factor=load_factor, warmup_s=pacing["warmup_s"], measured_s=pacing["measured_s"],
                   drain_s=pacing["drain_s"], warmup_mode=pacing["warmup_mode"])


def plan(config: dict, campaign: str) -> Plan:
    """The campaign's engines and runs (module docstring); knee_factors runs have rate None until resolve_rates."""
    config = campaign_config(config, campaign)
    grid, loads = config["grid"], config["grid"]["loads"]
    result = Plan(campaign, config, engine_specs(config))
    for spec in result.engines:
        if "search" in loads:
            result.runs[spec.name] = []
        elif "rates" in loads:
            result.runs[spec.name] = [make_run(config, spec, seed, rate, None)
                                      for rate in sorted(loads["rates"]) for seed in grid["seeds"]]
        else:
            result.runs[spec.name] = [make_run(config, spec, seed, None, factor)
                                      for factor in sorted(loads["knee_factors"]) for seed in grid["seeds"]]
    return result


def read_pilot(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def resolve_rates(result: Plan, pilot: dict) -> None:
    """Set each knee_factors run's λ to its factor x pilot.json's knee, and the reference schedule's turn times to the
    pilot's (e3.yaml pacing). Fails if the pilot found no knee."""
    assert pilot.get("knee_rate") is not None, ("pilot.json has no knee: the pilot's attainment never crossed",
                                                pilot.get("search_outcome"))
    for name, runs in result.runs.items():
        result.runs[name] = [RunSpec(**{**run.__dict__, "rate": run.load_factor * pilot["knee_rate"]}) for run in runs]
    for key in ("reference_ttft_s", "reference_tpot_s"):
        if pilot.get(key) is not None:
            result.config["pacing"][key] = pilot[key]


def lowest_rate(result: Plan) -> float | None:
    """The campaign's lowest λ, its engine warm-up's: the least listed or resolved, the search's start."""
    if result.is_search:
        return result.loads["search"]["start"]
    rates = [run.rate for runs in result.runs.values() for run in runs if run.rate is not None]
    return min(rates) if rates else None


def estimate_s(result: Plan) -> dict[str, float]:
    """Seconds per engine: its start, its warm-up and probe, and per run its warm-up, window and overhead; a search
    engine counts 4 + bisection_steps runs."""
    config, estimates, pacing = result.config, result.config["estimates"], result.config["pacing"]
    run_s = pacing["warmup_s"] + pacing["measured_s"] + estimates["run_overhead_s"]
    per_engine = estimates["engine_start_s"] + pacing["engine_warmup_s"] + 30
    if result.is_search:
        runs = 4 + result.loads["search"]["bisection_steps"]
        return {spec.name: per_engine + runs * run_s for spec in result.engines}
    return {spec.name: per_engine + len(result.runs[spec.name]) * run_s for spec in result.engines}


def describe(result: Plan, pilot: dict | None = None) -> str:
    """The plan: per engine its flags and runs, and the estimate."""
    config, grid, loads = result.config, result.config["grid"], result.loads
    seconds = estimate_s(result)
    pacing, workload = config["pacing"], config["workload"]
    lines = [f"E3 campaign '{result.campaign}': {len(result.engines)} engines, "
             + (f"a λ search per engine (start {loads['search']['start']}/s, x{loads['search']['factor']} until the "
                f"strict target's attainment crosses {config['analysis']['attainment']}, then "
                f"{loads['search']['bisection_steps']} bisections)" if result.is_search
                else f"{sum(len(runs) for runs in result.runs.values())} runs"),
             f"workload: TraceLab sessions, warm prefix {workload['warm_prefix_tokens']:,}, P <= "
             f"{workload['max_new_tokens']:,}, K <= {workload['max_cached_tokens']:,}, O <= "
             f"{workload['max_output_tokens']:,}; sessions pinned round robin; seeds {grid['seeds']}",
             f"pacing: warm-up {pacing['warmup_s']:g} s ({pacing['warmup_mode']}), measured {pacing['measured_s']:g} s, "
             f"drain <= {pacing['drain_s']:g} s; engine warm-up {pacing['engine_warmup_s']:g} s"]
    if result.from_pilot:
        if pilot is None:
            lines.append(f"loads: {loads['knee_factors']} x the pilot's knee (pilot.json not found yet; the estimate "
                         f"assumes nothing about λ)")
        else:
            lines.append(f"loads: {loads['knee_factors']} x the pilot's knee {pilot['knee_rate']:.4g}/s = "
                         + ", ".join(f"{factor * pilot['knee_rate']:.4g}" for factor in loads["knee_factors"])
                         + f" sessions/s; reference TTFT {pacing['reference_ttft_s']:.3g} s, TPOT "
                           f"{pacing['reference_tpot_s'] * 1000:.3g} ms (pilot.json)")
    elif "rates" in loads:
        lines.append(f"loads: λ {loads['rates']} sessions/s")
    lines.append("")
    for spec in result.engines:
        flags = spec.load_flags()
        lines.append(f"{spec.name}: (d, t, e) = ({spec.attn_dp_size}, {spec.attn_tp_size}, {spec.ep_size}), arm "
                     f"{spec.arm}, chunk budget {spec.chunk_tokens}/replica (--chunked-prefill-size "
                     f"{flags['chunked_prefill_size']}" + (", --enable-mixed-chunk" if flags["enable_mixed_chunk"] else "")
                     + "".join(f", --{flag.replace('_', '-')}" + ("" if value is True else f" {value}")
                               for flag, value in spec.alignment_flags)
                     + f"), ~{seconds[spec.name] / 60:.0f} min")
        for run in result.runs[spec.name]:
            lines.append(f"    {run.name}: λ {'-' if run.rate is None else f'{run.rate:.4g}'} sessions/s, seed {run.seed}")
    lines += ["", f"estimate: {sum(seconds.values()) / 3600:.1f} h (e3.yaml estimates; the first engine start adds "
                  "~10 min of JIT compiles)"]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("campaign")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--pilot", type=Path, help="a pilot.json, to resolve a knee_factors campaign's loads")
    arguments = parser.parse_args()
    campaign_plan = plan(read_config(arguments.config), arguments.campaign)
    pilot_data = read_pilot(arguments.pilot) if arguments.pilot else None
    if pilot_data is not None and campaign_plan.from_pilot:
        resolve_rates(campaign_plan, pilot_data)
    print(describe(campaign_plan, pilot_data))
