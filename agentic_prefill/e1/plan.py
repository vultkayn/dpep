"""E1's plan (e1.yaml): a campaign's engines and runs, in the order run.py runs them, the KV each engine's active
replica needs, and a time estimate. CPU only, no SGLang; from the repository root:
    python3 -m agentic_prefill.e1.plan <campaign> [--config agentic_prefill/e1/e1.yaml]

An engine is one SGLang start (e2/plan.py EngineSpec): a layout, a batching mode and a chunk size c, since the
per-replica chunk budget is a launch flag; a mixed engine also fixes B, since SGLang counts the running decodes
against a mixed batch's budget (c + B leaves exactly c prefill tokens), while a separate engine runs every B. Its
runs share it, each with a fresh population of B decodes at K_d on the active replica (none on the others):
- an injection run places `injections_per_run` append-prefills of P new tokens after K cached ones, the first after
  the baseline's decode-only forwards, each next one period = n + gap forwards later (n = ceil(P / c) chunk
  forwards, one chunk per forward, then gap_iterations decode-only forwards);
- a phantom run (the protocol's control for reading cached KV) places `phantoms_per_run` phantom decodes, each one
  more decode of context K beside the B: a mock prefix of K - 1 tokens, one new token, and max_new_tokens L = 1 +
  phantom_settle_iterations + phantom_iterations, so that it ends by itself; period = L + gap. A phantom's runs go
  on the first engine that runs its B (batching and c do not matter to a decode);
- an engine's warm-up run comes first: server_warmup_injections injections at its largest (P, K), not measured.
Within an engine the runs go by (B, K_d), then the injection runs by (P, K), then the phantom runs by K.
"""
import argparse
import copy
import math
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from agentic_prefill.e2.plan import BATCHING_MODES, CLIP_MAX_NEW_TOKENS, EngineSpec

DEFAULT_CONFIG = Path(__file__).resolve().parent / "e1.yaml"
GRID_KEYS = ("layouts", "batching", "chunk_tokens", "decodes", "decode_context_tokens", "new_tokens", "cached_tokens",
             "phantom_cached_tokens", "injections_per_run")
KINDS = ("injection", "phantom", "warmup")
POPULATION_MARGIN_ITERATIONS = 128   # the population's output beyond the run's planned forwards: the send lead
                                     # (send_lead_s over the step time, ~20-80 forwards), admission, the abort


@dataclass(frozen=True)
class RunSpec:
    """One run on an engine: a fresh population on the active replica, its events, its abort."""
    name: str                    # P<P>-K<K>-B<B>-Kd<K_d>, phantom-K<K>-B<B>-Kd<K_d>, or warmup
    engine: str
    kind: str                    # injection, phantom or warmup (injections, not measured)
    decodes: int                 # B, on the active replica
    decode_context_tokens: int   # K_d at the run's start
    new_tokens: int              # P; 0 for a phantom
    cached_tokens: int           # K
    chunks_per_prefill: int      # n = ceil(P / c); 0 for a phantom
    events: int                  # its injections or phantoms
    period: int                  # forwards from one event's target forward to the next's
    phantom_max_new_tokens: int  # L; 0 for an injection run
    settle_iterations: int
    baseline_iterations: int
    tail_iterations: int
    population_max_new_tokens: int

    @property
    def warmup(self) -> bool:
        return self.kind == "warmup"


@dataclass
class Plan:
    campaign: str
    config: dict                 # e1.yaml with the campaign's grid and pacing resolved
    engines: list[EngineSpec]
    runs: dict[str, list[RunSpec]] = field(default_factory=dict)   # engine name → its runs in order, warm-up first


def read_config(path: Path = DEFAULT_CONFIG) -> dict:
    return yaml.safe_load(path.read_text())


def campaign_config(config: dict, campaign: str) -> dict:
    """e1.yaml with the campaign's grid under `grid`, its pacing overrides applied and its prefill_graph: absent,
    SGLang's own graphs, the largest of which is below a full mixed chunk's c + B tokens, so that every full chunk runs
    eagerly; `chunks`, a graph for each token count that the campaign's chunk forwards run (chunk_forward_tokens)."""
    assert campaign in config["campaigns"], (campaign, "not in", list(config["campaigns"]))
    resolved = copy.deepcopy(config)
    overrides = copy.deepcopy(config["campaigns"][campaign])
    resolved["pacing"].update(overrides.pop("pacing", {}))
    resolved["prefill_graph"] = overrides.pop("prefill_graph", None)
    assert resolved["prefill_graph"] in (None, "chunks"), (campaign, resolved["prefill_graph"])
    assert set(overrides) == set(GRID_KEYS), (campaign, sorted(overrides), "expected", sorted(GRID_KEYS))
    resolved["grid"] = overrides
    resolved["campaign"] = campaign
    return resolved


def chunk_split(new_tokens: int, chunk_tokens: int) -> list[int]:
    """The chunks of a prefill of new_tokens at a budget of chunk_tokens: full chunks, then the rest."""
    return [min(chunk_tokens, new_tokens - start) for start in range(0, new_tokens, chunk_tokens)]


def chunk_forward_tokens(config: dict, chunk_tokens: int, ride_along: int) -> tuple[int, ...]:
    """The token counts of the active replica's chunk forwards over the grid's P: each chunk and the decodes that ride
    along with it (B in a mixed engine, 0 in a separate one)."""
    return tuple(sorted({size + ride_along for new_tokens in config["grid"]["new_tokens"]
                         for size in chunk_split(new_tokens, chunk_tokens)}))


def engine_name(layout: str, batching: str, chunk_tokens: int, decodes: int) -> str:
    return f"{layout}-mixed-c{chunk_tokens}-B{decodes}" if batching == "mixed" else f"{layout}-separate-c{chunk_tokens}"


def engine_specs(config: dict) -> list[EngineSpec]:
    """The campaign's engines: per layout, batching and c, and for mixed batching per B (decodes_per_replica; 0 for a
    separate engine, whose chunk budget is c whatever B)."""
    grid = config["grid"]
    engines = []
    for layout in grid["layouts"]:
        flags = config["layouts"][layout]
        assert flags["tp_size"] % flags["attn_dp_size"] == 0, (layout, flags)
        assert 0 <= config["active_rank"] < flags["attn_dp_size"], (config["active_rank"], layout)
        for batching in grid["batching"]:
            assert batching in BATCHING_MODES, batching
            for chunk_tokens in grid["chunk_tokens"]:
                for decodes in grid["decodes"] if batching == "mixed" else [0]:
                    engines.append(EngineSpec(
                        name=engine_name(layout, batching, chunk_tokens, decodes), layout=layout,
                        attn_dp_size=flags["attn_dp_size"], tp_size=flags["tp_size"], ep_size=flags["ep_size"],
                        batching=batching, chunk_tokens=chunk_tokens, decodes_per_replica=decodes,
                        prefill_graph_tokens=(chunk_forward_tokens(config, chunk_tokens, decodes)
                                              if config["prefill_graph"] == "chunks" else None)))
    return engines


def engine_decodes(config: dict, spec: EngineSpec) -> list[int]:
    """The B values an engine runs: its own if mixed, every B of the grid if separate."""
    return [spec.decodes_per_replica] if spec.batching == "mixed" else list(config["grid"]["decodes"])


def make_run(config: dict, spec: EngineSpec, kind: str, decodes: int, decode_context_tokens: int, new_tokens: int,
             cached_tokens: int) -> RunSpec:
    pacing = config["pacing"]
    assert kind in KINDS, kind
    if kind == "phantom":
        assert cached_tokens >= 2, ("a phantom decode needs a context of at least 2 tokens", cached_tokens)
        chunks, max_new = 0, 1 + pacing["phantom_settle_iterations"] + pacing["phantom_iterations"]
        events, period = pacing["phantoms_per_run"], max_new + pacing["gap_iterations"]
        name = f"phantom-K{cached_tokens}-B{decodes}-Kd{decode_context_tokens}"
    else:
        chunks, max_new = len(chunk_split(new_tokens, spec.chunk_tokens)), 0
        events = pacing["server_warmup_injections"] if kind == "warmup" else config["grid"]["injections_per_run"]
        period = chunks + pacing["gap_iterations"]
        name = "warmup" if kind == "warmup" else f"P{new_tokens}-K{cached_tokens}-B{decodes}-Kd{decode_context_tokens}"
    population_max_new_tokens = (pacing["settle_iterations"] + pacing["baseline_iterations"] + events * period
                                 + pacing["tail_iterations"] + POPULATION_MARGIN_ITERATIONS)
    assert population_max_new_tokens <= CLIP_MAX_NEW_TOKENS, (name, spec.name, population_max_new_tokens,
                                                             "population outlives SGLang's reservation: fewer events")
    return RunSpec(name=name, engine=spec.name, kind=kind, decodes=decodes, decode_context_tokens=decode_context_tokens,
                   new_tokens=new_tokens if kind != "phantom" else 0, cached_tokens=cached_tokens,
                   chunks_per_prefill=chunks, events=events, period=period, phantom_max_new_tokens=max_new,
                   settle_iterations=pacing["settle_iterations"], baseline_iterations=pacing["baseline_iterations"],
                   tail_iterations=pacing["tail_iterations"], population_max_new_tokens=population_max_new_tokens)


def plan(config: dict, campaign: str) -> Plan:
    """The campaign's engines and runs (module docstring)."""
    config = campaign_config(config, campaign)
    grid = config["grid"]
    result = Plan(campaign, config, engine_specs(config))
    phantom_engine = {}   # (B, K_d) → the first engine that runs B
    for spec in result.engines:
        for decodes in engine_decodes(config, spec):
            for decode_context in grid["decode_context_tokens"]:
                phantom_engine.setdefault((decodes, decode_context), spec.name)
    for spec in result.engines:
        runs = []
        for decodes in engine_decodes(config, spec):
            for decode_context in sorted(grid["decode_context_tokens"]):
                runs += [make_run(config, spec, "injection", decodes, decode_context, new_tokens, cached_tokens)
                         for new_tokens in sorted(grid["new_tokens"]) for cached_tokens in sorted(grid["cached_tokens"])]
                if phantom_engine[(decodes, decode_context)] == spec.name:
                    runs += [make_run(config, spec, "phantom", decodes, decode_context, 0, cached_tokens)
                             for cached_tokens in sorted(grid["phantom_cached_tokens"])]
        if runs and config["pacing"]["server_warmup_injections"]:
            first = runs[0]
            runs.insert(0, make_run(config, spec, "warmup", first.decodes, first.decode_context_tokens,
                                    max(grid["new_tokens"]), max(grid["cached_tokens"])))
        result.runs[spec.name] = runs
    result.engines = [spec for spec in result.engines if result.runs[spec.name]]
    return result


def run_capacity_tokens(run: RunSpec) -> int:
    """The KV tokens the active replica's pool must hold for one run, as SGLang's admission counts them (v0.5.22
    prefill_budget.py:91-129, schedule_policy.py:642-649, 754-763, 1348-1353; e2/plan.py capacity_tokens): every
    decode's context and remaining output (ignore_eos, reserved whole), the running batch, then one injection's
    context, new tokens and output, or one phantom's context and output, and one page."""
    population = run.decodes * (run.decode_context_tokens + run.population_max_new_tokens) + run.decodes
    event = (run.cached_tokens + run.phantom_max_new_tokens if run.kind == "phantom"
             else run.cached_tokens + run.new_tokens + 1)
    return population + event + 1


def capacity_tokens(runs: list[RunSpec]) -> int:
    """The active replica's KV need for an engine's most demanding run."""
    return max(run_capacity_tokens(run) for run in runs)


def mem_fraction_static(config: dict, spec: EngineSpec) -> float | None:
    """The engine's --mem-fraction-static: e1.yaml's engine.mem_fraction_static_by_engine for it, else
    engine.mem_fraction_static; None leaves SGLang's own (e2/plan.py's rule, which e2/run.py engine_configs applies)."""
    by_engine = config["engine"].get("mem_fraction_static_by_engine") or {}
    return by_engine.get(spec.name, config["engine"]["mem_fraction_static"])


def run_forwards(run: RunSpec) -> int:
    return run.settle_iterations + run.baseline_iterations + run.events * run.period + run.tail_iterations


def estimate_s(config: dict, result: Plan) -> dict[str, float]:
    """Seconds per engine: its start, then each run's forwards at estimates.iteration_s, its prefilled tokens at
    estimates.prefill_token_s, and run_overhead_s."""
    estimates = config["estimates"]
    return {spec.name: estimates["engine_start_s"] + sum(
        run_forwards(run) * estimates["iteration_s"] + run.events * run.new_tokens * estimates["prefill_token_s"]
        + estimates["run_overhead_s"] for run in result.runs[spec.name]) for spec in result.engines}


def describe(result: Plan) -> str:
    """The plan: per engine its flags, KV need and runs, and the estimate."""
    config, grid = result.config, result.config["grid"]
    seconds = estimate_s(config, result)
    measured = [run for runs in result.runs.values() for run in runs if not run.warmup]
    lines = [f"E1 campaign '{result.campaign}': {len(result.engines)} engines, {len(measured)} measured runs "
             f"({sum(run.kind == 'injection' for run in measured)} injection, "
             f"{sum(run.kind == 'phantom' for run in measured)} phantom); replica {config['active_rank']} active, the "
             "others idle",
             f"grid: c {grid['chunk_tokens']}, B {grid['decodes']}, K_d {grid['decode_context_tokens']}, "
             f"P {grid['new_tokens']}, K {grid['cached_tokens']}, phantom K {grid['phantom_cached_tokens']}, "
             f"{grid['injections_per_run']} injections per run", ""]
    for spec in result.engines:
        runs = result.runs[spec.name]
        fraction = mem_fraction_static(config, spec)
        lines.append(f"{spec.name}: (d, t, e) = ({spec.attn_dp_size}, {spec.attn_tp_size}, {spec.ep_size}), chunk budget "
                     f"{spec.chunk_budget_per_replica}/replica (--chunked-prefill-size "
                     f"{spec.load_flags()['chunked_prefill_size']}), KV need {capacity_tokens(runs):,} tokens on the "
                     "active replica" + (f" (mem_fraction_static {fraction})" if fraction is not None else "")
                     + f", ~{seconds[spec.name] / 60:.0f} min")
        for run in runs:
            detail = (f"{run.events} phantoms of L = {run.phantom_max_new_tokens}" if run.kind == "phantom"
                      else f"{run.events} injections of n = {run.chunks_per_prefill} chunks")
            lines.append(f"    {run.name}{' (not measured)' if run.warmup else ''}: {detail}, period {run.period}, "
                         f"~{run_forwards(run)} forwards, population max_new_tokens {run.population_max_new_tokens}")
    lines += ["", f"estimate: {sum(seconds.values()) / 3600:.1f} h (e1.yaml estimates; the first engine start adds "
                  "~10 min of JIT compiles)"]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("campaign")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    arguments = parser.parse_args()
    print(describe(plan(read_config(arguments.config), arguments.campaign)))
