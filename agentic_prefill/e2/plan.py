"""E2's plan (e2.yaml): a campaign's engines and runs, in the order run.py runs them, the cells it skips and why,
the population and KV sizes each run needs, and a time estimate. CPU only, no SGLang; from the repository root:
    python3 -m agentic_prefill.e2.plan <campaign> [--config agentic_prefill/e2/e2.yaml]

An engine is one SGLang start: a layout (d, t, e), a batching mode and a chunk size c, since the per-replica chunk
budget is a launch flag. Its runs share it: each interval M, arm and repeat starts a fresh decode population, places
the injections, and aborts the population. Within an engine the runs go repeat by repeat, M by M, the two arms in
alternating order (aligned first on even repeats), so that a drift of the engine does not favour one arm.

Iteration bookkeeping of a run, in forwards (the step log's forward_ct): the population runs, settles for
settle_iterations, then round k (k = 0 ...) places replica r's injection at forward base + k M + o_r, o_r = 0
(aligned) or r M / d (staggered). Rounds 0 .. warmup_rounds - 1 are discarded; the measured window is the next
measured_rounds x M forwards, from the first measured round's base, whole periods of both arms; traced runs then
add the rounds of a profile window of min(M + 4, max_traced_iterations) forwards, from the forward after the
measured window: one period and the start of the next.
"""
import argparse
import copy
import math
from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent / "e2.yaml"
ARMS = ("aligned", "staggered")
BATCHING_MODES = ("mixed", "separate")
GRID_KEYS = ("layouts", "chunk_tokens", "interval_iterations", "arms", "batching", "repeats")
CLIP_MAX_NEW_TOKENS = 4096   # SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION (v0.5.22 schedule_policy.py:82): admission reserves
                             # at most this many output tokens per running request, so a longer population would be
                             # under-reserved and could be retracted
POPULATION_MARGIN_ITERATIONS = 128   # the population's output beyond the run's forwards: send leads, admission, abort


@dataclass(frozen=True)
class EngineSpec:
    """One SGLang start of a campaign."""
    name: str                  # <layout>-<batching>-c<chunk>, e.g. S-D4-mixed-c512
    layout: str
    attn_dp_size: int          # d
    tp_size: int
    ep_size: int
    batching: str
    chunk_tokens: int          # c: the prefill tokens of one chunk
    decodes_per_replica: int   # B_r
    prefill_graph_tokens: tuple[int, ...] | None = None   # the token counts whose prefill CUDA graph SGLang captures:
                               # None: SGLang's own list; empty: no prefill graph, every chunk forward runs eagerly

    @property
    def attn_tp_size(self) -> int:
        return self.tp_size // self.attn_dp_size

    @property
    def chunk_budget_per_replica(self) -> int:
        """SGLang's per-replica chunk budget: a mixed batch counts its running decodes against it (v0.5.22
        schedule_policy.py:623-624), so c + B_r leaves exactly c prefill tokens; a separate batch holds the chunk
        alone."""
        return self.chunk_tokens + (self.decodes_per_replica if self.batching == "mixed" else 0)

    def load_flags(self) -> dict:
        """The launch flags of this engine over e2.yaml's engine.server_flags: --chunked-prefill-size is global and
        divided by attn_dp_size per replica (arg_groups/parallel_hook.py:314-323)."""
        flags = {"chunked_prefill_size": self.attn_dp_size * self.chunk_budget_per_replica,
                 "enable_mixed_chunk": self.batching == "mixed"}
        if self.prefill_graph_tokens:
            flags["cuda_graph_bs_prefill"] = list(self.prefill_graph_tokens)
        elif self.prefill_graph_tokens is not None:
            flags["disable_prefill_cuda_graph"] = True
        return flags


@dataclass(frozen=True)
class RunSpec:
    """One run on an engine: a fresh population, its rounds of injections, its abort."""
    name: str                  # M<interval>-<arm>-r<repeat>, or warmup-<arm>
    engine: str
    interval: int              # M
    arm: str
    repeat: int                # -1 for an engine's warm-up runs
    offsets: tuple[int, ...]   # o_r per replica
    chunks_per_prefill: int    # n = ceil(P / c)
    warmup_rounds: int
    measured_rounds: int
    traced_rounds: int
    traced_iterations: int     # 0: no profile window
    settle_iterations: int
    tail_iterations: int
    population_max_new_tokens: int
    warmup: bool = False       # an engine's warm-up run: recorded, never measured

    @property
    def rounds(self) -> int:
        return self.warmup_rounds + self.measured_rounds + self.traced_rounds

    @property
    def measured_iterations(self) -> int:
        return self.measured_rounds * self.interval

    def window(self, base_forward_ct: int) -> tuple[int, int]:
        """The measured forwards, first and last included, of a run whose round 0 starts at base_forward_ct."""
        first = base_forward_ct + self.warmup_rounds * self.interval
        return first, first + self.measured_iterations - 1

    def traced_window(self, base_forward_ct: int) -> tuple[int, int] | None:
        """The profiled forwards, first and last included: from the first traced round's base, the forward after
        the measured window, so that the profiler's start leaves the measured forwards alone."""
        if not self.traced_iterations:
            return None
        first = base_forward_ct + (self.warmup_rounds + self.measured_rounds) * self.interval
        return first, first + self.traced_iterations - 1


@dataclass
class Plan:
    campaign: str
    config: dict               # e2.yaml with the campaign's grid and pacing resolved
    engines: list[EngineSpec]
    runs: dict[str, list[RunSpec]]          # engine name → its runs in order, warm-up runs first
    skipped: list[dict] = field(default_factory=list)   # {engine, interval, reason}


def read_config(path: Path = DEFAULT_CONFIG) -> dict:
    return yaml.safe_load(path.read_text())


def campaign_config(config: dict, campaign: str) -> dict:
    """e2.yaml with the campaign's grid under `grid`, its pacing overrides applied and its prefill_graph: absent,
    SGLang's own graphs; `none`, every chunk forward eager in both arms. SGLang's own do not treat the arms alike on
    a model with recurrent states: a replica that only decodes while another runs a chunk refuses the prefill graph
    there (dp_attn.py _local_prefill_cuda_graph_vote), so the staggered arm's chunks are all eager while the aligned
    arm's can replay a graph."""
    assert campaign in config["campaigns"], (campaign, "not in", list(config["campaigns"]))
    resolved = copy.deepcopy(config)
    overrides = copy.deepcopy(config["campaigns"][campaign])
    resolved["pacing"].update(overrides.pop("pacing", {}))
    resolved["prefill_graph"] = overrides.pop("prefill_graph", None)
    assert resolved["prefill_graph"] in (None, "none"), (campaign, resolved["prefill_graph"])
    assert set(overrides) == set(GRID_KEYS), (campaign, sorted(overrides), "expected", sorted(GRID_KEYS))
    resolved["grid"] = overrides
    resolved["campaign"] = campaign
    return resolved


def chunks_per_prefill(new_tokens: int, chunk_tokens: int) -> int:
    return math.ceil(new_tokens / chunk_tokens)


def replica_offsets(arm: str, attn_dp_size: int, interval: int) -> tuple[int, ...]:
    """o_r: 0 for every replica (aligned) or r M / d (staggered, M a multiple of d)."""
    assert arm in ARMS, arm
    if arm == "aligned":
        return (0,) * attn_dp_size
    assert interval % attn_dp_size == 0, ("M must be a multiple of d", interval, attn_dp_size)
    return tuple(rank * interval // attn_dp_size for rank in range(attn_dp_size))


def engine_specs(config: dict) -> list[EngineSpec]:
    grid, population = config["grid"], config["population"]
    engines = []
    for layout in grid["layouts"]:
        flags = config["layouts"][layout]
        assert flags["tp_size"] % flags["attn_dp_size"] == 0, (layout, flags)
        for batching in grid["batching"]:
            assert batching in BATCHING_MODES, batching
            for chunk_tokens in grid["chunk_tokens"]:
                attn_tp_size = flags["tp_size"] // flags["attn_dp_size"]
                engines.append(EngineSpec(
                    name=f"{layout}-{batching}-c{chunk_tokens}", layout=layout,
                    attn_dp_size=flags["attn_dp_size"], tp_size=flags["tp_size"], ep_size=flags["ep_size"],
                    batching=batching, chunk_tokens=chunk_tokens,
                    decodes_per_replica=population["decodes_per_gpu"] * attn_tp_size,
                    prefill_graph_tokens=() if config["prefill_graph"] == "none" else None))
    return engines


def make_run(config: dict, engine: EngineSpec, interval: int, arm: str, repeat: int, warmup: bool) -> RunSpec:
    pacing = config["pacing"]
    traced = not warmup and repeat in pacing["traced_repeats"]
    traced_iterations = min(interval + 4, pacing["max_traced_iterations"]) if traced else 0
    warmup_rounds = pacing["server_warmup_rounds"] if warmup else pacing["warmup_rounds"]
    measured_rounds = 0 if warmup else max(pacing["min_measured_rounds"],
                                           math.ceil(pacing["measured_iterations"] / interval))
    traced_rounds = math.ceil(traced_iterations / interval) if traced else 0   # the rounds placed in the window
    run = RunSpec(
        name=f"warmup-{arm}" if warmup else f"M{interval}-{arm}-r{repeat}", engine=engine.name, interval=interval,
        arm=arm, repeat=-1 if warmup else repeat, offsets=replica_offsets(arm, engine.attn_dp_size, interval),
        chunks_per_prefill=chunks_per_prefill(config["injection"]["new_tokens"], engine.chunk_tokens),
        warmup_rounds=warmup_rounds, measured_rounds=measured_rounds, traced_rounds=traced_rounds,
        traced_iterations=traced_iterations, settle_iterations=pacing["settle_iterations"],
        tail_iterations=pacing["tail_iterations"], population_max_new_tokens=0, warmup=warmup)
    max_new_tokens = (run.settle_iterations + run.rounds * interval + run.chunks_per_prefill + run.tail_iterations
                      + POPULATION_MARGIN_ITERATIONS)
    assert max_new_tokens <= CLIP_MAX_NEW_TOKENS, (run.name, engine.name, max_new_tokens,
                                                   "population outlives SGLang's reservation: fewer measured rounds")
    return RunSpec(**{**run.__dict__, "population_max_new_tokens": max_new_tokens})


def plan(config: dict, campaign: str) -> Plan:
    """The campaign's engines and runs (module docstring)."""
    config = campaign_config(config, campaign)
    grid, pacing = config["grid"], config["pacing"]
    result = Plan(campaign, config, engine_specs(config), {})
    for engine in result.engines:
        chunks = chunks_per_prefill(config["injection"]["new_tokens"], engine.chunk_tokens)
        intervals = []
        for interval in grid["interval_iterations"]:
            if pacing["skip_saturated"] and chunks >= interval:
                result.skipped.append({"engine": engine.name, "interval": interval, "reason":
                                       f"saturated: {chunks} chunk iterations per prefill >= M = {interval}"})
                continue
            intervals.append(interval)
        if not intervals:
            continue
        runs = [make_run(config, engine, min(intervals), arm, -1, warmup=True)
                for arm in grid["arms"]] if pacing["server_warmup_rounds"] else []
        for repeat in range(grid["repeats"]):
            arms = list(grid["arms"]) if repeat % 2 == 0 else list(reversed(grid["arms"]))
            runs += [make_run(config, engine, interval, arm, repeat, warmup=False)
                     for interval in intervals for arm in arms]
        result.runs[engine.name] = runs
    result.engines = [engine for engine in result.engines if engine.name in result.runs]
    return result


def capacity_tokens(config: dict, engine: EngineSpec, runs: list[RunSpec]) -> int:
    """The KV tokens a replica's pool must hold for the engine's most demanding run, as SGLang's admission counts
    them (v0.5.22 prefill_budget.py:91-129, schedule_policy.py:642-649, 754-763, 1348-1353): every decode's
    context and remaining output (ignore_eos, reserved whole), the running batch, the shared context and one
    injection's new tokens and output, one page."""
    injection, population = config["injection"], config["population"]
    max_new_tokens = max(run.population_max_new_tokens for run in runs)
    decodes = engine.decodes_per_replica
    return (decodes * (population["context_tokens"] + max_new_tokens) + decodes
            + injection["cached_tokens"] + injection["new_tokens"] + 1 + 1)


def mem_fraction_static(config: dict, engine: EngineSpec) -> float | None:
    """The engine's --mem-fraction-static: e2.yaml's engine.mem_fraction_static_by_engine for it, else
    engine.mem_fraction_static; None leaves SGLang's own."""
    by_engine = config["engine"].get("mem_fraction_static_by_engine") or {}
    return by_engine.get(engine.name, config["engine"]["mem_fraction_static"])


def estimate_s(config: dict, result: Plan) -> dict[str, float]:
    """Seconds per engine: its start, then each run's forwards at estimates.iteration_s plus run_overhead_s."""
    estimates = config["estimates"]
    seconds = {}
    for engine in result.engines:
        runs = result.runs[engine.name]
        forwards = sum(run.settle_iterations + run.rounds * run.interval + run.tail_iterations for run in runs)
        seconds[engine.name] = (estimates["engine_start_s"] + forwards * estimates["iteration_s"]
                                + len(runs) * estimates["run_overhead_s"])
    return seconds


def describe(result: Plan) -> str:
    """The plan as a table, the skipped cells, and the estimate."""
    config = result.config
    seconds = estimate_s(config, result)
    lines = [f"E2 campaign '{result.campaign}': {len(result.engines)} engines, "
             f"{sum(len(runs) for runs in result.runs.values())} runs "
             f"({sum(1 for runs in result.runs.values() for run in runs if not run.warmup)} measured)",
             f"injection P = {config['injection']['new_tokens']}, K = {config['injection']['cached_tokens']}; "
             f"population {config['population']['decodes_per_gpu']} decodes per GPU at "
             f"{config['population']['context_tokens']} tokens", ""]
    for engine in result.engines:
        runs = result.runs[engine.name]
        measured = [run for run in runs if not run.warmup]
        lines.append(f"{engine.name}: (d, t, e) = ({engine.attn_dp_size}, {engine.attn_tp_size}, {engine.ep_size}), "
                     f"B_r = {engine.decodes_per_replica}, chunk budget {engine.chunk_budget_per_replica}/replica "
                     f"(--chunked-prefill-size {engine.load_flags()['chunked_prefill_size']}), "
                     f"KV need {capacity_tokens(config, engine, runs):,} tokens/replica"
                     + (f" (mem_fraction_static {fraction})" if (fraction := mem_fraction_static(config, engine))
                        is not None else "") + f", ~{seconds[engine.name] / 60:.0f} min")
        for interval in sorted({run.interval for run in measured}):
            sample = next(run for run in measured if run.interval == interval)
            lines.append(f"    M = {interval:>3}: n = {sample.chunks_per_prefill} chunks/prefill, "
                         f"{sample.measured_rounds} measured rounds ({sample.measured_iterations} forwards), "
                         f"population max_new_tokens {sample.population_max_new_tokens}, "
                         f"{sum(1 for run in measured if run.interval == interval)} runs")
    if result.skipped:
        lines += ["", "skipped:"] + [f"    {cell['engine']} M = {cell['interval']}: {cell['reason']}"
                                      for cell in result.skipped]
    total_h = sum(seconds.values()) / 3600
    lines += ["", f"estimate: {total_h:.1f} h (estimates.iteration_s = {config['estimates']['iteration_s']} s; the "
                  "first engine start adds ~10 min of JIT compiles)"]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("campaign")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    arguments = parser.parse_args()
    print(describe(plan(read_config(arguments.config), arguments.campaign)))
