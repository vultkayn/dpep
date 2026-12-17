"""What an engine's step log (ivsg.steplog) says of sarathi-tcp-slo, SGLang's --tcp-slo-cost-model: whether the replicas
planned the same passes and ran the chunks planned, how long planning took, and the cost model's pass times against the
measured ones. Used by p1_check.py (native/tcpslo_check.sh) and e3/summarize.py; alone, on the directory of an engine
start (the one holding plugin_logs/), and to write a corrected cost model:
    python3 -m agentic_prefill.tcp_slo_log check <engine dir> [--costs <tcp_slo_costs.json>]
    python3 -m agentic_prefill.tcp_slo_log scale <in.json> <out.json> latency=1.1 prefill=0.9 ...   (a refit's factors)

A pass is one forward: every replica's `step` record of it, and the last `delayer_decision` record each wrote for it (an
earlier one launched nothing). Passes a replica lacks a record of (the log's end) are left out.
- As planned: every replica ran the chunks planned for it, the same new tokens after the same cached ones. With less:
  the scheduler found less KV room, or another cache hit, than the plan counted on. With more: a fault.
- Measured time: from the previous forward's result to this one's, on replica 0, which is what the loop takes; only if
  the forward was launched at most MAX_GAP_MS after that result (the engine had work all along).
- Predicted time: the plan's. The two are compared over the passes run as planned. The cost model describes balanced
  experts (SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS=1), as in E3; under real routing a pass takes longer.
- GPU busy: replica 0's GPU time (`device_time`) over the measured time.

The refit: the factors on the cost model's parts (COMPONENTS) that bring its pass times closest to the measured ones: the
least mean absolute relative error, which the CPU's hiccups hardly move, over up to REFIT_PASSES passes without chunk and
as many with. The two kinds weigh the same, however few have chunks: what the policy weighs is the difference between
them. The part before the barrier is the slowest replica's, found again with each step's factors; a small pull towards 1
keeps a factor the passes do not determine. Their product with the parts is determined better than each factor: latency,
tokens and moe all grow with the batch. It needs SGLang's cost model (tcp_slo_planner.py) and numpy."""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

COSTS = Path(__file__).resolve().parent / "e3" / "tcp_slo_costs.json"   # the cost model every engine runs
MAX_GAP_MS = 20.0        # between a forward's result and the next one's launch: the CPU's work without overlap, a few ms
MAX_ERROR = 0.10         # the median |predicted / measured - 1| past which the constants are to be refitted before E3
MAX_OFF_PLAN = 0.02      # the share of the passes with chunks run with less than planned past which the summary warns
CHUNK_BINS = (512, 2048)  # tokens: the passes with chunks by their largest one, below, between and from these
REFIT_PASSES = 2000
REFIT_STEPS = 30
REFIT_PULL = 0.1         # the pull towards 1, relative to a part's share of the pass times
REFIT_FLOOR = 0.01       # the absolute error is squared below this, where its slope would jump
REFIT_RANGE = (0.2, 5.0)  # a factor outside it says that the passes are not the model's, not what the part costs
REFIT_MIN_PASSES = 50    # of each kind
DECISIONS = ("none", "held", "ski_rental", "deadline", "no_wait", "idle")
KINDS = ("decodes only", "with chunks")
# The cost model's parts, and the constants each factor scales.
COMPONENTS = {
    "latency": ("latency",),
    "prefill": ("latency_prefill",),
    "decodes": ("alpha", "beta_decode"),                    # the attention of a replica without a chunk
    "chunks": ("beta_wave", "alpha_wave", "omega_wave"),    # the attention of one with a chunk, its decodes' included
    "tokens": ("gamma", "attn_tp_transfer_intercept", "attn_tp_transfer_per_token"),
    "moe": ("moe_intercept", "moe_per_token", "moe_per_unpadded_token", "moe_replicated_intercept",
            "moe_replicated_per_token", "ep_transfer_intercept", "ep_transfer_per_token"),
}


def read_records(engine_dir: Path, rank: int, record: str) -> Iterator[dict]:
    """A replica's step-log records of one kind, in order."""
    path = engine_dir / "plugin_logs" / "steplog" / f"rank{rank}.jsonl"
    if not path.exists():
        return
    with path.open() as source:
        for line in source:
            if f'"record": "{record}"' in line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:   # cut by the stop
                    continue


def by_forward(engine_dir: Path, n_ranks: int, record: str) -> dict[int, dict[int, dict]]:
    """forward_ct → rank → its last record of this kind."""
    rows: dict[int, dict[int, dict]] = defaultdict(dict)
    for rank in range(n_ranks):
        for row in read_records(engine_dir, rank, record):
            rows[row["forward_ct"]][rank] = row
    return rows


def decision(plan: dict) -> str:
    """A delayer_decision record's decision, one of DECISIONS."""
    return plan["reason"] or "none" if plan["allow"] else "held"


def read_passes(engine_dir: Path, n_ranks: int, planned: bool = True,
                steps: dict[int, dict[int, dict]] | None = None) -> list[dict]:
    """The engine's passes (module docstring), in order. planned: False for an engine of another policy, whose passes have
    the measured fields only. steps: its step records if read already (by_forward's)."""
    steps = by_forward(engine_dir, n_ranks, "step") if steps is None else steps
    plans = by_forward(engine_dir, n_ranks, "delayer_decision") if planned else {}
    gpu_ms = {row["forward_ct"]: row["gpu_ms"] for row in read_records(engine_dir, 0, "device_time")}
    passes = []
    for forward, ranks in sorted(steps.items()):
        if len(ranks) < n_ranks:
            continue
        row, previous = ranks[0], steps.get(forward - 1, {}).get(0)
        measured = None
        if previous is not None and row["launch_ns"] - previous["result_ns"] < MAX_GAP_MS * 1e6:
            measured = (row["result_ns"] - previous["result_ns"]) / 1e6
        one = {"forward_ct": forward, "launch_ns": row["launch_ns"], "measured_ms": measured,
               "gpu_ms": gpu_ms.get(forward), "chunked": any(ranks[rank]["chunks"] for rank in range(n_ranks))}
        if planned:
            if len(plans.get(forward, {})) < n_ranks:
                continue
            one.update(compare(ranks, plans[forward], n_ranks))
        passes.append(one)
    return passes


def compare(steps: dict[int, dict], plans: dict[int, dict], n_ranks: int) -> dict:
    """A pass's plan against what ran (module docstring): run is as_planned, less or more."""
    asked = [[tuple(chunk) for chunk in plans[rank]["planned"]] for rank in range(n_ranks)]
    ran = [[(chunk["prefix_tokens"], chunk["chunk_tokens"]) for chunk in steps[rank]["chunks"]]
           for rank in range(n_ranks)]
    run = "as_planned"
    for wanted, got in zip(asked, ran):
        if sorted(wanted) != sorted(got):
            if len(got) > len(wanted) or sum(new for _, new in got) > sum(new for _, new in wanted):
                run = "more"
                break
            run = "less"
    first = plans[0]
    return {"decision": decision(first), "run": run, "planned_chunks": any(asked),
            "same_plan": all((plans[rank]["allow"], plans[rank]["reason"], plans[rank]["predicted_ms"])
                             == (first["allow"], first["reason"], first["predicted_ms"]) for rank in range(n_ranks)),
            "other_decodes": any(len(plans[rank]["decode_kv"]) != steps[rank]["decodes"] for rank in range(n_ranks)),
            "predicted_ms": first["predicted_ms"], "plan_ms": first["plan_ms"], "pass_ms": first["pass_ms"],
            "batches": [(asked[rank], plans[rank]["decode_kv"]) for rank in range(n_ranks)]}


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def gpu_busy(passes: list[dict]) -> float | None:
    timed = [(one["gpu_ms"], one["measured_ms"]) for one in passes
             if one["gpu_ms"] is not None and one["measured_ms"]]
    return sum(gpu for gpu, _ in timed) / sum(measured for _, measured in timed) if timed else None


def timed_passes(passes: list[dict], chunked: bool) -> list[dict]:
    """The passes whose predicted and measured times are compared, with or without a chunk."""
    return [one for one in passes if one["run"] == "as_planned" and one["measured_ms"] and one["predicted_ms"]
            and one["chunked"] == chunked]


def ratio_text(passes: list[dict]) -> str:
    if not passes:
        return "none"
    ratios = [one["predicted_ms"] / one["measured_ms"] for one in passes]
    return f"{quantile(ratios, 0.5):.2f} ({quantile(ratios, 0.1):.2f}-{quantile(ratios, 0.9):.2f}) over {len(ratios)}"


def plan_lines(passes: list[dict], n_ranks: int, balanced_experts: bool = True) -> tuple[list[str], list[str], list[str]]:
    """The passes of an engine, or of a run's window: (lines to print, failures, warnings). balanced_experts: whether it
    ran the routing the cost model describes, so that a pass time far from the model's is worth a warning."""
    if not passes:
        return [], ["plans: no pass with every replica's plan in the step log"], []
    failures, warnings = [], []
    chunked = [one for one in passes if one["planned_chunks"] or one["chunked"]]
    runs = Counter(one["run"] for one in chunked)
    different = [one["forward_ct"] for one in passes if not one["same_plan"]]
    other_decodes = sum(one["other_decodes"] for one in passes)
    lines = [f"plans: {len(passes)} passes, {'the same' if not different else 'DIFFERENT'} on {n_ranks} replicas; "
             f"{len(chunked)} with chunks, {runs['as_planned'] / max(len(chunked), 1):.1%} run as planned "
             f"({runs['less']} with less, {runs['more']} with more); {other_decodes} with other decodes"]
    if different:
        failures.append(f"plans: the replicas' differ at {len(different)} passes, first at forward {different[0]}")
    if runs["more"]:
        failures.append(f"plans: {runs['more']} passes ran more than planned")
    if not chunked:
        failures.append("plans: no pass with a chunk")
    elif runs["less"] > MAX_OFF_PLAN * len(chunked):
        warnings.append(f"plans: {runs['less'] / len(chunked):.1%} of the passes with chunks ran less than planned "
                        "(KV room or cache hits other than the plan's)")
    if other_decodes:
        warnings.append(f"plans: {other_decodes} passes ran other decodes than planned (retractions?)")
    shares = Counter(one["decision"] for one in passes)
    planning, exchange = ([one[key] for one in passes] for key in ("plan_ms", "pass_ms"))
    busy = gpu_busy(passes)
    lines.append("decisions: " + ", ".join(f"{name} {shares[name] / len(passes):.0%}" for name in DECISIONS)
                 + f"; planning p50/p99 {quantile(planning, 0.5):.2f}/{quantile(planning, 0.99):.2f} ms, with the "
                   f"exchange {quantile(exchange, 0.5):.2f}/{quantile(exchange, 0.99):.2f}; GPU busy "
                 + ("-" if busy is None else f"{busy:.0%}"))
    timed = dict(zip(KINDS, (timed_passes(passes, False), timed_passes(passes, True))))
    lines.append("pass time, predicted/measured p50 (p10-p90): "
                 + ", ".join(f"{name} {ratio_text(some)}" for name, some in timed.items()))
    bins = [[] for _ in range(len(CHUNK_BINS) + 1)]
    for one in timed[KINDS[1]]:
        largest = max((new for chunks, _ in one["batches"] for _, new in chunks), default=0)
        bins[sum(largest >= limit for limit in CHUNK_BINS)].append(one)
    names = (f"< {CHUNK_BINS[0]:,}", *(f"{low:,}-{high - 1:,}" for low, high in zip(CHUNK_BINS, CHUNK_BINS[1:])),
             f">= {CHUNK_BINS[-1]:,}")
    lines.append("  with chunks, by the largest one's tokens: "
                 + ", ".join(f"{name} {ratio_text(some)}" for name, some in zip(names, bins)))
    for name, some in timed.items():
        error = statistics.median(abs(one["predicted_ms"] / one["measured_ms"] - 1) for one in some) if some else 0.0
        if error > MAX_ERROR and balanced_experts:
            warnings.append(f"costs: predicted pass times {error:.0%} off (median, {name}): refit the cost model "
                            "before E3")
    return lines, failures, warnings


# --------------------------------------------------------------------------------------------------- the refit


def evenly(passes: list[dict], count: int) -> list[dict]:
    """At most count of the passes, evenly spaced."""
    step = max(1.0, len(passes) / count)
    return [passes[int(index * step)] for index in range(min(count, len(passes)))]


def parts(costs, batches: list[tuple[list, list]]) -> tuple[list[tuple[float, float, float]], float, float]:
    """A pass's predicted ms by the cost model's part: per replica (decodes, chunks, tokens) before the barrier; the
    prefill constant if a chunk runs; the MoE and its transfers. The latency constant is the pass's sixth part."""
    before, tokens = [], []
    for chunks, decode_kv in batches:
        shapes = [(new, cached) for cached, new in chunks]
        count = sum(new for new, _ in shapes) + len(decode_kv)
        per_token = costs.gamma * count + costs._attn_tp_transfer(count)
        attention = costs.pre_barrier_latency(shapes, decode_kv) - per_token
        before.append((0.0, attention, per_token) if shapes else (attention, 0.0, per_token))
        tokens.append(count)
    chunked = any(chunks for chunks, _ in batches)
    gathered = costs._gathered_tokens(tokens, chunked)
    return before, costs.latency_prefill if chunked else 0.0, costs._ep_transfer(gathered) + costs._moe(gathered)


def refit(costs, passes: list[dict]) -> dict:
    """The factors (COMPONENTS' names) that fit the cost model to the passes, with the number of passes and the median
    |error| before and after, each for the passes without and with chunks. costs: SGLang's PassCosts. Fails (ValueError)
    with too few passes of either kind, or if the engine planned with other costs."""
    import numpy as np
    kinds = [evenly(timed_passes(passes, chunked), REFIT_PASSES) for chunked in (False, True)]
    if min(map(len, kinds)) < REFIT_MIN_PASSES:
        raise ValueError(f"too few passes: {len(kinds[0])} without chunks and {len(kinds[1])} with, at least "
                         f"{REFIT_MIN_PASSES} of each")
    chosen = kinds[0] + kinds[1]
    if not costs.attn_wave_slots:
        raise ValueError("a cost model without the wave law of chunks")
    split = [parts(costs, one["batches"]) for one in chosen]
    for one, (before, prefill, moe) in zip(chosen, split):
        if abs(costs.latency + prefill + max(map(sum, before)) + moe - one["predicted_ms"]) > 1e-6 * one["predicted_ms"]:
            raise ValueError("the engine planned with another cost model than this one")
    measured = np.array([one["measured_ms"] for one in chosen])
    factors = np.ones(len(COMPONENTS))

    def rows(factors):
        """Each pass's parts over its measured time, the slowest replica's under these factors."""
        slowest = [max(before, key=lambda part: np.dot(part, factors[2:5])) for before, _, _ in split]
        table = [(costs.latency, prefill, *own, moe) for own, (_, prefill, moe) in zip(slowest, split)]
        return np.array(table) / measured[:, None]

    def errors(factors):
        off = np.abs(rows(factors) @ factors - 1)
        return [float(np.median(kind)) for kind in np.split(off, [len(kinds[0])])]

    share = np.repeat([1 / len(kind) for kind in kinds], list(map(len, kinds)))
    before = errors(factors)
    for _ in range(REFIT_STEPS):   # least squares, each pass over its last error: the least absolute errors
        table = rows(factors)
        weight = np.sqrt(share / np.maximum(np.abs(table @ factors - 1), REFIT_FLOOR))
        system = table * weight[:, None]
        pull = np.diag(REFIT_PULL * np.sqrt((system ** 2).sum(axis=0)))
        solution, *_ = np.linalg.lstsq(np.vstack([system, pull]), np.concatenate([weight, pull.sum(axis=1)]), rcond=None)
        factors = np.where((table != 0).any(axis=0), np.clip(solution, *REFIT_RANGE), 1.0)
    return {"passes": list(map(len, kinds)), "factors": dict(zip(COMPONENTS, map(float, factors))),
            "error_before": before, "error_after": errors(factors)}


def refit_line(passes: list[dict], costs_path: Path = COSTS) -> str:
    """The refit, or why there is none."""
    try:
        from sglang.srt.managers.tcp_slo_planner import PassCosts
    except Exception as error:   # no build with the policy here, or one whose import breaks off
        return f"refit: not computed (no PassCosts here: {error!r})"
    try:
        result = refit(PassCosts.load(str(costs_path)), passes)
    except (OSError, ValueError) as error:
        return f"refit: not computed ({error})"
    return ("refit: " + " ".join(f"{name}={factor:.3f}" for name, factor in result["factors"].items())
            + " (median |error|: " + ", ".join(
                f"{name} {before:.1%} -> {after:.1%} over {count}" for name, before, after, count in zip(
                    KINDS, result["error_before"], result["error_after"], result["passes"])) + ")")


def scale(content: dict, factors: dict[str, float]) -> dict:
    """A cost model file's content with the factors applied to its constants, and recorded."""
    assert set(factors) <= set(COMPONENTS), (sorted(factors), "not all in", list(COMPONENTS))
    assert all(factor > 0 for factor in factors.values()), factors
    constants = dict(content["constants"])
    for name, factor in factors.items():
        for constant in COMPONENTS[name]:
            constants[constant] *= factor
    source = {**content["source"], "refits": [*content["source"].get("refits", []), factors]}
    return {**content, "source": source, "constants": constants}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check")
    check.add_argument("engine_dir", type=Path)
    check.add_argument("--costs", type=Path, default=COSTS)
    check.add_argument("--replicas", type=int, default=4)
    scaled = commands.add_parser("scale")
    scaled.add_argument("source", type=Path)
    scaled.add_argument("output", type=Path)
    scaled.add_argument("factors", nargs="+", metavar="part=factor")
    arguments = parser.parse_args()
    if arguments.command == "scale":
        factors = {name: float(value) for name, value in (item.split("=") for item in arguments.factors)}
        content = scale(json.loads(arguments.source.read_text()), factors)
        arguments.output.write_text(json.dumps(content, indent=2) + "\n")
        return
    passes = read_passes(arguments.engine_dir, arguments.replicas)
    lines, failures, warnings = plan_lines(passes, arguments.replicas)
    for line in [*lines, refit_line(passes, arguments.costs), *(f"FAIL {text}" for text in failures),
                 *(f"WARN {text}" for text in warnings)]:
        print(line)


if __name__ == "__main__":
    main()
