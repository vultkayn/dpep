"""E3's turns as agentic trajectories: the metrics of thunderagent-replay's trajectory views (TRAJECTORY_REPLAY.md,
"Trajectory payload views"), from run.py's turns/<run>.jsonl.gz. summarize.py calls it. CPU only; numpy for the
bootstrap. Times in ms, columns named as the simulator's trajectory_table.

Trajectory i is a session, its thought j its turn j: h cached tokens (the planned context K), iota new ones (P), o
output tokens (O), then an action of a ms (the tool time). Per completed thought:
- p, its time in the run (the client's: last token - issue) = ttft (first token - issue) + decode (the rest);
- p* = f(h, iota) + mu (o - 1), its best effort: served alone. The prefill's last chunk emits the first token. The same
  in every arm, so p / p* ranks the arms as p does (the simulator's --payload-mu alone):
  - f: E1's cost model of a chunk (its W fit, fits.csv) summed over the prefill's chunks of prefill_chunk_tokens. The
    separate batching's fit: there a chunk's forward runs the chunk alone, the decodes waiting and the other replicas
    idle (a mixed one's is the time the chunk adds to a decode iteration). The work-aware arm's chunks are whole too
    when served alone: its cost target is a mean over the replicas that prefill. Past FIT_MAX_CACHED_TOKENS cached
    tokens, f extrapolates the fit. E1 times the engine, not the client, so
    f leaves out the request's way to the scheduler (~10 ms per 50K-token body: a visible share of f below ~100 new
    tokens only), the same for every arm. The engine computes one token more after a session's first turn (the last
    output token has no KV);
  - mu: T_dec, the probe's lone decode at probe_context_tokens; the median over the campaign's runs;
- p*_run: p* with mu_run in place of mu (--payload-mu run), the run's own decode-only pace: the time of the window's
  forwards without a chunk on any replica, averaged over their decodes (decode_only_pace: the simulator's definition
  for a trace it cannot cost). It moves the average decode
  batching into the best effort; it differs between arms, so it does not rank them.
Cumulative, at a thought's beginning: P = the sum of p over the thoughts before it, C = P + their actions, P* and C*
likewise with p* (the actions as they happened).

Samples:
- the thoughts: every measured turn that completed (issued in the window, whatever its session's start). The drain
  waits for them, so few are censored (summarize.py counts them);
- the trajectories: the sessions that arrive in the window, closed loop from their first turn. The drain waits for the
  measured turns, not for the sessions, so many are cut off by the run's stop, the long ones most: the ends of the
  complete ones alone would describe short sessions. Every trajectory therefore counts up to a cut: across arms, the
  thoughts that every arm of the same (λ, seed) completed (the arms then sum the same thoughts); against the reference
  arm, those that both completed. A trajectory cut after m thoughts has P = the sum of their p, and C = its m-th
  thought's end - its start.
"""
import csv
import functools
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from agentic_prefill.e1 import summarize as e1_summarize
from agentic_prefill.e2.summarize import format_number, percentile
from agentic_prefill.e3 import metrics

DEFAULT_CHUNK_TOKENS = 512   # for a campaign whose e3.yaml has no analysis.prefill_chunk_tokens
FIT_MAX_CACHED_TOKENS = 65536   # the largest context K of E1's small campaign (e1.yaml): f extrapolates its fit past it
NEW_TOKEN_CLASSES = (("<100", 0, 100), ("100-1K", 100, 1000), (">=1K", 1000, math.inf))   # summary.txt's, by iota
BINS_PER_DECADE = {"iota": 3, "h": 6, "o": 3}   # thought_bins.csv's log bins, the simulator's (trajectory_thoughts)
STEPS = (1, 2, 4, 8)         # summary.txt's P / P* after this many thoughts
THOUGHT_COLUMNS = ("arm", "rate", "seed", "session", "source", "phase", "j", "prompt", "h", "iota", "o", "a", "p",
                   "ttft", "decode", "f", "p_star", "p_star_run", "P", "P_star", "C", "C_star")


@dataclass
class BestEffort:
    """What p* is made of: E1's coefficients (None: no f, the reason given), the chunk size, mu and mu_run in ms."""
    coefficients: dict | None
    chunk_tokens: int
    mu_ms: float
    mu_run_ms: float | None = None

    def prefill_ms(self, new_tokens: int, cached_tokens: int) -> float | None:
        if self.coefficients is None:
            return None
        return lone_prefill_ms(tuple(self.coefficients.items()), new_tokens, cached_tokens, self.chunk_tokens)


@dataclass
class Run:
    """A measured run's thoughts and trajectories (read_run)."""
    arm: str
    chunk_tokens: int
    rate: float
    seed: int
    thoughts: list[dict]                 # the measured turns that completed
    trajectories: dict[int, dict]        # session → {source, planned, thoughts (completed, j in order, cumulative)}
    mu_run_ms: float | None = None
    decode_only_share: float | None = None
    rows: list[dict] = field(default_factory=list)   # thoughts.csv's


@functools.lru_cache(maxsize=None)
def lone_prefill_ms(coefficients: tuple, new_tokens: int, cached_tokens: int, chunk_tokens: int) -> float:
    """f: E1's Δ_pred summed over the chunks of new_tokens after cached_tokens."""
    return sum(e1_summarize.prefill_deltas(dict(coefficients), new_tokens, cached_tokens, chunk_tokens))


def read_prefill_fit(path: Path) -> dict:
    """E1's W fit of the separate batching from its fits.csv: {coefficients (ms per unit, e1/summarize.py's names),
    label, points, R2, rel_error_median, rel_error_max}, or {reason}."""
    if not path.exists():
        return {"reason": f"{path} not found"}
    with path.open() as source:
        rows = [row for row in csv.DictReader(source)
                if row["batching"] == "separate" and row["fit"] == "W" and row["status"] == "fitted"]
    if not rows:
        return {"reason": f"no fitted W fit of the separate batching in {path}"}
    row = max(rows, key=lambda row: int(row["points"]))
    coefficients = {}
    for name in e1_summarize.COST_TERMS:
        column, scale, _ = e1_summarize.COST_COLUMNS[name]
        coefficients[name] = float(row[column]) / scale
    return {"coefficients": coefficients, "label": f"separate B{row['B']} Kd{row['K_d']}", "points": int(row["points"]),
            **{key: float(row[key]) if row[key] else None for key in ("R2", "rel_error_median", "rel_error_max")}}


def decode_only_pace(by_forward: dict[int, dict[int, dict]], run: dict) -> tuple[float | None, float | None]:
    """(mu_run in ms, the share of the window's decode tokens it averages over), from the step log (summarize.py
    step_rows): over the forwards launched in the window with decodes and no chunk on any replica, rank 0's result to
    result time weighted by the decodes of every replica."""
    time_ms = tokens = total = 0.0
    for forward, ranks in by_forward.items():
        if 0 not in ranks or not run["warmup_end_ns"] <= ranks[0]["launch_ns"] < run["measured_end_ns"]:
            continue
        decodes = sum(row.get("decodes") or 0 for row in ranks.values())
        total += decodes
        previous = by_forward.get(forward - 1, {}).get(0)
        if not decodes or previous is None or any(row.get("chunks") for row in ranks.values()):
            continue
        time_ms += (ranks[0]["result_ns"] - previous["result_ns"]) / 1e6 * decodes
        tokens += decodes
    return (time_ms / tokens if tokens else None), (tokens / total if total else None)


# ----------------------------------------------------------------------------------------------- a run's thoughts


def ratio(value: float | None, reference: float | None) -> float | None:
    return value / reference if value is not None and reference is not None and reference > 0 else None


def thought(turn: dict, effort: BestEffort) -> dict:
    """A completed turn as a thought (module docstring), its cumulative values left out."""
    first, last = turn["token_us"][0] / 1e3, turn["token_us"][-1] / 1e3
    new, cached, output = turn["new_tokens"], turn["cached_tokens"], turn["output_tokens"]
    f = effort.prefill_ms(new, cached)
    return {"session": turn["session"], "source": turn["source"], "phase": turn["phase"], "j": turn["turn"],
            "prompt": cached + new, "h": cached, "iota": new, "o": output, "a": turn["idle_s"] * 1e3, "p": last,
            "ttft": first, "decode": last - first, "f": f,
            "p_star": None if f is None else f + effort.mu_ms * (output - 1),
            "p_star_run": None if f is None or effort.mu_run_ms is None else f + effort.mu_run_ms * (output - 1),
            "decode_alone": effort.mu_ms * (output - 1)}


def trajectory(members: list[dict], effort: BestEffort) -> list[dict]:
    """The thoughts a session completed, from its first turn on, each with its action as it happened (the next issue -
    its last token; the planned tool time if no turn followed) and P, C, P*, C* at its beginning."""
    thoughts = []
    for position, turn in enumerate(members):
        assert turn["turn"] == position, (turn["rid"], "turn", turn["turn"], "at position", position)
        if metrics.censored(turn):
            break
        current = thought(turn, effort)
        following = members[position + 1] if position + 1 < len(members) else None
        if following is not None and following["issue_us"] is not None:
            current["a"] = (following["issue_us"] - turn["issue_us"]) / 1e3 - current["p"]
        if thoughts:
            before = thoughts[-1]
            current["P"], current["C"] = before["P"] + before["p"], before["C"] + before["p"] + before["a"]
            known = before["p_star"] is not None
            current["P_star"] = before["P_star"] + before["p_star"] if known else None
            current["C_star"] = before["C_star"] + before["p_star"] + before["a"] if known else None
        else:
            current.update(P=0.0, C=0.0, P_star=None if current["p_star"] is None else 0.0,
                           C_star=None if current["p_star"] is None else 0.0)
        thoughts.append(current)
    return thoughts


def read_run(arm: str, chunk_tokens: int, record: dict, turns: list[dict], by_forward: dict,
             planned_turns: dict[int, int], effort: BestEffort) -> Run:
    """A run's thoughts and trajectories from its record and turns (run.py's); planned_turns: pool_index → the turns
    of the session as E3 replays it. effort's mu_run is the run's own."""
    mu_run_ms, decode_only_share = decode_only_pace(by_forward, record)
    effort = BestEffort(effort.coefficients, effort.chunk_tokens, effort.mu_ms, mu_run_ms)
    sessions = defaultdict(list)
    for turn in turns:
        sessions[turn["session"]].append(turn)
    window = (record["warmup_s"], record["warmup_s"] + record["measured_s"])
    trajectories = {}
    for session, members in sorted(sessions.items()):
        members.sort(key=lambda turn: turn["turn"])
        if window[0] <= members[0]["arrival_s"] < window[1]:
            trajectories[session] = {"source": members[0]["source"], "planned": planned_turns[members[0]["pool_index"]],
                                     "thoughts": trajectory(members, effort)}
    measured = [thought(turn, effort) for turn in turns if turn["phase"] == "measured" and not metrics.censored(turn)]
    run = Run(arm, chunk_tokens, record["rate"], record["seed"], measured, trajectories, mu_run_ms, decode_only_share)
    started = {(session, row["j"]): row for session, entry in trajectories.items() for row in entry["thoughts"]}
    extra = [row for row in measured if (row["session"], row["j"]) not in started]
    run.rows = [{"arm": arm, "rate": run.rate, "seed": run.seed, **row}
                for row in sorted([*started.values(), *extra], key=lambda row: (row["session"], row["j"]))]
    return run


def cut_ends(thoughts: list[dict], count: int) -> dict:
    """P, C, P*, C* of a trajectory cut after its first `count` thoughts (module docstring)."""
    last = thoughts[count - 1]
    known = last["p_star"] is not None
    return {"P": last["P"] + last["p"], "C": last["C"] + last["p"],
            "P_star": last["P_star"] + last["p_star"] if known else None,
            "C_star": last["C_star"] + last["p_star"] if known else None}


def common_cuts(runs: list[Run]) -> dict[int, int]:
    """session → the thoughts that every run completed, over runs of one (λ, seed); a session with none left out."""
    counts = {}
    for session in set.intersection(*(set(run.trajectories) for run in runs)):
        count = min(len(run.trajectories[session]["thoughts"]) for run in runs)
        if count:
            counts[session] = count
    return dict(sorted(counts.items()))


# ----------------------------------------------------------------------------------------------- statistics


def present(values) -> list[float]:
    return [value for value in values if value is not None]


def arm_trajectories(runs: list[Run], cuts: dict[int, dict[int, int]]) -> dict:
    """An arm's trajectories at one λ, its seeds pooled; cuts: seed → common_cuts."""
    entries = [entry for run in runs for entry in run.trajectories.values()]
    ends, steps, shares = [], {step: [] for step in STEPS}, []
    for run in runs:
        for session, count in cuts[run.seed].items():
            thoughts = run.trajectories[session]["thoughts"]
            ends.append(cut_ends(thoughts, count))
            shares += present(ratio(row["P_star"], row["C_star"]) for row in thoughts[1:count])
            for step in STEPS:
                if step <= count:
                    end = cut_ends(thoughts, step)
                    steps[step].append(ratio(end["P"], end["P_star"]))
    return {"started": len(entries), "complete": sum(len(entry["thoughts"]) == entry["planned"] for entry in entries),
            "completed_thoughts": sum(len(entry["thoughts"]) for entry in entries),
            "cut": len(ends), "cut_thoughts": sum(count for run in runs for count in cuts[run.seed].values()),
            "P_ratio": present(ratio(end["P"], end["P_star"]) for end in ends),
            "C_ratio": present(ratio(end["C"], end["C_star"]) for end in ends),
            "step_P_ratio": {step: present(values) for step, values in steps.items()}, "llm_share": shares}


def thought_statistics(thoughts: list[dict]) -> dict[str, list[float]]:
    """The thoughts' slowdowns: whole p / p*, prefill ttft / f, decode / (mu (o - 1)) (o > 1), whole_run p / p*_run."""
    return {"whole": present(ratio(row["p"], row["p_star"]) for row in thoughts),
            "prefill": present(ratio(row["ttft"], row["f"]) for row in thoughts),
            "decode": present(ratio(row["decode"], row["decode_alone"]) for row in thoughts),
            "whole_run": present(ratio(row["p"], row["p_star_run"]) for row in thoughts)}


def by_new_tokens(thoughts: list[dict]) -> list[list[dict]]:
    return [[row for row in thoughts if low <= row["iota"] < high] for _, low, high in NEW_TOKEN_CLASSES]


def bin_rows(arm: str, rate: float, thoughts: list[dict]) -> list[dict]:
    """thought_bins.csv's rows of an arm at one λ: per size (iota, h, o) and log bin, the thoughts, their TTFT and each
    slowdown's p50 and p90."""
    rows = []
    for key, per_decade in BINS_PER_DECADE.items():
        bins = defaultdict(list)
        for row in thoughts:
            if row[key] >= 1:
                bins[math.floor(math.log10(row[key]) * per_decade + 1e-9)].append(row)
        for index, members in sorted(bins.items()):
            result = {"arm": arm, "rate": rate, "size": key, "bin_low": 10 ** (index / per_decade),
                      "bin_high": 10 ** ((index + 1) / per_decade), "thoughts": len(members),
                      "ttft_p50": percentile([row["ttft"] for row in members], 50),
                      "ttft_p90": percentile([row["ttft"] for row in members], 90)}
            for name, values in thought_statistics(members).items():
                result[f"{name}_p50"], result[f"{name}_p90"] = percentile(values, 50), percentile(values, 90)
            rows.append(result)
    return rows


def geometric_mean(values: list[float]) -> float | None:
    return math.exp(statistics.fmean(math.log(value) for value in values)) if values else None


def geometric_mean_interval(values: list[float], resamples: int, seed: int) -> tuple[float, float, float] | None:
    """(the geometric mean, its bootstrap's 2.5th and 97.5th percentiles), values resampled with replacement."""
    if not values:
        return None
    import numpy
    logs = numpy.log(numpy.asarray(values, dtype=float))
    rng = numpy.random.default_rng(seed)
    means = [float(logs[rng.integers(0, len(logs), len(logs))].mean()) for _ in range(resamples)]
    return (math.exp(logs.mean()), math.exp(percentile(means, 2.5)), math.exp(percentile(means, 97.5)))


def paired(runs: list[tuple[Run, Run]], resamples: int, seed: int) -> dict:
    """An arm against the reference arm at one λ, (run, reference run) per seed: each trajectory's P and C ratio over
    the thoughts both completed, and each thought's p and TTFT ratio over the turns measured and completed in both.
    Neither f nor mu enters."""
    P, C, thoughts = [], [], 0
    p, ttft = [], [[] for _ in NEW_TOKEN_CLASSES]
    for run, reference in runs:
        for session, count in common_cuts([run, reference]).items():
            end = cut_ends(run.trajectories[session]["thoughts"], count)
            base = cut_ends(reference.trajectories[session]["thoughts"], count)
            P.append(end["P"] / base["P"])
            C.append(end["C"] / base["C"])
            thoughts += count
        others = {(row["session"], row["j"]): row for row in reference.thoughts}
        pairs = [(row, others[(row["session"], row["j"])]) for row in run.thoughts
                 if (row["session"], row["j"]) in others]
        p += [row["p"] / other["p"] for row, other in pairs]
        for values, (_, low, high) in zip(ttft, NEW_TOKEN_CLASSES):
            values += [row["ttft"] / other["ttft"] for row, other in pairs if low <= row["iota"] < high]
    return {"trajectories": len(P), "trajectory_thoughts": thoughts,
            "P": geometric_mean_interval(P, resamples, seed), "C": geometric_mean(C),
            "faster_share": sum(value < 1 for value in P) / len(P) if P else None,
            "thoughts": len(p), "p_p50": percentile(p, 50), "p": geometric_mean(p),
            "ttft": [geometric_mean(values) for values in ttft]}


# ----------------------------------------------------------------------------------------------- the summary


def prepare(analysis: dict, fits_path: Path, t_dec_s: list[float], turns: list[list[dict]]) -> tuple[BestEffort, dict]:
    """The campaign's best effort and E1's fit (read_prefill_fit), from the runs' T_dec and turns. A fit whose f is not
    above 0 on every turn is not used; else the fit gains beyond_share, the turns past the contexts E1 measured."""
    fit = read_prefill_fit(fits_path)
    effort = BestEffort(fit.get("coefficients"), analysis.get("prefill_chunk_tokens", DEFAULT_CHUNK_TOKENS),
                        statistics.median(t_dec_s) * 1e3)
    if effort.coefficients is not None:
        worst = min(((effort.prefill_ms(turn["new_tokens"], turn["cached_tokens"]), turn["new_tokens"],
                      turn["cached_tokens"]) for run in turns for turn in run), default=None)
        if worst is not None and worst[0] <= 0:
            fit = {"reason": f"E1's fit gives f = {worst[0]:.3g} ms for {worst[1]} new tokens after {worst[2]} cached "
                             f"({fits_path})"}
            effort.coefficients = None
        elif worst is not None:
            cached = [turn["cached_tokens"] for run in turns for turn in run]
            fit["beyond_share"] = sum(tokens > FIT_MAX_CACHED_TOKENS for tokens in cached) / len(cached)
    return effort, fit


def slashed(values, scale: float = 1.0) -> str:
    return "/".join(format_number(None if value is None else value * scale) for value in values)


def percentiles(values: list[float], *qs: float) -> str:
    return slashed(percentile(values, q) for q in qs)


def effort_lines(effort: BestEffort, fit: dict) -> list[str]:
    mu = f"μ = T_dec {effort.mu_ms:.3g} ms"
    if effort.coefficients is None:
        return [f"best effort p* = f + μ (o - 1): no f ({fit['reason']}), so no p*; {mu}. The paired ratios need neither"]
    examples = ", ".join(f"{new} → {effort.prefill_ms(new, 49152):.3g}" for new in (50, 500, 4000))
    beyond = fit.get("beyond_share")
    extrapolated = "" if not beyond else (f"; {beyond * 100:.3g}% of the turns have more than "
                                          f"{FIT_MAX_CACHED_TOKENS // 1024}K cached, where f extrapolates E1's fit")
    return [f"best effort p* = f + μ (o - 1): f from E1's W fit, {fit['label']} ({fit['points']} cells, R² "
            f"{format_number(fit['R2'])}, relative error median {format_number(fit['rel_error_median'])}, max "
            f"{format_number(fit['rel_error_max'])}), chunks of {effort.chunk_tokens}; f after 48K cached, ms: "
            f"{examples}{extrapolated}; {mu}"]


def load_cuts(runs: list[Run]) -> dict[tuple[float, int], dict[int, int]]:
    """(λ, seed) → common_cuts over its runs."""
    by_load = defaultdict(list)
    for run in runs:
        by_load[(run.rate, run.seed)].append(run)
    return {key: common_cuts(members) for key, members in by_load.items()}


def runs_by_arm(runs: list[Run]) -> list[tuple[tuple[str, float], list[Run]]]:
    """((arm, λ), its runs), sorted."""
    by_arm = defaultdict(list)
    for run in runs:
        by_arm[(run.arm, run.rate)].append(run)
    return sorted(by_arm.items())


def tables(runs: list[Run]) -> dict[str, list[dict]]:
    """The rows of thoughts.csv (THOUGHT_COLUMNS), trajectories.csv (n planned thoughts, those completed, those common
    to its (λ, seed)'s arms, and the ends over the completed ones) and thought_bins.csv (bin_rows)."""
    cuts, trajectories = load_cuts(runs), []
    for run in runs:
        for session, entry in run.trajectories.items():
            count = len(entry["thoughts"])
            ends = cut_ends(entry["thoughts"], count) if count else {}
            trajectories.append({"arm": run.arm, "rate": run.rate, "seed": run.seed, "session": session,
                                 "source": entry["source"], "n": entry["planned"], "completed": count,
                                 "common": cuts[(run.rate, run.seed)].get(session, 0),
                                 **{f"{name}_end": ends.get(name) for name in ("P", "P_star", "C", "C_star")}})
    return {"thoughts": [{key: row.get(key) for key in THOUGHT_COLUMNS} for run in runs for row in run.rows],
            "trajectories": trajectories,
            "thought_bins": [row for (arm, rate), members in runs_by_arm(runs)
                             for row in bin_rows(arm, rate, [row for run in members for row in run.thoughts])]}


def summary_lines(runs: list[Run], effort: BestEffort, fit: dict, reference_arm: str, resamples: int,
                  bootstrap_seed: int) -> list[str]:
    """summary.txt's sections TRAJECTORIES, THOUGHTS and PAIRED TRAJECTORIES."""
    arms, cuts = runs_by_arm(runs), load_cuts(runs)
    classes = " / ".join(name for name, _, _ in NEW_TOKEN_CLASSES)
    lines = ["", *effort_lines(effort, fit), "",
             "TRAJECTORIES: sessions arriving in the window, P = their LLM time, C = their span (LLM + tool time), * the "
             "best effort's; each cut to the thoughts every arm of its (λ, seed) completed, since the run's stop cuts "
             "sessions off. Started; complete (% of them); cut: trajectories, thoughts; P/P* p50/p90; C/C* p50/p90; "
             f"P/P* p50 after {slashed(STEPS)} thoughts"]
    shares = {}   # λ → the best-effort LLM shares, of the same thoughts in every arm: one arm's
    for (arm, rate), members in arms:
        result = arm_trajectories(members, {run.seed: cuts[(rate, run.seed)] for run in members})
        complete = result["complete"] / result["started"] * 100 if result["started"] else None
        steps = slashed(percentile(result["step_P_ratio"][step], 50) for step in STEPS)
        lines.append(f"{arm:<40} {rate:>7.4g}  {result['started']} started, {format_number(complete)}% complete; cut "
                     f"{result['cut']}, {result['cut_thoughts']}; P/P* {percentiles(result['P_ratio'], 50, 90)}; C/C* "
                     f"{percentiles(result['C_ratio'], 50, 90)}; by step {steps}")
        if result["llm_share"]:
            shares.setdefault(rate, result["llm_share"])
    for rate, share in sorted(shares.items()):
        lines.append(f"  λ {rate:.4g}: best-effort LLM share P*/C* at a thought's beginning (j >= 1), p10/p25/p50 "
                     f"{percentiles(share, 10, 25, 50)} ({len(share)} thoughts)")

    lines += ["", f"THOUGHTS: measured turns that completed; p/p* p50/p90/mean; decode/(μ (o - 1)) p50/p90; by new tokens "
                  f"({classes}): turns, TTFT p50 ms, TTFT/f p50, p90; μ_run ms (its share of the decode tokens) and "
                  "p/p* with it p50/p90"]
    for (arm, rate), members in arms:
        thoughts = [row for run in members for row in run.thoughts]
        whole = thought_statistics(thoughts)
        parts = by_new_tokens(thoughts)
        prefill = [thought_statistics(part)["prefill"] for part in parts]
        mean = statistics.fmean(whole["whole"]) if whole["whole"] else None
        lines.append(
            f"{arm:<40} {rate:>7.4g}  p/p* {percentiles(whole['whole'], 50, 90)}/{format_number(mean)}; decode "
            f"{percentiles(whole['decode'], 50, 90)}; n {slashed(len(part) for part in parts)}, TTFT "
            f"{slashed(percentile([row['ttft'] for row in part], 50) for part in parts)}, TTFT/f "
            f"{slashed(percentile(values, 50) for values in prefill)}, "
            f"{slashed(percentile(values, 90) for values in prefill)}; μ_run "
            f"{slashed(run.mu_run_ms for run in members)} ({slashed(run.decode_only_share for run in members)}), p/p* "
            f"{percentiles(whole['whole_run'], 50, 90)}")

    comparisons, by_arm = [], dict(arms)
    for (arm, rate), members in arms:
        reference = f"{reference_arm}-c{members[0].chunk_tokens}"
        partners = {run.seed: run for run in by_arm.get((reference, rate), [])}
        pairs = [(run, partners[run.seed]) for run in members if run.seed in partners]
        if arm == reference or not pairs:
            continue
        comparisons.append((arm, rate, paired(pairs, resamples, bootstrap_seed)))
    if comparisons:
        lines += ["", f"PAIRED TRAJECTORIES vs {reference_arm} (same c, λ, seed; < 1: the arm is faster; no f, no μ): P "
                      f"ratio over the thoughts both completed, geometric mean [95%, {resamples} resamples of "
                      "trajectories], trajectories faster; C ratio; per thought measured in both: p ratio p50, "
                      f"geometric mean; TTFT ratio by new tokens ({classes}), geometric means"]
        for arm, rate, result in comparisons:
            P = result["P"]
            interval = "-" if P is None else f"{P[0]:.3f} [{P[1]:.3f}, {P[2]:.3f}]"
            faster = None if result["faster_share"] is None else result["faster_share"] * 100
            lines.append(f"{arm:<40} {rate:>7.4g}  P {interval}, faster {format_number(faster)}% of "
                         f"{result['trajectories']} ({result['trajectory_thoughts']} thoughts); C "
                         f"{format_number(result['C'])}; p {format_number(result['p_p50'])}, "
                         f"{format_number(result['p'])} ({result['thoughts']} thoughts); TTFT "
                         f"{slashed(result['ttft'])}")
    return lines
