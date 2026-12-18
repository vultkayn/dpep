"""E3's summary of a campaign (run.py's results): runs.csv, thoughts.csv, trajectories.csv, thought_bins.csv,
summary.txt and digest.csv in the campaign's directory; summary.txt printed. digest.csv is the one to take off the node
(a few KB: a row per run, DIGEST_COLUMNS), and plans.txt, summary.txt's PLANS, if the campaign runs sarathi-tcp-slo;
figures.py draws the campaign there. After summary.txt, requests.csv (a row per turn) and series.csv (the latencies and
the trajectory metrics over the run's time): series.py. From the repository root (native/e3_summarize.sh on the node):
    python3 -m agentic_prefill.e3.summarize <results>/e3/<campaign> [--work-weight <tokens>] [--e1-fits <fits.csv>]

Every measured run (steps.jsonl's finished ones, each its latest attempt) is read from its engine start's records and
turns/<run>.jsonl.gz; its metrics are metrics.run_metrics' over its measured turns, with the T_dec the driver used
(pilot.json's for a campaign whose loads come from the pilot, else its engine's probe). An arm's row at one λ pools the
measured turns of its seeds (each seed's sessions apart).

The load (metrics.load_metrics): per run, the active sessions at the window's start and end, the share of the sessions
started that pile up and the requests waiting when the window closes: whether the engine held it, without a latency
target.

The mechanism, from the step log (ivsg.steplog), over the forwards launched in the measured window [warmup_end_ns,
measured_end_ns) (every forward of the window, not a sample), d replicas:
- f, the share of forwards in which at least one replica runs a chunk; ρ, the mean number of replicas running one;
  H2's references f_al = ρ/d (perfect alignment) and f_un = 1 - (1 - ρ/d)^d (independent replicas); the share of
  forwards with k replicas running a chunk, k = 0..d;
- over the forwards with a chunk: I_tok = max_r / mean_r of the replicas' chunk tokens, and I_work = the same of their
  work w_r = Σ c (w0 + K + c/2) over the replica's chunks (c new tokens after K cached ones), H3's imbalance, w0 =
  --work-weight, else analysis.work_weight_tokens, else γ/δ of E1's fit (fits.csv, the W fit of the same batching);
  mean and p99;
- the iteration time (rank 0's result to result, consecutive forwards), p50 and p99; the padding share, Σ (padded -
  local tokens) / Σ padded tokens; the CUDA-graph share of rank 0's forwards; the KV peak, max over the window and
  replicas of kv_tokens_in_use / the replica's pool (readback.json).
The realized delay of the arms with a delayer (metrics.delay_metrics), from replica 0's delayer_decision records, the
decision being the same on every replica: per hold its passes and ms, the ms per held pass, what released it and how
often that was the policy's cap, the share of the window held, and per measured turn the time held before its first
token. For sarathi-tcp-slo, a hold ends when the next planned pass runs; the section PLANS gives what tcp_slo_log.py says
of its plans over the window: the same on every replica, run as planned, and the predicted against the measured times;
and the cost model's refit, over all of the engine's passes.
Goodput Γ per arm and target: metrics.crossing_rate over its λ (attainment pooled over seeds), per GPU. The paired
bootstrap (metrics.paired_bootstrap): per λ and seed, each arm against the reference arm (plan.reference_arm; same c),
on the strict target. The agentic metrics (trajectories.py: each turn and session against its best effort, and each arm
against the reference arm on the same sessions): sections TRAJECTORIES, THOUGHTS and PAIRED TRAJECTORIES, the same
fits.csv giving a lone prefill's time.
"""
import argparse
import csv
import gzip
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

from agentic_prefill import tcp_slo_log
from agentic_prefill.e2.summarize import format_number, percentile, read_jsonl, write_csv
from agentic_prefill.e3 import metrics
from agentic_prefill.e3 import plan as e3_plan
from agentic_prefill.e3 import series
from agentic_prefill.e3 import sessions as e3_sessions
from agentic_prefill.e3 import trajectories

GPUS = 8
# digest.csv: name → (runs.csv's column, the key in it if a dict or list, scale). Times in ms unless named _s.
DIGEST_COLUMNS = {
    "arm": ("arm", None, None), "run": ("run", None, None), "rate": ("rate", None, 1),
    "turns": ("m_turns", None, 1), "cens": ("m_censored", None, 1),
    "active0": ("l_active_start", None, 1), "active1": ("l_active_end", None, 1), "pile_up": ("l_pile_up", None, 1),
    "waiting": ("l_backlog", None, 1), "over": ("l_overloaded", None, 1),
    "ttft50": ("m_ttft_s", "p50", 1e3), "ttft90": ("m_ttft_p90_s", None, 1e3), "ttft99": ("m_ttft_s", "p99", 1e3),
    "tpot50": ("m_tpot_s", "p50", 1e3), "tpot99": ("m_tpot_s", "p99", 1e3),
    "gapmax50": ("m_turn_gap_max_p50_s", None, 1e3), "gapmax99": ("m_turn_gap_max_p99_s", None, 1e3),
    "e2e50_s": ("m_e2e_s", "p50", 1), "e2e99_s": ("m_e2e_s", "p99", 1), "tok_s": ("m_output_tokens_per_s", None, 1),
    "hit": ("m_hit_share", None, 1), "kv": ("s_kv_peak_share", None, 1),
    "forwards": ("s_forwards", None, 1), "f": ("s_f", None, 1), "rho": ("s_rho", None, 1),
    "share1": ("s_carrying_share", 1, 1), "share2": ("s_carrying_share", 2, 1), "share3": ("s_carrying_share", 3, 1),
    "share4": ("s_carrying_share", 4, 1),
    "it50": ("s_iteration_p50_ms", None, 1), "it99": ("s_iteration_p99_ms", None, 1),
    "held": ("d_turn_held_ms", "mean", 1), "held99": ("d_turn_held_ms", "p99", 1), "held_share": ("d_held_share", None, 1),
    "dttft": ("p_ttft_added_ms", None, 1), "de2e": ("p_e2e_added_ms", None, 1)}


def read_optional_jsonl(path: Path) -> list[dict]:
    return read_jsonl(path) if path.exists() else []


def read_turns(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as source:
        return [json.loads(line) for line in source if line.strip()]


def e1_work_weights(path: Path) -> dict[str, float]:
    """w0 = γ/δ in tokens per batching, from E1's fits.csv (its W fits)."""
    weights = {}
    if not path.exists():
        return weights
    with path.open() as source:
        for row in csv.DictReader(source):
            if row.get("fit") != "W" or row.get("status") != "fitted":
                continue
            try:
                gamma_ns = float(row["gamma_us_per_token"]) * 1e3
                delta_ns = float(row["delta_ns_per_token_pair"])
            except (TypeError, ValueError):
                continue
            if delta_ns > 0 and gamma_ns > 0:
                weights.setdefault(row["batching"], gamma_ns / delta_ns)
    return weights


def step_rows(engine_dir: Path, n_ranks: int) -> dict[int, dict[int, dict]]:
    """forward_ct → rank → its step row."""
    by_forward: dict[int, dict[int, dict]] = defaultdict(dict)
    for rank in range(n_ranks):
        path = engine_dir / "plugin_logs" / "steplog" / f"rank{rank}.jsonl"
        if not path.exists():
            continue
        with path.open() as source:
            for line in source:
                if '"record": "step"' not in line:
                    continue
                row = json.loads(line)
                by_forward[row["forward_ct"]][rank] = row
    return by_forward


def read_decisions(engine_dir: Path) -> list[dict]:
    """Replica 0's delayer_decision records, in pass order; empty for an engine without a delayer, or one measured before
    ivsg logged its decisions."""
    path = engine_dir / "plugin_logs" / "steplog" / "rank0.jsonl"
    if not path.exists():
        return []
    with path.open() as source:
        return [json.loads(line) for line in source if '"record": "delayer_decision"' in line]


def waiting_at(by_forward: dict[int, dict[int, dict]], at_ns: int) -> int | None:
    """metrics.waiting_requests, from the step rows: the requests waiting on every replica at at_ns. None without any."""
    last: dict[int, dict] = {}
    for _, ranks in sorted(by_forward.items()):
        for rank, row in ranks.items():
            if row["result_ns"] <= at_ns:
                last[rank] = row
    return sum((row.get("waiting_requests") or 0) for row in last.values()) if last else None


def paired_means(turns: list[dict], reference: list[dict]) -> dict:
    """TTFT and e2e added to the measured turns that the reference run completed too, means in ms."""
    def measured(members: list[dict]) -> dict:
        return {(turn["session"], turn["turn"]): metrics.turn_metrics(turn) for turn in members
                if turn["phase"] == "measured" and not metrics.censored(turn)}
    base = measured(reference)
    pairs = [(values, base[key]) for key, values in measured(turns).items() if key in base]
    return {f"p_{name}_added_ms": statistics.fmean(a[f"{name}_s"] - b[f"{name}_s"] for a, b in pairs) * 1e3
            if pairs else None for name in ("ttft", "e2e")}


def write_digest(path: Path, rows: list[dict]) -> None:
    """DIGEST_COLUMNS of every run, three digits: small enough to leave the node by hand."""
    def cell(row: dict, column: str, key, scale) -> str:
        value = row.get(column)
        if key is not None:
            value = None if value is None else value[key] if isinstance(value, dict) or len(value) > key else None
        if value is None:
            return ""
        if isinstance(value, (bool, str)) or scale is None:
            return str(int(value)) if isinstance(value, bool) else value
        value = float(value) * scale
        return f"{value:.0f}" if abs(value) >= 1000 else f"{value:.3g}"

    lines = [",".join(DIGEST_COLUMNS)] + [",".join(cell(row, *source) for source in DIGEST_COLUMNS.values())
                                          for row in sorted(rows, key=lambda row: (row["c"], row["arm"], row["rate"]))]
    path.write_text("\n".join(lines) + "\n")


def first_chunks_ns(by_forward: dict[int, dict[int, dict]]) -> dict[str, int]:
    """rid → the launch of the first forward that ran a chunk of it."""
    first = {}
    for _, ranks in sorted(by_forward.items()):
        for row in ranks.values():
            for chunk in row.get("chunks", []):
                first.setdefault(chunk["rid"], row["launch_ns"])
    return first


def mechanism(by_forward: dict[int, dict[int, dict]], run: dict, n_ranks: int, work_weight: float | None,
              capacities: list[int] | None) -> dict:
    """The run's mechanism metrics (module docstring) over the forwards launched in its measured window."""
    window = [(forward, ranks) for forward, ranks in sorted(by_forward.items())
              if 0 in ranks and run["warmup_end_ns"] <= ranks[0]["launch_ns"] < run["measured_end_ns"]]
    if not window:
        return {"forwards": 0}
    carrying, histogram, imbalance_tokens, imbalance_work = [], [0] * (n_ranks + 1), [], []
    padded = local = 0
    graph = graph_known = 0
    kv_peak = None
    for _, ranks in window:
        tokens = [sum(chunk["chunk_tokens"] for chunk in ranks.get(rank, {}).get("chunks", [])) for rank in range(n_ranks)]
        count = sum(token > 0 for token in tokens)
        carrying.append(count)
        histogram[count] += 1
        if count:
            imbalance_tokens.append(max(tokens) / statistics.fmean(tokens))
            if work_weight is not None:
                work = [sum(chunk["chunk_tokens"] * (work_weight + chunk["prefix_tokens"] + chunk["chunk_tokens"] / 2)
                            for chunk in ranks.get(rank, {}).get("chunks", [])) for rank in range(n_ranks)]
                imbalance_work.append(max(work) / statistics.fmean(work))
        for rank, row in ranks.items():
            if row.get("padded_tokens") is not None and row.get("local_tokens") is not None:
                padded += row["padded_tokens"]
                local += row["local_tokens"]
            if capacities and row.get("kv_tokens_in_use") is not None and rank < len(capacities):
                share = row["kv_tokens_in_use"] / capacities[rank]
                kv_peak = share if kv_peak is None else max(kv_peak, share)
        if ranks[0].get("graph_mode") is not None:
            graph_known += 1
            graph += ranks[0]["graph_mode"] != "eager"
    intervals = [(later[1][0]["result_ns"] - earlier[1][0]["result_ns"]) / 1e6
                 for earlier, later in zip(window, window[1:]) if later[0] == earlier[0] + 1]
    rho = statistics.fmean(carrying)
    return {"forwards": len(window), "f": sum(c > 0 for c in carrying) / len(window), "rho": rho,
            "f_al": rho / n_ranks, "f_un": 1 - (1 - rho / n_ranks) ** n_ranks,
            "carrying_share": [count / len(window) for count in histogram],
            "I_tok_mean": statistics.fmean(imbalance_tokens) if imbalance_tokens else None,
            "I_tok_p99": percentile(imbalance_tokens, 99),
            "I_work_mean": statistics.fmean(imbalance_work) if imbalance_work else None,
            "I_work_p99": percentile(imbalance_work, 99),
            "iteration_p50_ms": percentile(intervals, 50), "iteration_p99_ms": percentile(intervals, 99),
            "padding_share": (padded - local) / padded if padded else None,
            "graph_share": graph / graph_known if graph_known else None, "kv_peak_share": kv_peak}


def latest_runs(campaign_dir: Path) -> dict[tuple[str, str], dict]:
    """(engine, run) → the run record of its latest finished attempt, with engine_dir."""
    finished = {}
    for step in read_optional_jsonl(campaign_dir / "steps.jsonl"):
        if step["status"] == "finished":
            finished[(step["engine"], step["run"])] = step["engine_dir"]
    runs = {}
    for (engine_name, run_name), engine_dir in finished.items():
        directory = Path(engine_dir)
        if not directory.exists():   # results copied elsewhere: the start's directory name under the campaign
            directory = campaign_dir / directory.name
        records = [record for record in read_optional_jsonl(directory / "records.jsonl")
                   if record["record"] == "run" and record["name"] == run_name]
        if records:
            runs[(engine_name, run_name)] = {**records[-1], "engine_dir": directory}
    return runs


def five_text(values: dict, scale: float = 1.0) -> str:
    return "/".join(format_number(None if values[key] is None else values[key] * scale)
                    for key in ("mean", "p50", "p75", "p99"))


def summarize_campaign(campaign_dir: Path, work_weight: float | None = None, e1_fits: Path | None = None) -> str:
    plan_data = json.loads((campaign_dir / "plan.json").read_text())
    config = e3_plan.read_config(campaign_dir / "e3.yaml")
    campaign = campaign_dir.name
    analysis = config["analysis"]
    reference = e3_plan.reference_arm(config, campaign)
    targets = analysis["targets"]
    engines = {spec["name"]: spec for spec in plan_data["engines"]}
    fits_path = e1_fits or campaign_dir.parent.parent / "e1" / analysis.get("e1_campaign", "small") / "fits.csv"
    weights = e1_work_weights(fits_path)
    configured = work_weight if work_weight is not None else analysis.get("work_weight_tokens")
    runs = latest_runs(campaign_dir)
    sessions = {session.pool_index: session for session in e3_sessions.load_pool(config["workload"])}
    rows, turns_by_run, step_cache, delay_cache, pass_cache = [], {}, {}, {}, {}
    for (engine_name, run_name), record in sorted(runs.items()):
        spec = engines[engine_name]
        turns = read_turns(record["engine_dir"] / "turns" / f"{run_name}.jsonl.gz")
        turns_by_run[(engine_name, run_name)] = turns
        result = metrics.run_metrics(turns, record, targets, record["t_dec_s"])
        if record["engine_dir"] not in step_cache:
            step_cache[record["engine_dir"]] = step_rows(record["engine_dir"], spec["attn_dp_size"])
        readback = record["engine_dir"] / "readback.json"
        capacities = json.loads(readback.read_text()).get("kv_capacity_tokens") if readback.exists() else None
        weight = configured if configured is not None else weights.get(spec["batching"])
        mech = mechanism(step_cache[record["engine_dir"]], record, spec["attn_dp_size"], weight, capacities)
        delay = None
        if spec["alignment"] != "none":
            if record["engine_dir"] not in delay_cache:
                delay_cache[record["engine_dir"]] = (
                    read_decisions(record["engine_dir"]),
                    first_chunks_ns(step_cache[record["engine_dir"]]) if spec["alignment"] == "sglang" else None)
            decisions, first_chunk_ns = delay_cache[record["engine_dir"]]
            delay = metrics.delay_metrics(decisions, turns, record, first_chunk_ns)
        load = metrics.load_metrics(turns, record, sessions, waiting_at(step_cache[record["engine_dir"]],
                                                                        record["measured_end_ns"]), analysis.get("overload"))
        plans = None
        if spec["alignment"] == "tcp_slo":
            if record["engine_dir"] not in pass_cache:
                pass_cache[record["engine_dir"]] = tcp_slo_log.read_passes(
                    record["engine_dir"], spec["attn_dp_size"], steps=step_cache[record["engine_dir"]])
            passes = pass_cache[record["engine_dir"]]
            plans = tcp_slo_log.plan_lines([one for one in passes if record["warmup_end_ns"] <= one["launch_ns"]
                                            < record["measured_end_ns"]], spec["attn_dp_size"])
            plans[0].append(tcp_slo_log.refit_line(passes))
        arm = engine_name[len(spec["layout"]) + 1:]
        rows.append({"engine": engine_name, "arm": arm, "batching": spec["batching"], "alignment": spec["alignment"],
                     "c": spec["chunk_tokens"], "run": run_name, "rate": record["rate"], "seed": record["seed"],
                     "load_factor": record.get("load_factor"), "t_dec_ms": record["t_dec_s"] * 1e3,
                     "sessions": record["sessions"], "spilled": record["spilled_warmup_turns"],
                     "work_weight": weight, **{f"l_{key}": value for key, value in load.items()}, **{f"m_{key}": value for key, value in result.items()},
                     **{f"s_{key}": value for key, value in mech.items()},
                     **{f"d_{key}": value for key, value in (delay or {}).items()},
                     "_metrics": result, "_mech": mech, "_delay": delay, "_plans": plans})
    reference_turns = {(row["c"], row["rate"], row["seed"]): turns_by_run[(row["engine"], row["run"])]
                       for row in rows if row["arm"] == f"{reference}-c{row['c']}"}
    for row in rows:
        base = reference_turns.get((row["c"], row["rate"], row["seed"]))
        if base is not None:
            row.update(paired_means(turns_by_run[(row["engine"], row["run"])], base))
    csv_rows = [{key: (json.dumps(value) if isinstance(value, (dict, list)) else value)
                 for key, value in row.items() if not key.startswith("_")} for row in rows]
    if csv_rows:
        write_csv(campaign_dir / "runs.csv", csv_rows)
        write_digest(campaign_dir / "digest.csv", rows)

    lines = [f"E3 summary: campaign {campaign}, {campaign_dir}",
             f"checkout {(campaign_dir / 'checkout.txt').read_text().strip() if (campaign_dir / 'checkout.txt').exists() else '?'}; "
             f"{len(rows)} measured runs; targets: " + "; ".join(
                 f"{t['name']} S_first = {t['ttft_base_s']:g} s + {t['ttft_per_token_ms']:g} ms·P, S_gap = "
                 f"{t['gap_factor']:g} T_dec" for t in targets)]
    pilot = plan_data.get("pilot")
    if pilot:
        lines.append(f"pilot: knee {format_number(pilot.get('knee_rate'))} sessions/s ({pilot.get('knee_engine')}), "
                     f"T_dec {format_number((pilot.get('t_dec_s') or 0) * 1e3)} ms, reference TTFT "
                     f"{format_number(pilot.get('reference_ttft_s'))} s, TPOT "
                     f"{format_number((pilot.get('reference_tpot_s') or 0) * 1e3)} ms")
    if (campaign_dir / e3_plan.PILOT_FILE).exists():
        own = json.loads((campaign_dir / e3_plan.PILOT_FILE).read_text())
        lines += ["", f"PILOT: knee {format_number(own['knee_rate'])} sessions/s ({own['knee_engine']}), T_dec "
                      f"{format_number((own['t_dec_s'] or 0) * 1e3)} ms (median of the probes), reference TTFT "
                      f"{format_number(own['reference_ttft_s'])} s, TPOT "
                      f"{format_number((own['reference_tpot_s'] or 0) * 1e3)} ms"]
        for name, entry in own["engines"].items():
            lines.append(f"  {name}: {entry['outcome']}, knee {format_number(entry['knee_rate'])}; λ → " + (
                "strict attainment: " + ", ".join(f"{rate:.4g} → {value:.3f}" for rate, value in entry["history"])
                if own.get("criterion", "attainment") == "attainment" else
                ", ".join(f"{rate:.4g} → {'held' if value else 'OVERLOADED'}" for rate, value in entry["history"])))

    lines += ["", "LOAD, per run: λ; sessions started; active sessions, mean over the window's first > last third; pile-up, "
                  "the share of the sessions started that pile up beyond what the draw of sessions does at the warm-up's "
                  "pace (raw: with it); requests waiting when the window closes; held or overloaded over this run"]
    for row in rows:
        lines.append(f"{row['arm']:<40} {row['rate']:>7.4g} s{row['seed']}: {row['sessions']} sessions, active "
                     f"{format_number(row['l_active_start'])} > {format_number(row['l_active_end'])}, pile-up "
                     f"{row['l_pile_up']:+.2f} (raw {row['l_raw_pile_up']:+.2f}), waiting {format_number(row['l_backlog'])}: "
                     + ("OVERLOADED" if row["l_overloaded"] else "held"))

    def group_key(row: dict) -> tuple:
        return row["arm"], row["rate"]

    groups = defaultdict(list)
    for row in rows:
        groups[group_key(row)].append(row)
    pooled = {}
    for key, members in sorted(groups.items()):
        turns = []
        for row in members:
            turns += [{**turn, "session": (row["seed"], turn["session"])}
                      for turn in turns_by_run[(row["engine"], row["run"])]]
        first = members[0]
        result = metrics.run_metrics(turns, runs[(first["engine"], first["run"])], targets, first["t_dec_ms"] / 1e3)
        for rate_key in ("output_tokens_per_s", "new_tokens_per_s"):   # every seed's window counted once
            result[rate_key] /= len(members)
        pooled[key] = (result, members)

    lines += ["", "LATENCY: measured turns, pooled over seeds; mean/p50/p75/p99. TTFT s, TPOT ms, normalized latency "
                  "ms/token, e2e s, TBT ms (every gap of the completed turns)",
              f"{'arm':<40} {'λ':>7} {'n':>5} {'TTFT':<24} {'TPOT':<24} {'norm':<24} {'e2e':<24} {'TBT':<24}"]
    for (arm, rate), (result, members) in pooled.items():
        lines.append(f"{arm:<40} {rate:>7.4g} {result['turns']:>5} {five_text(result['ttft_s']):<24} "
                     f"{five_text(result['tpot_s'], 1e3):<24} {five_text(result['norm_s'], 1e3):<24} "
                     f"{five_text(result['e2e_s']):<24} {five_text(result['tbt_s'], 1e3):<24}")

    lines += ["", "SLO AND FRONT: attainment per target (" + " / ".join(t["name"] for t in targets) + "); TTFT p90 s; "
                  "TBT p99, p99.9 ms; a turn's largest gap p99 ms; censored; spilled warm-up turns; sessions; "
                  "output tokens/s; context hit share (turns after a session's first); queue ms mean/p99 (meta_info)"]
    for (arm, rate), (result, members) in pooled.items():
        lines.append(f"{arm:<40} {rate:>7.4g} " + " / ".join(format_number(result["attainment"][t["name"]])
                                                            for t in targets)
                     + f"  TTFT90 {format_number(result['ttft_p90_s'])}  TBT99 "
                       f"{format_number((result['gap_p99_s'] or 0) * 1e3)} {format_number((result['gap_p999_s'] or 0) * 1e3)}"
                       f"  max99 {format_number((result['turn_gap_max_p99_s'] or 0) * 1e3)}  cens {result['censored']}"
                       f"  spill {sum(row['spilled'] for row in members)}  sess {result['sessions']}"
                       f"  tok/s {result['output_tokens_per_s']:.0f}  hit {format_number(result['hit_share'])}"
                       f"  queue {format_number(result['queue_ms']['mean'])}/{format_number(result['queue_ms']['p99'])}")

    lines += ["", f"GOODPUT Γ: sessions/s per GPU ({GPUS} GPUs) where attainment crosses {analysis['attainment']} "
                  "(log-linear between the loads; '-' if no load pair brackets it)"]
    arms = sorted({arm for arm, _ in pooled})
    for arm in arms:
        points = {t["name"]: [(rate, result["attainment"][t["name"]]) for (a, rate), (result, _) in pooled.items()
                              if a == arm] for t in targets}
        lines.append(f"{arm:<40} " + "  ".join(
            f"{name} {format_number(None if (gamma := metrics.crossing_rate(values, analysis['attainment'])) is None else gamma / GPUS)}"
            for name, values in points.items()))

    lines += ["", "MECHANISM (step log, every forward of the measured window): forwards; iteration p50/p99 ms; f; ρ; "
                  "f_al / f_un; replicas with a chunk 0..d (% of forwards); I_tok mean/p99; I_work mean/p99 (w0); "
                  "padding share; graph share; KV peak"]
    for row in rows:
        mech = row["_mech"]
        if not mech.get("forwards"):
            lines.append(f"{row['arm']:<40} {row['rate']:>7.4g} s{row['seed']}: no forwards in the window")
            continue
        lines.append(f"{row['arm']:<40} {row['rate']:>7.4g} s{row['seed']}: {mech['forwards']} fw, "
                     f"{format_number(mech['iteration_p50_ms'])}/{format_number(mech['iteration_p99_ms'])} ms, "
                     f"f {format_number(mech['f'])}, ρ {format_number(mech['rho'])}, "
                     f"{format_number(mech['f_al'])}/{format_number(mech['f_un'])}, "
                     + "/".join(f"{share * 100:.0f}" for share in mech["carrying_share"])
                     + f", I_tok {format_number(mech['I_tok_mean'])}/{format_number(mech['I_tok_p99'])}, I_work "
                       f"{format_number(mech['I_work_mean'])}/{format_number(mech['I_work_p99'])} "
                       f"(w0 {format_number(row['work_weight'])}), pad {format_number(mech['padding_share'])}, "
                       f"graph {format_number(mech['graph_share'])}, KV {format_number(mech['kv_peak_share'])}")

    delayed = [row for row in rows if row["_delay"] is not None]
    if delayed:
        lines += ["", "REALIZED DELAY (every scheduling pass of the measured window; mean/p50/p75/p99): holds begun in it; "
                      "passes held; ms held; ms per held pass; % of the held passes that were ATOM's decode interval's, "
                      "which its cap does not count; share of the window held; % of holds at the policy's cap "
                      "(SGLang max_delay_passes, ATOM ttft_max_ticks, tcpslo's TTFT objective); what released them; per "
                      "completed turn, ms held "
                      "between its issue and its first token (SGLang: its first chunk, later ones being never held)"]
    for row in delayed:
        delay, head = row["_delay"], f"{row['arm']:<32} {row['rate']:>7.4g} s{row['seed']}: "
        if not delay["decisions"]:
            lines.append(head + "no decision logged (measured before ivsg logged this delayer's?)")
        elif not delay["holds"]:
            lines.append(head + f"0 holds in {delay['decisions']} passes")
        else:
            lines.append(head + f"{delay['holds']} holds, {five_text(delay['hold_passes'])} passes, "
                                f"{five_text(delay['hold_ms'])} ms, {format_number(delay['ms_per_held_pass'])} ms/pass, "
                                f"interval {delay['interval_share'] * 100:.1f}%, "
                                f"held {delay['held_share'] * 100:.1f}%, cap {delay['cap_share'] * 100:.1f}%, "
                         + " ".join(f"{reason} {count}" for reason, count in delay["released"].items())
                         + f"; turns {five_text(delay['turn_held_ms'])} ms")

    planned = [row for row in rows if row["_plans"] is not None]
    if planned:
        section = ["PLANS (sarathi-tcp-slo, every pass of the measured window; tcp_slo_log.py): the replicas' plans, and "
                   "the chunks run as planned; decisions; planning time; the cost model's pass times over the measured "
                   "ones; the factors that fit it to all of the engine's passes"]
        for row in planned:
            head = f"{row['arm']:<32} {row['rate']:>7.4g} s{row['seed']}: "
            texts, failures, warnings = row["_plans"]
            section += [head + text for text in [*texts, *(f"FAIL {failure}" for failure in failures),
                                                 *(f"WARN {warning}" for warning in warnings)]]
        (campaign_dir / "plans.txt").write_text("\n".join(section) + "\n")
        lines += ["", *section]

    comparisons = []
    for row in rows:
        reference_arm = f"{reference}-c{row['c']}"
        if row["arm"] == reference_arm:
            continue
        partner = next((other for other in rows if other["arm"] == reference_arm and other["rate"] == row["rate"]
                        and other["seed"] == row["seed"]), None)
        if partner is None:
            continue
        result = metrics.paired_bootstrap(turns_by_run[(partner["engine"], partner["run"])],
                                          turns_by_run[(row["engine"], row["run"])], targets[0],
                                          row["t_dec_ms"] / 1e3, analysis["bootstrap_resamples"],
                                          analysis["bootstrap_seed"])
        comparisons.append((row, result))
    if comparisons:
        lines += ["", f"PAIRED BOOTSTRAP vs {reference} (same c, λ, seed; {analysis['bootstrap_resamples']} resamples "
                      f"of sessions; {targets[0]['name']} target): Δ = arm - reference [95% interval]: attainment, TTFT "
                      "p90 s, TBT p99 ms"]

        def interval(value, scale=1.0):
            return "-" if value is None else (f"{value[0] * scale:+.3g} [{value[1] * scale:+.3g}, "
                                              f"{value[2] * scale:+.3g}]")

        for row, result in comparisons:
            lines.append(f"{row['arm']:<40} {row['rate']:>7.4g} s{row['seed']}: {interval(result['attainment'])}; "
                         f"{interval(result['ttft_p90_s'])}; {interval(result['gap_p99_s'], 1e3)}")

    if rows:
        lines += trajectory_lines(campaign_dir, config, rows, runs, turns_by_run, step_cache, fits_path, sessions)
    lines += ["", *standing_lines(campaign_dir, plan_data, runs)]
    text = "\n".join(lines) + "\n"
    (campaign_dir / "summary.txt").write_text(text)
    if rows:   # after summary.txt, which does not depend on it
        write_series(campaign_dir, config, rows, runs, turns_by_run, fits_path)
    return text


def write_series(campaign_dir: Path, config: dict, rows: list[dict], runs: dict, turns_by_run: dict,
                 fits_path: Path) -> None:
    """requests.csv and series.csv (series.py): every request's latencies and trajectory, and the metrics over time."""
    effort, _ = trajectories.prepare(config["analysis"], fits_path, [row["t_dec_ms"] / 1e3 for row in rows],
                                     list(turns_by_run.values()))
    measured = [({name: row[name] for name in ("arm", "c", "rate", "seed")}, runs[(row["engine"], row["run"])],
                 turns_by_run[(row["engine"], row["run"])]) for row in rows]
    for name, table in series.tables(measured, effort, e3_plan.reference_arm(config, campaign_dir.name)).items():
        write_csv(campaign_dir / f"{name}.csv", table)


def trajectory_lines(campaign_dir: Path, config: dict, rows: list[dict], runs: dict, turns_by_run: dict,
                     step_cache: dict, fits_path: Path, sessions: dict) -> list[str]:
    """The agentic metrics' sections (trajectories.py) over the measured runs; writes their CSVs."""
    analysis = config["analysis"]
    planned = {index: len(session.turns) for index, session in sessions.items()}
    effort, fit = trajectories.prepare(analysis, fits_path, [row["t_dec_ms"] / 1e3 for row in rows],
                                       list(turns_by_run.values()))
    arm_runs = []
    for row in rows:
        key = (row["engine"], row["run"])
        arm_runs.append(trajectories.read_run(row["arm"], row["c"], runs[key], turns_by_run[key],
                                              step_cache[runs[key]["engine_dir"]], planned, effort))
    for name, table in trajectories.tables(arm_runs).items():
        if table:
            write_csv(campaign_dir / f"{name}.csv", table)
    return trajectories.summary_lines(arm_runs, effort, fit, e3_plan.reference_arm(config, campaign_dir.name),
                                      analysis["bootstrap_resamples"], analysis["bootstrap_seed"])


def standing_lines(campaign_dir: Path, plan_data: dict, runs: dict) -> list[str]:
    """The planned runs not measured, and the failures of every launch of the campaign, each with its time and, unless it was
    made good since, server.log's lines. Made good: its run was measured; or, for an engine that did not start or failed
    its probes, the engine finished a run later."""
    lines = []
    missing = [f"{engine_name} {run['name']}" for engine_name, planned in plan_data["runs"].items() for run in planned
               if (engine_name, run["name"]) not in runs]
    lines.append("NOT MEASURED: " + (", ".join(missing) if missing else "none"))
    failures = read_optional_jsonl(campaign_dir / "failures.jsonl")
    steps = read_optional_jsonl(campaign_dir / "steps.jsonl")   # a failed run has one; a failed start or probe has none
    failed_runs = {(step["engine"], step["run"]) for step in steps if step["status"] == "failed"}

    def made_good(failure: dict) -> str:
        key = failure["engine"], failure.get("run")
        if key in runs:
            return "(measured since)"
        later = any(step["engine"] == failure["engine"] and step["status"] == "finished" and step["time"] > failure["time"]
                    for step in steps)
        return "(started since)" if later and key not in failed_runs else ""

    since = [made_good(failure) for failure in failures]
    lines.append(f"FAILURES: {len(failures)}"
                 + (f" over every launch of the campaign, {since.count('')} not made good since" if failures else ""))
    for failure, resolved in zip(failures, since):
        last = failure["traceback"].strip().splitlines()[-1] if failure.get("traceback") else ""
        lines.append(f"  {time.strftime('%m-%d %H:%M', time.localtime(failure['time']))} {failure['engine']} attempt "
                     f"{failure['attempt']}: {failure['status']}"
                     + (f" at {failure['run']}" if failure.get("run") else "")
                     + (f" {resolved}" if resolved else "") + f": {last}")
        if not resolved:
            lines += [f"    server.log: {line}" for line in failure.get("server_log") or []]
    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("campaign_dir", type=Path)
    parser.add_argument("--work-weight", type=float, help="w0 in tokens, in place of E1's fit")
    parser.add_argument("--e1-fits", type=Path, help="E1's fits.csv, in place of <results>/e1/small/fits.csv")
    arguments = parser.parse_args()
    print(summarize_campaign(arguments.campaign_dir, arguments.work_weight, arguments.e1_fits), end="")
