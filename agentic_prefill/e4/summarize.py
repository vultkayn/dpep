"""E4's summary (run.py's results): runs.csv and summary.txt in the first campaign's directory; summary.txt printed. From
the repository root (native/e4_summarize.sh on the node):
    python3 -m agentic_prefill.e4.summarize <results>/e4/small [<results>/e4/repeat]
Several campaigns are read as one: their runs listed together, the unit costs taken over all of them.

Every measured run (steps.jsonl's finished ones, each its latest attempt) is read from its cluster start's records, turns and
server logs; metrics.py defines every quantity. The window is [warmup_end_ns, measured_end_ns), and the sample is all of
it: every turn issued in it, every request reaching the prefill pool in it, every forward launched in it.

The test (PROTOCOL.md E4, "Falsified if"): per cluster, λ and seed, the CV of Q_P(t) in tokens, closed loop over Poisson
control, which is the same requests in the same order (run.py). Where it is within analysis.falsified_within, H4 is
falsified there; below it ("opposite") the closed loop's queue varies less than the control's, against H4 as well. Where the
control's offered load is 1 or more ("past capacity", metrics.py offered_load) there is no verdict: its queue piles up while
the closed loop slows itself down, so the ratio compares an overload with a bounded queue, not two arrival processes. Beside it:
the detrended CVs' ratio, which shows whether a drift over the window makes the difference, the ratio of the CVs in requests,
and the closed loop over the open one, H4's other comparison. Noise is the standard deviation of that ratio between two
controls of the closed run's requests (metrics.py control_noise): where it is not well below falsified_within, one run's
verdict may be chance, and only more seeds or longer windows settle it.
"""
import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from agentic_prefill.e2.summarize import format_number, write_csv
from agentic_prefill.e3.summarize import read_optional_jsonl, read_turns, standing_lines
from agentic_prefill.e4 import metrics
from agentic_prefill.e4 import plan as e4_plan

LOGS = "plugin_logs"


def latest_runs(campaign_dir: Path) -> dict[tuple[str, str], Path]:
    """(cluster, run) → its latest finished attempt's cluster directory, beside steps.jsonl if the results were moved."""
    runs = {}
    for step in read_optional_jsonl(campaign_dir / "steps.jsonl"):
        if step["status"] == "finished":
            runs[(step["engine"], step["run"])] = campaign_dir / Path(step["engine_dir"]).name
    return runs


def replica_logs(cluster_dir: Path, cluster: dict, role: str) -> list[tuple[dict, list[dict]]]:
    """(server, step log) of every replica of a pool."""
    label = "P" if role == "prefill" else "D"
    return [(server, metrics.read_log(cluster_dir / f"{label}{server['index']}" / LOGS / "steplog" / f"rank{rank}.jsonl"))
            for server in cluster["servers"] if server["role"] == role for rank in range(server["attn_dp_size"])]


def read_cluster(cluster_dir: Path) -> dict:
    """A cluster start's records and logs, read once for all of its runs."""
    records = read_optional_jsonl(cluster_dir / "records.jsonl")
    cluster = next(record for record in records if record["record"] == "engine")
    prefill = [server for server in cluster["servers"] if server["role"] == "prefill"]
    return {"cluster": cluster, "links": [record for record in records if record["record"] == "link"],
            "runs": {record["name"]: record for record in records if record["record"] == "run"},
            "prefill": replica_logs(cluster_dir, cluster, "prefill"), "decode": replica_logs(cluster_dir, cluster, "decode"),
            "pd_logs": [metrics.read_log(cluster_dir / f"P{server['index']}" / LOGS / "pd_log" / "rank0.jsonl")
                        for server in prefill]}


def pool_load(logs: list[tuple[dict, list[dict]]], start_ns: int, end_ns: int) -> dict:
    """A pool's load over the window: its replicas' mean busy share, their tokens, their mean batch, and its GPU seconds
    (each replica's busy time on its GPUs)."""
    loads = [(server, metrics.server_load(log, start_ns, end_ns)) for server, log in logs]
    seconds = (end_ns - start_ns) / metrics.NS
    return {"busy": statistics.fmean(load["busy"] for _, load in loads),
            "prefill_tokens": sum(load["prefill_tokens"] for _, load in loads),
            "decode_tokens": sum(load["decode_tokens"] for _, load in loads),
            "batch": statistics.fmean(load["batch"] for _, load in loads),
            "gpu_s": sum(load["busy"] * seconds * server["tp_size"] / server["attn_dp_size"] for server, load in loads)}


def analyse(name: str, start: dict, cluster_dir: Path, analysis: dict) -> dict:
    """One run's quantities, but r*, which needs the campaign's unit costs (add_ratio)."""
    run = start["runs"][name]
    window = run["warmup_end_ns"], run["measured_end_ns"]
    turns = read_turns(cluster_dir / "turns" / f"{name}.jsonl.gz")
    requests = metrics.prefill_requests(turns, start["pd_logs"], [log for _, log in start["prefill"]])
    tokens, counts = metrics.queue_series(requests, *window, analysis["sample_s"])
    in_window = [request for request in requests if window[0] <= request.arrival_ns < window[1]]
    prefill, decode = (pool_load(start[pool], *window) for pool in ("prefill", "decode"))
    busy_s = prefill["busy"] * run["measured_s"] * len(start["prefill"])   # of one server each
    noise = metrics.control_noise(requests, (run["start_ns"], *window), prefill["prefill_tokens"] / busy_s,
                                  analysis["sample_s"], analysis["noise_draws"], run["seed"]) \
        if run["mode"] == "closed" and busy_s and prefill["prefill_tokens"] else None
    return {"run": run, "cluster": start["cluster"], "window": window, "requests": requests, "noise": noise,
            "arrived": len(in_window), "unfinished": sum(not request.chunks for request in in_window),
            "work_per_s": sum(request.work_tokens for request in in_window) / run["measured_s"],
            "tokens": metrics.queue_statistics(tokens, analysis["sample_s"], analysis["autocorrelation_lags_s"]),
            "counts": metrics.queue_statistics(counts, analysis["sample_s"], analysis["autocorrelation_lags_s"]),
            **metrics.growth(requests, tokens, *window), "load": metrics.offered_load(requests, *window),
            "stages": metrics.stage_means(requests, *window),
            "dispersion": metrics.dispersion(requests, *window, analysis["windows_s"]),
            "round_trip": metrics.round_trip(requests) if run["mode"] != "poisson" else {"n": 0},
            "prefill_pool": prefill, "decode_pool": decode}


def add_ratio(result: dict, costs: dict, analysis: dict) -> None:
    servers = result["cluster"]["servers"]
    share = sum(s["tp_size"] for s in servers if s["role"] == "prefill") / sum(s["tp_size"] for s in servers)
    result["share"], result["ratio"] = share, {}
    if costs["prefill_s"] and costs["decode_s"]:
        result["ratio"] = metrics.ratio_statistics(result["requests"], *result["window"], analysis["windows_s"],
                                                   costs["prefill_s"], costs["decode_s"], share,
                                                   analysis["ratio_tolerance"])


def csv_row(result: dict) -> dict:
    run, latency = result["run"], result["run"]["metrics"]
    row = {"cluster": run["engine"], "mode": run["mode"], "load_factor": run["load_factor"], "rate": run["rate"],
           "seed": run["seed"], "turns": latency["turns"], "censored": latency["censored"],
           "attainment_strict": next(iter(latency["attainment"].values())), "ttft_mean_s": latency["ttft_s"]["mean"],
           "ttft_p50_s": latency["ttft_s"]["p50"], "ttft_p90_s": latency["ttft_p90_s"],
           "ttft_p99_s": latency["ttft_s"]["p99"], "tpot_p50_s": latency["tpot_s"]["p50"], "tbt_p99_s": latency["gap_p99_s"],
           "output_tokens_per_s": latency["output_tokens_per_s"], "hit_share": latency["hit_share"],
           "requests": result["arrived"], "requests_without_prefill": result["unfinished"],
           "work_tokens_per_s": result["work_per_s"], "prefill_busy": result["prefill_pool"]["busy"],
           "decode_busy": result["decode_pool"]["busy"], "decode_batch": result["decode_pool"]["batch"]}
    for unit in ("tokens", "counts"):
        statistics_of = result[unit]
        row |= {f"q_{unit}_{key}": value for key, value in statistics_of.items() if key != "autocorrelation"}
        row |= {f"q_{unit}_autocorrelation_{lag}s": value for lag, value in statistics_of["autocorrelation"].items()}
    row |= {"cv_ratio_noise": result["noise"], "q_growth": result["growth"], "offered_load": result["load"]}
    row |= {f"stage_{stage}": value for stage, value in result["stages"].items()}
    for width, value in result["dispersion"].items():
        row |= {f"D_{width}s": value["D"], f"D_rel_{width}s": value["D_rel"]}
    for width, value in result["ratio"].items():
        row |= {f"r_{width}s_{key}": (value or {}).get(key) for key in ("p10", "p50", "p90", "own_miss", "best_share",
                                                                       "best_miss")}
    keys = ("n", "new", "previous_output", "recomputed", "recomputed_share", "sent_gib", "sent_gib_p99", "decode_held",
            "transfer_ms_p50", "transfer_ms_p99", "gib_s_rank")
    return row | {f"round_trip_{key}": result["round_trip"].get(key) for key in keys}


def table(header: list[str], rows: list[list]) -> list[str]:
    cells = [header] + [[cell if isinstance(cell, str) else format_number(cell) for cell in row] for row in rows]
    widths = [max(len(row[column]) for row in cells) for column in range(len(header))]
    return ["  ".join(cell.ljust(width) if column == 0 else cell.rjust(width)
                      for column, (cell, width) in enumerate(zip(row, widths))).rstrip() for row in cells]


def summarize_campaigns(campaign_dirs: list[Path]) -> str:
    """The summary's text (module docstring), written with runs.csv into the first directory."""
    plans = [json.loads((path / "plan.json").read_text()) for path in campaign_dirs]
    analysis, results, links = plans[0]["analysis"], [], {}
    for campaign_dir in campaign_dirs:
        by_start = defaultdict(list)
        for (_, name), cluster_dir in latest_runs(campaign_dir).items():
            by_start[cluster_dir].append(name)
        for cluster_dir, names in by_start.items():
            start = read_cluster(cluster_dir)
            results += [analyse(name, start, cluster_dir, analysis) for name in names]
            for link in start["links"]:
                key = (start["cluster"]["name"], link["prefill"], link["decode"])
                links[key] = min(link["gb_s_rank"], links.get(key, float("inf")))
    costs = metrics.unit_costs([{"prefill_gpu_s": result["prefill_pool"]["gpu_s"],
                                 "prefill_tokens": result["prefill_pool"]["prefill_tokens"],
                                 "decode_gpu_s": result["decode_pool"]["gpu_s"],
                                 "decode_tokens": result["decode_pool"]["decode_tokens"]} for result in results])
    for result in results:
        add_ratio(result, costs, analysis)
    results.sort(key=lambda result: (result["run"]["engine"], result["run"]["rate"], result["run"]["seed"],
                                     e4_plan.MODES.index(result["run"]["mode"])))
    write_csv(campaign_dirs[0] / "runs.csv", [csv_row(result) for result in results])

    def key(result: dict) -> list:
        run = result["run"]
        return [f"{run['engine']} s{run['seed']} {run['mode']}", f"{run['rate']:.4g}"]

    lags, widths = [f"{lag:g}" for lag in analysis["autocorrelation_lags_s"]], [f"{w:g}" for w in analysis["windows_s"]]
    pilot = plans[0].get("pilot")
    lines = [f"E4 {' + '.join(path.name for path in campaign_dirs)}: {len(results)} runs; checkout "
             f"{(campaign_dirs[0] / 'checkout.txt').read_text().strip()}"
             + (f"; pilot: knee {pilot['knee_rate']:.4g} sessions/s" if pilot else ""),
             "sample: each run's whole measured window (all its turns, requests and forwards); λ in sessions/s", ""]
    if (campaign_dirs[0] / e4_plan.PILOT_FILE).exists():
        found = json.loads((campaign_dirs[0] / e4_plan.PILOT_FILE).read_text())
        lines += [f"PILOT: knee {format_number(found['knee_rate'])} sessions/s ({found['search_outcome']}); λ → strict "
                  "attainment: " + "; ".join(", ".join(f"{rate:.4g} → {value:.3f}" for rate, value in entry["history"])
                              for entry in found["engines"].values()), ""]

    def microseconds(cost: float | None) -> str:
        return format_number(None if cost is None else cost * 1e6)

    within = analysis["falsified_within"]
    cells = defaultdict(dict)
    for result in results:
        cells[(result["run"]["engine"], result["run"]["rate"], result["run"]["seed"])][result["run"]["mode"]] = result
    rows, verdicts = [], defaultdict(int)
    for (engine_name, rate, seed), modes in cells.items():
        if "closed" not in modes or "poisson" not in modes:
            continue
        cv = {mode: result["tokens"]["cv"] for mode, result in modes.items()}
        ratio, says = metrics.verdict(cv["closed"], cv["poisson"], within, modes["poisson"]["load"])
        over_open, _ = metrics.verdict(cv["closed"], cv.get("open"), within)
        detrended, _ = metrics.verdict(modes["closed"]["tokens"]["cv_detrended"],
                                       modes["poisson"]["tokens"]["cv_detrended"], within)
        in_requests, _ = metrics.verdict(modes["closed"]["counts"]["cv"], modes["poisson"]["counts"]["cv"], within)
        verdicts[says] += 1
        rows.append([f"{engine_name} s{seed}", f"{rate:.4g}", cv["closed"], cv.get("open"), cv["poisson"], ratio,
                     modes["closed"]["noise"], detrended, in_requests, over_open,
                     "/".join(format_number(modes[mode]["load"] if mode in modes else None) for mode in e4_plan.MODES),
                     "/".join(format_number(modes[mode]["growth"] if mode in modes else None) for mode in e4_plan.MODES),
                     says])
    if rows:
        lines += [f"H4: CV of Q_P(t) in tokens, closed loop / Poisson control; falsified where within {within:.0%} "
                  f"({', '.join(f'{count} {says}' for says, count in sorted(verdicts.items()))}). Noise sd: the ratio's "
                  "between two controls (modelled); within twice it of 1 is chance. Past capacity (the control's load >= 1; load and "
                  "growth: QUEUE) the control piles up while the closed loop slows down: the ratio says nothing of H4",
                  *table(["cluster", "λ", "closed", "open", "poisson", "closed/poisson", "noise sd", "detrended",
                          "in requests", "closed/open", f"load {'/'.join(e4_plan.MODES)}", "growth", "H4"], rows), ""]

    lines += ["QUEUE: Q_P(t) in tokens, sampled every "
              f"{analysis['sample_s'] * 1e3:g} ms; drift = second half / first half; load = tokens that reached the "
              "pool over those it could compute in the window; growth = Q_P at its end less at its start, over the tokens that "
              f"reached it; autocorrelation at {', '.join(lags)} s; reqs = mean in requests",
              *table(["run", "λ", "mean", "cv", "cv detr", "p50", "p99", "p99/p50", "empty", "drift", "load", "growth",
                      *(f"ac {lag}s" for lag in lags), "reqs", "cv reqs"],
                     [[*key(r), r["tokens"]["mean"], r["tokens"]["cv"], r["tokens"]["cv_detrended"], r["tokens"]["p50"],
                       r["tokens"]["p99"], r["tokens"]["p99_over_p50"], r["tokens"]["empty"], r["tokens"]["drift"],
                       r["load"], r["growth"],
                       *(r["tokens"]["autocorrelation"][lag] for lag in lags), r["counts"]["mean"], r["counts"]["cv"]]
                      for r in results]), "",
              "ARRIVALS at the prefill pool: D(w) = Var N(w) / E N(w) in tokens; rel = over independent arrivals of the same "
              "sizes (1 = Poisson). Few disjoint windows at 60 s: read it over seeds and loads",
              *table(["run", "λ", "requests", "work tok/s", *(f"D {w}s" for w in widths), *(f"rel {w}s" for w in widths)],
                     [[*key(r), str(r["arrived"]), r["work_per_s"], *(r["dispersion"][w]["D"] for w in widths),
                       *(r["dispersion"][w]["D_rel"] for w in widths)] for r in results]), "",
              "DEMAND: r*(w), the prefill share of the GPUs that matches a window's demand, at "
              f"{microseconds(costs['prefill_s'])} GPU µs per token computed and {microseconds(costs['decode_s'])} per token "
              "decoded; miss = share of windows the static share is off by "
              f"> {analysis['ratio_tolerance']:.0%}: the cluster's own, then the best static one's",
              *table(["run", "λ", "own share", *(f"{what} {w}s" for w in widths
                                                 for what in ("r* p10-p90", "own miss", "best miss"))],
                     [[*key(r), r["share"], *(cell for w in widths for cell in (
                         ["-", None, None] if not r["ratio"].get(w) else
                         [f"{r['ratio'][w]['p10']:.2f}-{r['ratio'][w]['p90']:.2f}", r["ratio"][w]["own_miss"],
                          r["ratio"][w]["best_miss"]]))] for r in results]), "",
              "ROUND TRIP, per measured later turn (means): tokens computed beyond its new ones, KV sent; colocated, both are 0",
              *table(["run", "λ", "n", "new", "prev output", "recomputed", "share", "GiB sent", "p99", "decode held",
                      "transfer ms p50", "p99"],
                     [[*key(r), str(r["round_trip"]["n"]), *(r["round_trip"].get(name) for name in (
                         "new", "previous_output", "recomputed", "recomputed_share", "sent_gib", "sent_gib_p99", "decode_held",
                         "transfer_ms_p50", "transfer_ms_p99"))] for r in results if r["round_trip"]["n"]]), "",
              "STAGES: mean requests of the prefill pool waiting for their decode server's KV, waiting, computed, sending; "
              "busy = share of the window with a forward on the GPU",
              *table(["run", "λ", *metrics.STAGES, "P busy", "D busy", "D batch"],
                     [[*key(r), *r["stages"].values(), r["prefill_pool"]["busy"], r["decode_pool"]["busy"],
                       r["decode_pool"]["batch"]] for r in results]), "",
              "LATENCY of the measured turns (s; TPOT and TBT ms); hit = later turns whose previous prompt was cached",
              *table(["run", "λ", "turns", "cens", "attain", "TTFT mean", "p50", "p90", "p99", "TPOT p50", "TBT p99",
                      "out tok/s", "hit"],
                     [[*key(r), str(m["turns"]), str(m["censored"]), next(iter(m["attainment"].values())),
                       m["ttft_s"]["mean"], m["ttft_s"]["p50"], m["ttft_p90_s"], m["ttft_s"]["p99"],
                       m["tpot_s"]["p50"] and m["tpot_s"]["p50"] * 1e3, m["gap_p99_s"] and m["gap_p99_s"] * 1e3,
                       m["output_tokens_per_s"], m["hit_share"]] for r in results for m in [r["run"]["metrics"]]]), "",
              "LINKS: the link probe's rate per GPU, GiB/s, the lowest of the cluster's starts: "
              + ", ".join(f"{name} {prefill}->{decode} {rate:.1f}" for (name, prefill, decode), rate in sorted(links.items())),
              ""]
    for campaign_dir, plan_data in zip(campaign_dirs, plans):
        lines += [f"{campaign_dir.name}:", *standing_lines(campaign_dir, plan_data, latest_runs(campaign_dir))]
    text = "\n".join(lines) + "\n"
    (campaign_dirs[0] / "summary.txt").write_text(text)
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("campaign_dirs", type=Path, nargs="+")
    print(summarize_campaigns(parser.parse_args().campaign_dirs), end="")
