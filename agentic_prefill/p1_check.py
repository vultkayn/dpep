"""The summary of agentic_prefill/native/p1_check.sh, the GPU check of phase 1 of the ATOM PrefillDelayer port, before
phase 2 builds on it. Standard library only:
    python3 -m agentic_prefill.p1_check <results>/p1_check
Writes summary.txt into that directory and prints it: the lines to type back, from "P1 CHECK" to "VERDICT".

Every arm is one engine, its directory holding arm.env, status.txt (one line per step), server.log,
bench_<client>.jsonl (sglang.benchmark.serving's result) and gsm8k.log. Samples: each client's statistics are
sglang.benchmark.serving's over every request of its run (n = its requests, given as done/sent); gsm8k's accuracy is
over the file's first n questions (n given: P1_GSM8K_QUESTIONS, 200 by default, fewer if the file holds fewer); the
delayer checks read the engine's whole server.log.

FAIL, per arm (then the verdict):
- the engine did not start, did not finish its steps, or no longer ran after its clients;
- a client stopped by its timeout (a hang, most likely), failed, or completed fewer requests than it sent;
- after the killed client, no request answered (the abort);
- with the ATOM delayer built (attention DP, or a decode interval):
  - init: not one "ATOMPrefillDelayer initialized" line per TP rank with the expected dp_size, dp_rank and
    is_leader (a leader is a DP rank's first TP rank: only leaders add their values to the all-reduce, the port's
    deviation from ATOM);
  - any "all_reduce failed": on a failed collective the delayer admits the prefill rather than hang, so a broken
    collective shows only there and as a delayer without effect;
  - lockstep: two TP ranks whose "[ATOMPrefillDelayer stats]" lines differ at the same total, or a rank without
    one while others have them (every rank decides from the same reduced values: the counters are the same on all
    ranks unless the decisions diverged);
  - with a decode interval under separate batching, hold_decode_interval still 0 at the last total (the prefill's
    execution notice did not arm the interval);
- with the delayer not built, any "initialized" line.
WARN: tracebacks in server.log; no stats line at all; ranks whose last totals differ (the last line of one rank may
be lost at the stop); gsm8k not run, or its accuracy more than the tolerance below the reference arm's (the first
arm without a delayer that ran gsm8k): GSM8K_TOLERANCE at GSM8K_QUESTIONS questions, times sqrt(GSM8K_QUESTIONS / n)
at n, the fewer of the two arms' (a standard error scales as 1/sqrt(n)); gsm8k run on another number of questions
than the reference arm's (a resumed run with another P1_GSM8K_QUESTIONS: not the same questions).
"""
import json
import math
import re
import sys
from pathlib import Path

CLIENTS = ("c2", "c32", "c128")
GSM8K_TOLERANCE = 0.04   # ~2 standard errors of an accuracy near 0.9 over GSM8K_QUESTIONS questions
GSM8K_QUESTIONS = 200    # p1_check.sh's default (P1_GSM8K_QUESTIONS)
INIT = re.compile(r"ATOMPrefillDelayer initialized: dp_size=(\d+) dp_rank=(\d+) is_leader=(True|False)")
STATS = re.compile(r"\[ATOMPrefillDelayer stats\] (total=(\d+)\b.*?)\s*$")
TP_RANK = re.compile(r"\bTP(\d+)\b")
HOLD_INTERVAL = re.compile(r"\bhold_decode_interval=(\d+)")
ACCURACY = re.compile(r"^Accuracy: ([0-9.]+)", re.MULTILINE)
ALL_REDUCE_FAILED = "ATOMPrefillDelayer all_reduce failed"
TRACEBACK = "Traceback (most recent call last)"


def read_env(path: Path) -> dict:
    """KEY=VALUE lines."""
    values = {}
    if path.exists():
        for line in path.read_text().splitlines():
            name, separator, value = line.partition("=")
            if separator:
                values[name.strip()] = value.strip()
    return values


def read_status(path: Path) -> tuple[dict, bool | None]:
    """status.txt: {step: {rc, s, prompts}}, and whether the server still ran after the clients (None: not
    recorded). A step's last line wins."""
    steps, alive = {}, None
    if path.exists():
        for line in path.read_text().splitlines():
            fields = line.split()
            if len(fields) >= 2 and fields[0] == "step":
                steps[fields[1]] = dict(field.split("=", 1) for field in fields[2:] if "=" in field)
            elif len(fields) == 2 and fields[0] == "server_alive":
                alive = fields[1] == "yes"
    return steps, alive


def last_json(path: Path) -> dict | None:
    """The last JSON line of a file the client appends to, or None."""
    if not path.exists():
        return None
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    try:
        return json.loads(lines[-1]) if lines else None
    except json.JSONDecodeError:
        return None


def tp_rank(line: str, end: int) -> int:
    """The TP rank in the log line's prefix ("[time DP0 TP3 EP3 PID..]"), before index end; 0 without one (TP 1)."""
    match = TP_RANK.search(line, 0, end)
    return int(match.group(1)) if match else 0


def expected_delayer(env: dict) -> dict | None:
    """{tp rank: (dp_size, dp_rank, is_leader)} the delayer should report, or None where it is not built (no
    attention DP and no decode interval: a warning, no delayer)."""
    tp_size, attn_dp = int(env.get("TP_SIZE", 8)), int(env.get("ATTN_DP_SIZE", 1))
    if attn_dp <= 1 and int(env.get("DECODE_INTERVAL", 0)) == 0:
        return None
    ranks_per_dp = tp_size // attn_dp
    dp_size = attn_dp if attn_dp > 1 else 1
    return {tp: (dp_size, tp // ranks_per_dp if dp_size > 1 else 0, tp % ranks_per_dp == 0) for tp in range(tp_size)}


def delayer_checks(log: str, env: dict) -> tuple[list[str], list[str], list[str]]:
    """The ATOM delayer's checks on server.log: (lines to print, failures, warnings)."""
    expected = expected_delayer(env)
    inits, stats = {}, {}
    all_reduce_failed = 0
    for line in log.splitlines():
        if ALL_REDUCE_FAILED in line:
            all_reduce_failed += 1
        match = INIT.search(line)
        if match:
            inits[tp_rank(line, match.start())] = (int(match.group(1)), int(match.group(2)), match.group(3) == "True")
            continue
        match = STATS.search(line)
        if match:
            stats.setdefault(tp_rank(line, match.start()), {})[int(match.group(2))] = match.group(1)
    if expected is None:
        if inits:
            return [], [f"delayer: {len(inits)} 'initialized' lines, but no delayer should be built"], []
        return ["delayer: not built (no attention DP, no decode interval), as expected"], [], []

    lines, failures, warnings = [], [], []
    wrong = [f"TP{tp} {got or 'missing'} (expected dp_size, dp_rank, is_leader = {want})"
             for tp, want in expected.items() if (got := inits.get(tp)) != want]
    leaders = ",".join(str(tp) for tp, (_, _, leader) in sorted(expected.items()) if leader)
    dp_size = next(iter(expected.values()))[0]
    if wrong:
        failures.append("init: " + "; ".join(wrong))
    init_text = (f"init {len(inits)}/{len(expected)} {'WRONG' if wrong else 'ok'} "
                 f"(dp_size {dp_size}, leaders TP{leaders})")
    if all_reduce_failed:
        failures.append(f"'all_reduce failed' {all_reduce_failed} times: the delayer admitted instead of deciding")

    stats_text = "no stats line"
    if not stats:
        warnings.append("no '[ATOMPrefillDelayer stats]' line (fewer decisions than LOG_EVERY?)")
    else:
        silent = sorted(set(expected) - set(stats))
        if silent:
            failures.append(f"lockstep: no stats line from TP{','.join(map(str, silent))} while others have them")
        ranks = sorted(set(stats) & set(expected))
        common = sorted(set.intersection(*(set(stats[tp]) for tp in ranks)))
        differing = [total for total in common if len({stats[tp][total] for tp in ranks}) > 1]
        if differing:
            total = differing[0]
            versions = {}
            for tp in ranks:
                versions.setdefault(stats[tp][total], []).append(tp)
            split = " | ".join(f"TP{','.join(map(str, tps))}: {text}" for text, tps in versions.items())
            failures.append(f"lockstep: stats differ at {len(differing)} of {len(common)} totals; first {split}")
        last_totals = {tp: max(stats[tp]) for tp in ranks}
        if len(set(last_totals.values())) > 1:
            warnings.append("last stats totals differ by rank: "
                            + ", ".join(f"TP{tp} {total}" for tp, total in last_totals.items()))
        stats_text = (f"stats {'identical' if not differing else 'DIFFER'} on {len(ranks)} ranks at "
                      f"{len(common)} totals")
        if common:
            last = stats[ranks[0]][common[-1]]
            lines.append(f"  last stats: {last}")
            held = HOLD_INTERVAL.search(last)
            if (int(env.get("DECODE_INTERVAL", 0)) > 0 and env.get("BATCHING") == "sep"
                    and held and int(held.group(1)) == 0):
                failures.append("decode interval: hold_decode_interval=0 at the last total (never armed)")
    return [f"delayer: {init_text}; all_reduce failed {all_reduce_failed}; {stats_text}"] + lines, failures, warnings


def gsm8k_tolerance(questions: int) -> float:
    """The accuracy drop that warns, at this many questions: GSM8K_TOLERANCE scaled as a standard error."""
    return round(GSM8K_TOLERANCE * math.sqrt(GSM8K_QUESTIONS / max(questions, 1)), 3)


def number(value, digits: int = 1) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def summarize_arm(directory: Path) -> dict:
    """One arm: its table rows, delayer lines, gsm8k accuracy, failures and warnings."""
    env = read_env(directory / "arm.env")
    steps, alive = read_status(directory / "status.txt")
    arm = {"name": directory.name, "env": env, "rows": [], "lines": [], "failures": [], "warnings": [],
           "accuracy": None, "questions": None, "abort": "-"}
    failures, warnings = arm["failures"], arm["warnings"]
    start = steps.get("server_start")
    if start is None or start.get("rc") != "0":
        failures.append("the engine did not start (server.log's last lines)" if start else "never started")
        return arm
    if not (directory / "DONE").exists():
        failures.append("unfinished (the driver stopped, or still runs)")

    for client in CLIENTS:
        step = steps.get(client)
        result = last_json(directory / f"bench_{client}.jsonl") or {}
        sent = int(step["prompts"]) if step and step.get("prompts", "").isdigit() else None
        completed = result.get("completed")
        done = f"{'-' if completed is None else completed}/{'-' if sent is None else sent}"
        arm["rows"].append([client, done,
                            number(result.get("request_throughput"), 2), number(result.get("output_throughput"), 0),
                            f"{number(result.get('median_ttft_ms'), 0)}/{number(result.get('p99_ttft_ms'), 0)}",
                            f"{number(result.get('median_itl_ms'))}/{number(result.get('p99_itl_ms'))}"])
        if step is None:
            failures.append(f"{client}: not run")
        elif step.get("rc") == "124":
            failures.append(f"{client}: still running after its timeout ({step.get('s')} s): a hang?")
        elif step.get("rc") == "down":
            failures.append(f"{client}: the engine was down")
        elif step.get("rc") != "0":
            failures.append(f"{client}: client exit {step.get('rc')} (bench_{client}.log)")
        elif completed is None or sent is None or completed < sent:
            failures.append(f"{client}: {completed} of {sent} requests completed")

    probe = steps.get("abort_probe")
    arm["abort"] = "ok" if probe and probe.get("rc") == "0" else ("-" if probe is None else "FAIL")
    if probe is None:
        failures.append("abort: not run")
    elif probe.get("rc") != "0":
        failures.append(f"abort: no answer after the killed client (curl exit {probe.get('rc')})")

    step = steps.get("gsm8k")
    log = directory / "gsm8k.log"
    match = ACCURACY.search(log.read_text(errors="replace")) if log.exists() else None
    arm["accuracy"] = float(match.group(1)) if match else None
    if step and step.get("prompts", "").isdigit():
        arm["questions"] = int(step["prompts"])
    if step is None or step.get("rc") == "nodata":
        warnings.append("gsm8k: not run (no questions: IV_GSM8K)")
    elif step.get("rc") != "0" or match is None:
        warnings.append(f"gsm8k: exit {step.get('rc')}, no accuracy (gsm8k.log)")

    if alive is False:
        failures.append("the engine no longer ran after its clients (server.log)")
    server_log = (directory / "server.log").read_text(errors="replace") if (directory / "server.log").exists() else ""
    tracebacks = server_log.count(TRACEBACK)
    if tracebacks:
        warnings.append(f"{tracebacks} tracebacks in server.log")
    if env.get("DELAYER") == "atom":
        lines, delayer_failures, delayer_warnings = delayer_checks(server_log, env)
        arm["lines"] += lines
        failures += delayer_failures
        warnings += delayer_warnings
    return arm


def summarize(results: Path) -> str:
    meta = read_env(results / "meta.env")
    # In the order they ran: arm.env is written once, at the arm's start.
    directories = sorted((directory for directory in results.iterdir() if (directory / "arm.env").is_file()),
                         key=lambda directory: (directory / "arm.env").stat().st_mtime)
    arms = [summarize_arm(directory) for directory in directories]
    out = [f"P1 CHECK  SGLang {meta.get('SGLANG_VERSION', '?')}  {meta.get('MODEL', '?')}  "
           f"checkout {meta.get('CHECKOUT', '?')}  ({len(arms)} arms)"]
    width = max([len(arm["name"]) for arm in arms] + [3])
    out.append(f"{'arm':<{width}}  client done      req/s  out_tok/s  TTFT_ms p50/p99  ITL_ms p50/p99")
    for arm in arms:
        for client, done, rate, tokens, ttft, itl in arm["rows"]:
            out.append(f"{arm['name']:<{width}}  {client:<6} {done:<9} {rate:>5}  {tokens:>9}  {ttft:>15}  {itl:>14}")
    reference = next((arm for arm in arms if arm["env"].get("DELAYER") == "none" and arm["accuracy"] is not None), None)
    out.append(f"{'arm':<{width}}  abort  gsm8k/n    checks")
    for arm in arms:
        accuracy = arm["accuracy"]
        if reference and accuracy is not None:
            questions = min(arm["questions"] or GSM8K_QUESTIONS, reference["questions"] or GSM8K_QUESTIONS)
            tolerance = gsm8k_tolerance(questions)
            if accuracy < reference["accuracy"] - tolerance:
                arm["warnings"].append(f"gsm8k {accuracy:.3f} < {reference['name']}'s {reference['accuracy']:.3f}"
                                       f" - {tolerance:g} (tolerance at {questions} questions)")
            if arm["questions"] != reference["questions"]:
                arm["warnings"].append(f"gsm8k over {arm['questions']} questions, {reference['name']}'s over "
                                       f"{reference['questions']}: not the same questions")
        gsm8k = "-" if accuracy is None else f"{accuracy:.3f}/{arm['questions'] or '?'}"
        checks = arm["lines"][0] if arm["lines"] else "-"
        out.append(f"{arm['name']:<{width}}  {arm['abort']:<5}  {gsm8k:<9}  {checks}")
        out += [f"{arm['name']:<{width}}  {line.strip()}" for line in arm["lines"][1:]]
    for arm in arms:
        out += [f"FAIL {arm['name']}: {failure}" for failure in arm["failures"]]
    for arm in arms:
        out += [f"WARN {arm['name']}: {warning}" for warning in arm["warnings"]]
    failed = [arm["name"] for arm in arms if arm["failures"]]
    if not arms:
        out.append("VERDICT: NOTHING RAN")
    elif failed:
        out.append(f"VERDICT: FAILED ({', '.join(failed)})")
    else:
        out.append(f"VERDICT: PASSED ({len(arms)} arms"
                   + (f", {sum(len(arm['warnings']) for arm in arms)} warnings)" if any(a["warnings"] for a in arms)
                      else ")"))
    return "\n".join(out) + "\n"


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__.split("\n\n")[0])
        return 2
    results = Path(argv[0])
    text = summarize(results)
    (results / "summary.txt").write_text(text)
    print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
