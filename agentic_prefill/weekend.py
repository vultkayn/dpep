"""What native/weekend.sh asks before and between its steps (CPU only): which campaigns, in which order, the hours they
still need; whether a campaign's results can be resumed; E3's config without the policies whose
check failed; sarathi-tcp-slo's cost model corrected from its smoke run. From the repository root:
    python3 -m agentic_prefill.weekend plan --results <dir> [--grid full|cut|cut-first] [<step> ...]

A step is <experiment>:<campaign>; its config is the experiment's, or the one of the campaign's model (config_path).
e3:sweep@cut is sweep without most of its c = 64 and c = 4096 engines (cut_sweep), in sweep's results: the whole sweep,
run later, skips them.
"""
import argparse
import copy
import dataclasses
import importlib
import json
import re
import sys
from pathlib import Path

import yaml

from agentic_prefill import tcp_slo_log
from agentic_prefill.e2 import run as e2_run

DIRECTORY = Path(__file__).resolve().parent
# The user's order (2026-12-18).
STEPS = ["e3:load_sweep", "e3:sweep", "e4:repeat",
         "e2:qwen35_full_eager", "e3:qwen35_pilot", "e3:qwen35_small", "e3:qwen35_load_sweep",
         "e1:qwen122_graphs", "e2:qwen122_full_eager", "e3:qwen122_pilot", "e3:qwen122_small", "e3:qwen122_load_sweep",
         "e3:qwen122_d2_pilot", "e3:qwen122_d2_small", "e3:qwen122_d2_load_sweep"]
# The cut version, ~60 h: every experiment and model of STEPS, but not small, whose separate arms at c = 512 load_sweep has
# (at other loads), nor L-D2, and sweep at c = 512 only.
CUT = ["e3:load_sweep", "e4:repeat", "e2:qwen35_full_eager", "e3:qwen35_pilot", "e3:qwen35_load_sweep",
       "e1:qwen122_graphs", "e2:qwen122_full_eager", "e3:qwen122_pilot", "e3:qwen122_load_sweep", "e3:sweep@cut"]
GRIDS = {"full": STEPS, "cut": CUT, "cut-first": CUT + [step for step in STEPS if step not in CUT]}
CHECKS_HOURS = {"p2_check": 0.6, "tcpslo_check": 0.85, "tune": 0.5}   # measured or estimated (README)
SAME_FOR_OTHER_ARMS = "83c3d0611"   # load_sweep's build of 2026-12-17: the pin differs by sarathi-tcp-slo and by the
                                    # rounding of work_aware's exchanged cost, two policies it did not run


def split(step: str) -> tuple[str, str]:
    experiment, _, campaign = step.removesuffix("@cut").partition(":")
    assert experiment in ("e1", "e1b", "e2", "e3", "e4") and campaign, (step, "not <experiment>:<campaign>")
    return experiment, campaign


def model_key(campaign: str) -> str:
    """The model's prefix of a campaign's name: qwen35, qwen122, or none for Qwen3-Coder."""
    match = re.match(r"(qwen35|qwen122)_", campaign)
    return match.group(1) if match else ""


def config_path(experiment: str, campaign: str, results: Path) -> Path:
    """The campaign's config. E4's repeat is small with another seed, read together with it: the config small was
    measured with, if it has results."""
    measured = results / "e4" / "small" / "e4.yaml"
    if step_is_repeat(experiment, campaign) and measured.exists() and (results / "e4" / "small" / "steps.jsonl").exists():
        return measured
    key = model_key(campaign)
    return DIRECTORY / experiment / f"{experiment}{'_' + key if key else ''}.yaml"


def step_is_repeat(experiment: str, campaign: str) -> bool:
    return (experiment, campaign) == ("e4", "repeat")


def modules(experiment: str):
    return (importlib.import_module(f"agentic_prefill.{experiment}.plan"),
            importlib.import_module(f"agentic_prefill.{experiment}.run"))


def results_dir(step: str, results: Path) -> Path:
    experiment, campaign = split(step)
    if experiment != "e4":
        return results / experiment / campaign
    plan_module, _ = modules("e4")
    return results / "e4" / plan_module.results_name(plan_module.read_config(config_path("e4", campaign, results)), campaign)


def cut_sweep(config: dict) -> dict:
    """E3's config with sweep at c = 512, and at 4096 only sarathi-tcp-slo (its one c) and its references."""
    config = copy.deepcopy(config)
    sweep = config["campaigns"]["sweep"]
    sweep["chunk_tokens"] = [512, 4096]
    sweep["exclude"] = [{"batching": ["mixed"], "alignment": ["sglang", "atom", "work_aware"]},
                        {"batching": ["separate"], "alignment": ["tcp_slo"]},
                        {"chunk_tokens": [512], "alignment": ["tcp_slo"]},
                        {"chunk_tokens": [4096], "alignment": ["sglang", "atom", "work_aware"]}]
    return config


def read_plan(step: str, results: Path):
    experiment, campaign = split(step)
    plan_module, _ = modules(experiment)
    config = plan_module.read_config(config_path(experiment, campaign, results))
    return plan_module.plan(cut_sweep(config) if step.endswith("@cut") else config, campaign)


def pilot_path(step: str, result, results: Path) -> Path | None:
    """The pilot.json that the step's loads come from."""
    experiment, _ = split(step)
    if experiment not in ("e3", "e4") or not result.from_pilot:
        return None
    return results / experiment / result.loads["from"] / "pilot.json"


def pilot_found(path: Path) -> bool:
    """Whether a pilot ended with a knee."""
    pilot = json.loads(path.read_text()) if path.exists() else {}
    return pilot.get("knee_rate") is not None and "running" not in pilot.get("search_outcome", {}).values()


def left(step: str, results: Path) -> tuple[int, int, float]:
    """(engines, runs, hours) the step still needs, by its planner's estimate of the engines with runs left; a pilot's runs
    are not known ahead: 0."""
    experiment, _ = split(step)
    plan_module, _ = modules(experiment)
    result, directory = read_plan(step, results), results_dir(step, results)
    if experiment in ("e3", "e4") and result.is_search:
        if pilot_found(directory / "pilot.json"):
            return 0, 0, 0.0
        return len(result.engines), 0, sum(plan_module.estimate_s(result).values()) / 3600
    finished = e2_run.finished_runs(directory)
    runs = {name: [run for run in runs if (name, run.name) not in finished] for name, runs in result.runs.items()}
    measured = {name: sum(not getattr(run, "warmup", False) for run in some) for name, some in runs.items()}
    engines = [spec for spec in result.engines if measured[spec.name]]
    result = dataclasses.replace(result, engines=engines, runs=runs)
    seconds = plan_module.estimate_s(result) if experiment in ("e3", "e4") else plan_module.estimate_s(result.config, result)
    return len(engines), sum(measured.values()), sum(seconds.values()) / 3600


def builds(directory: Path) -> set[str]:
    """The SGLang versions of a campaign's finished runs."""
    found = set()
    for step in e2_run.read_steps(directory):
        readback = directory / Path(step.get("engine_dir") or "-").name / "readback.json"
        if step["status"] == "finished" and readback.exists():
            found.add(json.loads(readback.read_text())["server_info"]["version"])
    return found


def check_resume(step: str, results: Path, version: str) -> str | None:
    """Why the step's finished runs cannot be resumed (another build's, or of other loads or windows), None if they can.
    E1 and E2 have no alignment policy and no pilot: theirs are kept, as their drivers do."""
    experiment, _ = split(step)
    directory = results_dir(step, results)
    if experiment in ("e1", "e1b", "e2") or not e2_run.finished_runs(directory):
        return None
    plan_module, run_module = modules(experiment)
    if experiment == "e3":
        others = {build for build in builds(directory) if build != version}
        if step == "e3:load_sweep":
            others = {build for build in others if SAME_FOR_OTHER_ARMS not in build}
        if others:
            return f"measured on SGLang {', '.join(sorted(others))}"
    result = read_plan(step, results)
    pilot = pilot_path(step, result, results)
    if pilot is not None:
        if not pilot_found(pilot):
            return None   # no load to compare with before its pilot
        plan_module.resolve_rates(result, json.loads(pilot.read_text()))
    try:
        if experiment == "e3":
            run_module.check_plan(directory, result)
        else:
            run_module.check_finished(result, directory)
    except AssertionError as error:
        return str(error)[:300]
    return None


def without(config: dict, dropped: set[str]) -> dict:
    """E3's config without the alignments in dropped, nor the campaigns they leave empty."""
    config = copy.deepcopy(config)
    for name, campaign in list(config["campaigns"].items()):
        campaign["alignments"] = {key: value for key, value in campaign["alignments"].items() if key not in dropped}
        if "arms" in campaign:
            campaign["arms"] = [arm for arm in campaign["arms"] if arm.split("-", 1)[1] not in dropped]
        for entry in campaign.get("exclude", []):
            if "alignment" in entry:
                entry["alignment"] = [key for key in entry["alignment"] if key not in dropped]
        campaign["exclude"] = [entry for entry in campaign.get("exclude", []) if entry.get("alignment", True)]
        if not campaign["alignments"] or campaign.get("arms") == []:
            del config["campaigns"][name]
    return config


def write_config(source: Path, output: Path, dropped: set[str], costs: Path | None, cut: bool) -> None:
    """source without the dropped alignments, with sweep cut if cut, sarathi-tcp-slo's cost model replaced by costs, and
    then with smoke_tcp_slo_refit, smoke_tcp_slo with it."""
    config = yaml.safe_load(source.read_text())
    config = without(cut_sweep(config) if cut else config, dropped)
    if costs is not None and "tcp_slo" in config["alignments"]:
        config["alignments"]["tcp_slo"]["flags"]["tcp_slo_cost_model"] = str(costs)
        if "smoke_tcp_slo" in config["campaigns"]:
            config["campaigns"]["smoke_tcp_slo_refit"] = copy.deepcopy(config["campaigns"]["smoke_tcp_slo"])
    output.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))


def refit(plans: Path, source: Path, output: Path) -> str:
    """Corrects the cost model when a smoke run's plans.txt says that its pass times are more than 10% off
    (tcp_slo_log.py): "kept", "refit" with output written, or "off" if plans.txt gives no factors."""
    text = plans.read_text()
    if "WARN costs:" not in text:
        return "kept"
    lines = re.findall(r"refit: ((?:\w+=[0-9.]+ )+)\(median", text)
    if not lines:
        return "off"
    factors = {name: float(value) for name, value in (item.split("=") for item in lines[-1].split())}
    output.write_text(json.dumps(tcp_slo_log.scale(json.loads(source.read_text()), factors), indent=2) + "\n")
    return "refit"


def unfinished_alignments(campaign_dir: Path) -> list[str]:
    """The alignments of an E3 campaign with an engine that has no finished run."""
    engines = json.loads((campaign_dir / "plan.json").read_text())["engines"]
    finished = {engine for engine, _ in e2_run.finished_runs(campaign_dir)}
    return sorted({spec["alignment"] for spec in engines if spec["name"] not in finished})


def with_pilots(steps: list[str], results: Path) -> list[str]:
    """The steps, each preceded by the pilot its loads need if neither it nor an earlier step gives one."""
    ordered = []
    for step in steps:
        pilot = pilot_path(step, read_plan(step, results), results)
        if pilot is not None and not pilot_found(pilot):
            needed = f"{split(step)[0]}:{pilot.parent.name}"
            if needed not in ordered:
                ordered.append(needed)
        if step not in ordered:
            ordered.append(step)
    return ordered


def gates(steps: list[str]) -> list[str]:
    """The checks and smoke campaigns before the steps: E3's policies on Qwen3-Coder, then each other model's own."""
    found = []
    if any(split(step)[0] == "e3" and split(step)[1] in ("load_sweep", "sweep") for step in steps):
        found += ["p2_check", "tcpslo_check", "e3:smoke_tcp_slo"]
    for key, experiments in (("qwen35", ("e3",)), ("qwen122", ("e1", "e2", "e3"))):
        needed = [experiment for experiment in experiments
                  if any(split(step)[0] == experiment and model_key(split(step)[1]) == key for step in steps)]
        if needed and key == "qwen122":
            found.append("tune")
        found += [f"{experiment}:{key}_smoke" for experiment in needed]
    return found


def describe(steps: list[str], results: Path) -> str:
    total, done = 0.0, (0, 0, 0.0)
    lines = [f"{'step':<30}{'engines':>8}{'runs':>6}{'hours':>7}{'ends at':>9}"]
    for name in [*gates(steps), *steps]:
        if name in CHECKS_HOURS:
            engines, runs, hours = 0, 0, CHECKS_HOURS[name]
        else:
            engines, runs, hours = left(name, results)
        if name.endswith("@cut"):
            done = engines, runs, hours
        elif name + "@cut" in steps[:steps.index(name)] if name in steps else False:   # what the cut one leaves of it
            engines, runs, hours = engines - done[0], runs - done[1], hours - done[2]
        total += hours
        lines.append(f"{name:<30}{engines or '-':>8}{runs or '-':>6}{hours:>7.1f}{total:>9.1f}")
    return "\n".join([*lines, f"estimate: {total:.1f} h"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "steps"):
        command = commands.add_parser(name)
        command.add_argument("steps", nargs="*")
        command.add_argument("--results", type=Path, required=True)
        command.add_argument("--grid", choices=GRIDS, default="full")
    command = commands.add_parser("resume")
    command.add_argument("step")
    command.add_argument("--results", type=Path, required=True)
    command.add_argument("--version", required=True)
    command = commands.add_parser("hours")
    command.add_argument("step")
    command.add_argument("--results", type=Path, required=True)
    command = commands.add_parser("config")
    command.add_argument("step")
    command.add_argument("--results", type=Path, required=True)
    command.add_argument("--drop", nargs="*", default=[])
    command.add_argument("--costs", type=Path)
    command.add_argument("--output", type=Path, required=True)
    command = commands.add_parser("refit")
    command.add_argument("plans", type=Path)
    command.add_argument("output", type=Path)
    command.add_argument("--source", type=Path, default=tcp_slo_log.COSTS)
    command = commands.add_parser("unfinished")
    command.add_argument("campaign_dir", type=Path)
    arguments = parser.parse_args()
    if arguments.command in ("plan", "steps"):
        steps = with_pilots(arguments.steps or GRIDS[arguments.grid], arguments.results)
        print("\n".join([*gates(steps), "--", *steps]) if arguments.command == "steps"
              else describe(steps, arguments.results))
    elif arguments.command == "resume":
        reason = check_resume(arguments.step, arguments.results, arguments.version)
        if reason is not None:
            print(reason)
            sys.exit(3)
    elif arguments.command == "hours":
        print(f"{left(arguments.step, arguments.results)[2]:.1f}")
    elif arguments.command == "config":
        # E3's policies only: the other experiments have no check that drops one. Prints the config to run.
        source = config_path(*split(arguments.step), arguments.results)
        cut = arguments.step.endswith("@cut")
        if arguments.step.startswith("e3:") and (arguments.drop or arguments.costs is not None or cut):
            write_config(source, arguments.output, set(arguments.drop), arguments.costs, cut)
            source = arguments.output
        print(source)
    elif arguments.command == "refit":
        print(refit(arguments.plans, arguments.source, arguments.output))
    else:
        print(" ".join(unfinished_alignments(arguments.campaign_dir)))


if __name__ == "__main__":
    main()
