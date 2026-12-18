"""agentic_prefill/native/weekend.sh and agentic_prefill/weekend.py, the node's weekend, with stand-ins for the scripts
the sequence runs: a driver that finishes every run of the real plan it is given. The grids, the order, what a failed check
or smoke leaves out, sarathi-tcp-slo's corrected costs, resuming, results set aside, the deadline. CPU only; from the
repository root, not beside tests/test_p1_check.py, whose processes weekend.sh takes for the node's:
    python3 -m unittest tests.test_weekend
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

from agentic_prefill import weekend
from agentic_prefill.e3 import plan as e3_plan

REPOSITORY = Path(__file__).resolve().parents[1]
NATIVE = REPOSITORY / "agentic_prefill" / "native"
COMMIT = re.search(r"^sglang_commit: *([0-9a-f]+)", (NATIVE / "native.yaml").read_text(), re.MULTILINE).group(1)
VERSION = f"1.0.1.dev9+g{COMMIT[:9]}"
LAST_NIGHT = "1.0.1.dev9+g83c3d0611"
PILOT = {"criterion": "overload", "knee_rate": 0.1655, "highest_knee_rate": 0.196, "reference_ttft_s": 0.5,
         "reference_tpot_s": 0.04, "t_dec_s": 0.01, "search_outcome": {"E": "bracketed"}}
STAND_IN = f'''"""Does what the script it stands for leaves behind; FAKE_FAIL: the checks, campaigns or campaign/alignment
whose runs fail."""
import json, os, shutil, subprocess, sys
from dataclasses import asdict
from pathlib import Path
name, arguments = sys.argv[1], sys.argv[2:]
sys.path.insert(0, {str(REPOSITORY)!r})
results = Path(os.environ["IV_DATA"]) / "native" / "results"
failing = os.environ.get("FAKE_FAIL", "").split()
with open(os.environ["FAKE_CALLS"], "a") as output:
    output.write(" ".join([name, *arguments]) + "\\n")
if name in ("p2_check", "tcpslo_check") and arguments[0] == "run":
    (results / name).mkdir(parents=True, exist_ok=True)
    failed = [arm for arm in arguments[2:] if name in failing or arm in failing] or ([name] if name in failing else [])
    (results / name / "summary.txt").write_text("".join(f"FAIL {{arm}}: lockstep\\n" for arm in failed)
                                                + f"VERDICT: {{'FAILED' if failed else 'PASSED'}} (3 arms)\\n")
elif name.endswith("_run"):
    import importlib
    experiment, campaign = name[:-4], arguments[0]
    if os.environ.get("FAKE_DRIVER") == campaign:   # one that runs until it is stopped
        sys.exit(subprocess.run([sys.executable, "-m", f"agentic_prefill.{{experiment}}.run", campaign],
                                cwd=os.environ["FAKE_DRIVERS"]).returncode)
    plan_module = importlib.import_module(f"agentic_prefill.{{experiment}}.plan")
    config = Path(arguments[arguments.index("--config") + 1])
    result = plan_module.plan(plan_module.read_config(config), campaign)
    directory = results / experiment / campaign
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copy(config, directory / f"{{experiment}}.yaml")
    if experiment in ("e3", "e4") and result.from_pilot:
        plan_module.resolve_rates(result, json.loads((results / experiment / result.loads["from"] / "pilot.json").read_text()))
    (directory / "plan.json").write_text(json.dumps({{"engines": [asdict(spec) for spec in result.engines]}}))
    failed = campaign in failing
    if experiment in ("e3", "e4") and result.is_search:
        (directory / "pilot.json").write_text(json.dumps({{**{PILOT!r}, **({{"knee_rate": None}} if failed else {{}})}}))
    whole = failed
    with (directory / "steps.jsonl").open("a") as steps:
        for spec in result.engines:
            broken = whole or f"{{campaign}}/{{getattr(spec, 'alignment', '')}}" in failing
            failed = failed or broken
            for run in result.runs[spec.name]:
                if not getattr(run, "warmup", False) and not broken:
                    steps.write(json.dumps({{**asdict(run), "engine": spec.name, "run": run.name, "status": "finished"}}) + "\\n")
    print(f"12:00:00 campaign {{campaign}}: all or some runs finished", flush=True)
    sys.exit(int(failed))
elif name == "e3_summarize" and "tcp_slo" in arguments[0]:
    off = "costs_off" in failing and not arguments[0].endswith("refit")
    (results / "e3" / arguments[0] / "plans.txt").write_text("PLANS\\nx: refit: latency=1.500 prefill=1.000 decodes=1.200 "
        "chunks=0.900 tokens=1.000 moe=1.000 (median |error|: 20%)\\n" + ("x: WARN costs: predicted 20% off\\n" if off else ""))
elif name.endswith("_summarize"):
    (results / name.split("_")[0] / arguments[0] / ("digest.csv" if name.startswith("e3") else "summary.txt")).write_text("x\\n")
'''


class GridsTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.results = Path(directory.name)

    def test_the_grids(self):
        self.assertEqual(sorted(weekend.GRIDS["cut-first"]), sorted([*weekend.STEPS, "e3:sweep@cut"]))
        for step in weekend.GRIDS["cut-first"]:
            self.assertTrue(weekend.read_plan(step, self.results).engines, step)
        cut, whole = (weekend.read_plan(step, self.results) for step in ("e3:sweep@cut", "e3:sweep"))
        self.assertLess({spec.name for spec in cut.engines}, {spec.name for spec in whole.engines})
        self.assertEqual({spec.name for spec in whole.engines} - {spec.name for spec in cut.engines},
                         {spec.name for spec in whole.engines if spec.chunk_tokens == 64 or spec.chunk_tokens == 4096
                          and spec.alignment not in ("none", "tcp_slo")})
        hours = {grid: float(re.search(r"estimate: ([0-9.]+) h", weekend.describe(steps, self.results)).group(1))
                 for grid, steps in weekend.GRIDS.items()}
        self.assertAlmostEqual(hours["cut-first"], hours["full"], delta=0.11)
        self.assertLess(hours["cut"], 75)   # without any result yet

    def test_the_pilots_a_step_needs(self):
        self.assertEqual(weekend.with_pilots(["e3:sweep", "e4:repeat", "e3:qwen35_pilot", "e3:qwen35_small"], self.results),
                         ["e3:pilot", "e3:sweep", "e4:pilot", "e4:repeat", "e3:qwen35_pilot", "e3:qwen35_small"])

    def test_without_a_policy(self):
        config = weekend.without(yaml.safe_load(e3_plan.DEFAULT_CONFIG.read_text()), {"atom", "work_aware", "tcp_slo"})
        for campaign in ("load_sweep", "sweep"):
            self.assertEqual({spec.alignment for spec in e3_plan.plan(config, campaign).engines}, {"none", "sglang"})
        self.assertNotIn("smoke_tcp_slo", config["campaigns"])


@unittest.skipUnless(all(shutil.which(tool) for tool in ("bash", "setsid", "pgrep", "pkill")), "the script's tools")
class WeekendTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        scripts = self.root / "native"
        scripts.mkdir()
        for name in ("weekend.sh", "env.sh", "sequence.sh", "e3_stop.sh"):
            shutil.copy(NATIVE / name, scripts / name)
        (self.root / "stand_in.py").write_text(STAND_IN)
        for name in ("01_install_sglang", "04_tune_moe", "p2_check", "tcpslo_check", "figures", "e3_figures",
                     *(f"e{index}_{what}" for index in (1, 2, 3, 4) for what in ("run", "summarize"))):
            (scripts / f"{name}.sh").write_text(f'cd "{REPOSITORY}"; exec "{sys.executable}" "{self.root}/stand_in.py" {name} "$@"\n')
        self.script = scripts / "weekend.sh"
        shim = self.root / "data" / "native" / "venv" / "bin" / "python"
        shim.parent.mkdir(parents=True)
        shim.write_text(f'#!/usr/bin/env bash\nif [ "${{1:-}}" = -c ]; then case "$2" in *mooncake*) echo '
                        f'{re.search("mooncake_version: *.?([0-9.a-z]+)", (NATIVE / "native.yaml").read_text()).group(1)} ;; '
                        f'*) echo {VERSION} ;; esac; exit; fi\nexport PYTHONPATH="$PYTHONPATH:{self.root}/stubs"\n'
                        f'exec "{sys.executable}" "$@"\n')
        shim.chmod(0o755)
        self.stubs, self.models = self.root / "stubs", self.root / "models"
        self.stubs.mkdir()
        (self.stubs / "huggingface_hub.py").write_text(
            f"import os\ndef snapshot_download(model, local_files_only):\n    path = '{self.models}/' + model\n"
            "    assert os.path.isdir(path)\n    return path\n")
        for model in ("Qwen/Qwen3.5-35B-A3B", "Qwen/Qwen3.5-122B-A10B"):
            (self.models / model).mkdir(parents=True)
            (self.models / model / "model.safetensors.index.json").write_text('{"weight_map": {"w": "shard"}}')
            (self.models / model / "shard").touch()
        self.results = self.root / "data" / "native" / "results"
        self.calls = self.root / "calls"
        self.environment = {**os.environ, "IV_DATA": str(self.root / "data"), "IV_REPO": str(REPOSITORY), "WEEKEND_MIN_FREE_GB": "0",
                            "IV_CUDA_HOME": str(self.root), "IV_CUDA_COMPAT_DIR": str(self.root),
                            "PYTHONDONTWRITEBYTECODE": "1", "FAKE_CALLS": str(self.calls), "FAKE_DRIVERS": str(self.root / "drivers"),
                            "USER": os.environ.get("USER") or "test"}
        self.last_night()

    def last_night(self) -> None:
        """The pilots, and load_sweep's 24 runs on the build before."""
        for experiment in ("e3", "e4"):
            (self.results / experiment / "pilot").mkdir(parents=True)
            (self.results / experiment / "pilot" / "pilot.json").write_text(json.dumps(PILOT))
        result = e3_plan.plan(e3_plan.read_config(), "load_sweep")
        e3_plan.resolve_rates(result, PILOT)
        directory = self.results / "e3" / "load_sweep"
        lines = []
        for spec in result.engines:
            if spec.alignment in ("none", "sglang", "atom"):
                (directory / f"{spec.name}-1").mkdir(parents=True)
                (directory / f"{spec.name}-1" / "readback.json").write_text(json.dumps({"server_info": {"version": LAST_NIGHT}}))
                lines += [json.dumps({"engine": spec.name, "run": run.name, "status": "finished", "rate": run.rate, "warmup_s": 600,
                                      "measured_s": 600, "engine_dir": str(directory / f"{spec.name}-1")})
                          for run in result.runs[spec.name]]
        (directory / "steps.jsonl").write_text("\n".join(lines) + "\n")

    def run_script(self, *arguments: str, **environment: str) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(self.script), *arguments], env={**self.environment, **environment},
                              capture_output=True, text=True, timeout=100)

    def drivers(self) -> list[str]:
        """The checks and campaigns that ran, in order."""
        lines = self.calls.read_text().splitlines() if self.calls.exists() else []
        return [" ".join(line.split()[:2 if "_run" in line else 1]) for line in lines if re.match(r"\w+_(run|check|moe) ", line)]

    def report(self) -> str:
        return sorted((self.results / "weekend").glob("*/report.txt"))[-1].read_text()

    def engines(self, campaign: str) -> set[str]:
        plan = json.loads((self.results / "e3" / campaign / "plan.json").read_text())
        return {spec["alignment"] for spec in plan["engines"]}

    def test_the_steps_then_again(self):
        steps = ("e3:load_sweep", "e3:sweep@cut", "e3:sweep", "e2:qwen122_full_eager")
        done = self.run_script("run", "--foreground", *steps)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(self.drivers(), ["p2_check", "tcpslo_check", "e3_run smoke_tcp_slo", "04_tune_moe", "e2_run qwen122_smoke",
                                          "e3_run load_sweep", "e3_run sweep", "e3_run sweep", "e2_run qwen122_full_eager"])
        calls = self.calls.read_text()
        self.assertIn("--accept-other-build", re.search("e3_run load_sweep.*", calls).group())
        self.assertNotIn("--accept-other-build", re.search("e3_run sweep.*", calls).group())
        self.assertIn("e2/e2_qwen122.yaml", calls)
        report = self.report()
        for expected in ("cost model: within 10%", "e3/load_sweep/digest.csv (2 bytes)", "qwen122_full_eager/summary.txt",
                         "p2_check VERDICT: PASSED", "the sequence ended"):
            self.assertIn(expected, report)
        self.assertNotIn("!!", report)
        self.assertEqual(self.engines("sweep"), {"none", "sglang", "atom", "work_aware", "tcp_slo"})
        self.calls.unlink()
        self.run_script("run", "--foreground", *steps)   # everything is kept, nothing is set aside
        self.assertNotIn("e3_run load_sweep", self.drivers())
        self.assertIn("e3:sweep: nothing left to run", self.report())
        self.assertFalse(list((self.results / "e3").glob("*set-aside*")))

    def test_failed_checks(self):
        self.run_script("run", "--foreground", "e3:load_sweep", "e3:qwen35_pilot", "e3:qwen35_small", "e1:qwen122_graphs",
                        FAKE_FAIL="d4-sep-atom-i4-q5000-w5235 tcpslo_check qwen35_smoke/atom qwen122_smoke")
        self.assertEqual(self.engines("load_sweep"), {"none", "sglang", "atom"})
        self.assertEqual(self.engines("qwen35_small"), {"none", "sglang"})
        self.assertNotIn("e3_run smoke_tcp_slo", self.drivers())
        self.assertNotIn("e1_run qwen122_graphs", self.drivers())
        report = self.report()
        for expected in ("!! work_aware is left out of E3: p2_check failed", "!! tcp_slo is left out of E3",
                         "left out of E3 on qwen35, their smoke failed: atom", "!! e1 on qwen122 is skipped",
                         "e1:qwen122_graphs: skipped, its smoke failed", "the sequence ended"):
            self.assertIn(expected, report)

    def test_corrected_costs(self):
        self.run_script("run", "--foreground", "e3:load_sweep", FAKE_FAIL="costs_off")
        self.assertEqual(self.drivers()[2:], ["e3_run smoke_tcp_slo", "e3_run smoke_tcp_slo_refit", "e3_run load_sweep"])
        corrected = self.results / "e3" / "tcp_slo_costs_refit.json"
        own, base = (json.loads(path.read_text()) for path in (corrected, REPOSITORY / "agentic_prefill/e3/tcp_slo_costs.json"))
        self.assertNotEqual(own["constants"], base["constants"])
        config = yaml.safe_load((self.results / "e3" / "load_sweep" / "e3.yaml").read_text())
        self.assertEqual(config["alignments"]["tcp_slo"]["flags"]["tcp_slo_cost_model"], str(corrected))

    def test_results_that_cannot_be_resumed(self):
        sweep = self.results / "e3" / "sweep"
        sweep.mkdir()
        sweep.joinpath("steps.jsonl").write_text(json.dumps({
            "engine": "S-D4-separate-none-c512", "run": "L1-s0", "status": "finished", "rate": 0.026}) + "\n")   # another pilot's
        self.run_script("run", "--foreground", "e3:sweep@cut")
        self.assertEqual(len(list((self.results / "e3").glob("sweep-set-aside-*"))), 1)
        pilot = self.results / "e3" / "pilot" / "pilot.json"
        pilot.write_text(json.dumps({**PILOT, "knee_rate": 0.2}))
        self.calls.unlink()
        refused = self.run_script("run", "--foreground", "e3:load_sweep")   # 24 runs: not renamed without asking
        self.assertEqual((refused.returncode, self.drivers()), (1, []))
        self.assertIn("load_sweep's finished runs cannot be resumed", refused.stderr)

    def test_the_weights_come_later(self):
        shard = self.models / "Qwen/Qwen3.5-122B-A10B" / "shard"
        shard.unlink()
        done = self.run_script("run", "--foreground", "e1:qwen122_graphs", "e2:qwen35_full_eager")
        self.assertIn("is not downloaded yet", done.stdout)
        self.assertEqual(self.drivers(), ["e2_run qwen35_full_eager"])
        self.assertIn("e1:qwen122_graphs: skipped, Qwen/Qwen3.5-122B-A10B is not downloaded", self.report())

    def test_the_deadline(self):
        driver = self.root / "drivers" / "agentic_prefill" / "e3"
        driver.mkdir(parents=True)
        (driver / "run.py").write_text("import time\ntime.sleep(90)\n")
        done = self.run_script("run", "--foreground", "--hours", "0.003", "e3:qwen35_pilot", "e2:qwen35_full_eager",
                               FAKE_DRIVER="qwen35_smoke", WEEKEND_POLL_S="1")
        self.assertEqual(self.drivers(), ["e3_run qwen35_smoke"], done.stdout)
        self.assertIn("e2:qwen35_full_eager: not started, the budget is over", self.report())
        left = subprocess.run(["pgrep", "-f", f"{self.script} _run"], capture_output=True, text=True)
        self.assertEqual(left.stdout, "")   # the watcher too: it would stop any later experiment


if __name__ == "__main__":
    unittest.main()
