"""agentic_prefill/native/overnight.sh, the node's night of E3, with stand-ins for the scripts it runs (the install, the
GPU check, E3's driver, summary and figures; E2's, on a stand-in of branch hybrid-qwen35 in a clone of its own): the
order of the steps, what ends E3 and what does not, the branch's worktree, results of another build set aside, a pilot
kept. CPU only; needs aiohttp, numpy and yaml; from the repository root:
    python3 -m pytest -q tests/test_overnight.py
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import yaml

from agentic_prefill.e3 import plan as e3_plan

REPOSITORY = Path(__file__).resolve().parents[1]
NATIVE = REPOSITORY / "agentic_prefill" / "native"
E3_CONFIG = REPOSITORY / "agentic_prefill" / "e3" / "e3.yaml"
COMMIT = re.search(r"^sglang_commit: *([0-9a-f]+)", (NATIVE / "native.yaml").read_text(), re.MULTILINE).group(1)
VERSION = f"1.0.1.dev9+g{COMMIT[:9]}"
E2_QWEN35 = "e2_run qwen35_full_eager --config agentic_prefill/e2/e2_qwen35.yaml --foreground"
STAND_IN = f'''#!{sys.executable}
"""Writes what the script it stands for writes; FAKE_FAIL: the steps that fail, as <name> or <name>*<times>."""
import json, os, shutil, sys, time
from pathlib import Path
name, arguments = Path(sys.argv[0]).stem, sys.argv[1:]
results = Path(os.environ["IV_DATA"]) / "native" / "results"
calls = Path(os.environ["FAKE_CALLS"])
with calls.open("a") as output:
    output.write(" ".join([name, *arguments]) + "\\n")
def fails(step):
    for entry in os.environ.get("FAKE_FAIL", "").split():
        failing, _, times = entry.partition("*")
        if failing == step:
            return calls.read_text().count(f"e3_run {{step}} ") <= int(times or 99)
    return False
if name == "p2_check" and arguments[0] == "run":
    (results / "p2_check").mkdir(parents=True, exist_ok=True)
    verdict = "FAIL d4-sep-atom: lockstep\\nVERDICT: FAILED (d4-sep-atom)" if fails("p2_check") else "VERDICT: PASSED (3 arms)"
    (results / "p2_check" / "summary.txt").write_text("P2 CHECK\\n" + verdict + "\\n")
elif name == "e3_run":
    campaign = arguments[0]
    time.sleep(float(os.environ.get("FAKE_E3_S", 0)))
    directory = results / "e3" / campaign
    directory.mkdir(parents=True, exist_ok=True)
    config = arguments[arguments.index("--config") + 1] if "--config" in arguments else {str(E3_CONFIG)!r}
    shutil.copy(config, directory / "e3.yaml")
    failed = fails(campaign)
    if not failed:
        with (directory / "steps.jsonl").open("a") as steps:
            steps.write(json.dumps({{"engine": "E", "run": "r", "status": "finished", "engine_dir": "E-1"}}) + "\\n")
    if campaign == "pilot":
        (directory / "pilot.json").write_text(json.dumps(
            {{"knee_rate": None if failed else 0.4, "search_outcome": {{"E": "running" if failed else "bracketed"}}}}))
    print(f"12:00:00 campaign {{campaign}}: {{0 if failed else 2}} of 2 runs finished", flush=True)
    sys.exit(int(failed))
elif name == "e2_run":
    directory = results / "e2" / arguments[0]
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "repo").write_text(os.environ["IV_REPO"] + "\\n" + os.getcwd())
    failed = fails("e2")
    print(f"12:00:00 campaign {{arguments[0]}}: {{0 if failed else 126}} of 126 runs finished", flush=True)
    sys.exit(int(failed))
elif name == "e2_summarize":
    (results / "e2" / arguments[0] / "summary.txt").write_text("E2\\n")
elif name == "e3_summarize":
    (results / "e3" / arguments[0] / "digest.csv").write_text("arm,run\\n")
elif name == "e3_figures" and fails("figures"):
    sys.exit("matplotlib is not installed: uv pip install")
'''


@unittest.skipUnless(all(shutil.which(tool) for tool in ("bash", "setsid", "pgrep", "pkill")), "the script's tools")
class OvernightTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        scripts = self.root / "native"
        scripts.mkdir()
        self.script = scripts / "overnight.sh"
        for name in ("overnight.sh", "env.sh", "sequence.sh"):
            shutil.copy(NATIVE / name, scripts / name)
        stand_in = self.root / "stand_in.py"
        stand_in.write_text(STAND_IN)
        for name in ("01_install_sglang", "p2_check", "e2_stop", "e3_run", "e3_stop", "e3_summarize", "e3_figures"):
            self.write_stand_in(scripts, name)
        # origin, with only the branch; the clone the sequence runs in, with this checkout's modules.
        self.origin, self.repository = self.root / "origin", self.root / "repository"
        branch = self.origin / "agentic_prefill"
        (branch / "native").mkdir(parents=True)
        (branch / "e2").mkdir()
        for name in ("e2_run", "e2_summarize"):
            self.write_stand_in(branch / "native", name)
        for name in ("env.sh", "native.yaml"):
            shutil.copy(NATIVE / name, branch / "native" / name)
        (branch / "e2" / "plan.py").write_text(
            "import sys\nassert sys.argv[1] in open(sys.argv[3]).read(), 'no such campaign'\nprint('estimate: 3.5 h')\n")
        (branch / "e2" / "e2_qwen35.yaml").write_text("qwen35_full_eager:\n")
        self.git(self.origin, "init", "-q", "-b", "hybrid-qwen35")
        self.commit()
        self.repository.mkdir()
        self.git(self.repository, "init", "-q", "-b", "main")
        self.git(self.repository, "remote", "add", "origin", str(self.origin))
        for name in ("agentic_prefill", "analysis", "client", "configs", "ivsg"):
            (self.repository / name).symlink_to(REPOSITORY / name)
        self.worktree = self.root / "data" / "native" / "checkouts" / "hybrid-qwen35"
        self.version = self.root / "version"
        self.version.write_text(VERSION)
        shim = self.root / "data" / "native" / "venv" / "bin" / "python"
        shim.parent.mkdir(parents=True)
        shim.write_text(f'#!/usr/bin/env bash\nif [ "${{1:-}}" = -c ]; then cat "{self.version}"; exit; fi\n'
                        f'exec "{sys.executable}" "$@"\n')
        shim.chmod(0o755)
        self.results = self.root / "data" / "native" / "results"
        self.calls = self.root / "calls"
        self.environment = {**os.environ, "IV_DATA": str(self.root / "data"), "IV_REPO": str(self.repository),
                            "IV_CUDA_HOME": str(self.root), "IV_CUDA_COMPAT_DIR": str(self.root),
                            "FAKE_CALLS": str(self.calls), "USER": os.environ.get("USER") or "test"}

    def write_stand_in(self, scripts: Path, name: str) -> None:
        (self.root / f"{name}.py").symlink_to(self.root / "stand_in.py")
        (scripts / f"{name}.sh").write_text(f'exec "{sys.executable}" "{self.root / name}.py" "$@"\n')

    def git(self, repository: Path, *arguments: str) -> str:
        return subprocess.run(["git", "-C", str(repository), "-c", "user.name=t", "-c", "user.email=t@t", *arguments],
                              check=True, capture_output=True, text=True).stdout.strip()

    def commit(self) -> str:
        self.git(self.origin, "add", "-A")
        self.git(self.origin, "commit", "-q", "-m", "the branch")
        return self.git(self.origin, "rev-parse", "HEAD")

    def run_script(self, *arguments: str, **environment: str) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(self.script), *arguments], env={**self.environment, **environment},
                              capture_output=True, text=True, timeout=120)

    def steps(self) -> list[str]:
        """The calls, without the summaries and figures."""
        return [line for line in self.calls.read_text().splitlines()
                if not line.startswith(("e2_summarize", "e3_summarize", "e3_figures"))]

    def report(self) -> str:
        path, = (self.results / "overnight").glob("*/report.txt")
        return path.read_text()

    def finished_campaign(self, campaign: str, version: str, config: dict | None = None) -> Path:
        directory = self.results / "e3" / campaign
        (directory / "E-1").mkdir(parents=True)
        (directory / "steps.jsonl").write_text(
            json.dumps({"engine": "E", "run": "r", "status": "finished", "engine_dir": str(directory / "E-1")}) + "\n")
        (directory / "E-1" / "readback.json").write_text(json.dumps({"server_info": {"version": version}}))
        (directory / "e3.yaml").write_text(yaml.safe_dump(config or yaml.safe_load(E3_CONFIG.read_text())))
        if campaign == "pilot":
            (directory / "pilot.json").write_text(json.dumps({"knee_rate": 0.4, "search_outcome": {"E": "bracketed"}}))
        return directory

    def test_the_night(self):
        done = self.run_script("run", "--foreground")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(self.steps(), [
            "e3_run smoke --foreground", "e3_run smoke_work_aware --foreground",
            "p2_check run --foreground d4-sep-atom-i4-q5000-g5235 d4-sep-atom-i4-q5000-w5235",
            "e3_run pilot --foreground", "e3_run load_sweep --foreground", E2_QWEN35])
        self.assertIn("estimate: 3.5 h", done.stdout)
        report = self.report()
        for expected in ("smoke: finished", "p2_check VERDICT: PASSED (3 arms)", "campaign load_sweep: 2 of 2 runs finished",
                         "e3/load_sweep/figures", "e3/load_sweep/digest.csv (8 bytes)", "qwen35_full_eager: finished",
                         "campaign qwen35_full_eager: 126 of 126 runs finished",
                         "e2/qwen35_full_eager/summary.txt (3 bytes)", "the sequence ended"):
            self.assertIn(expected, report)
        self.assertNotIn("suspect", report)

    def test_qwen35_runs_its_branch(self):
        self.run_script("run", "--foreground", "--skip-check")
        repo, _ = (self.results / "e2" / "qwen35_full_eager" / "repo").read_text().splitlines()
        self.assertEqual(repo, str(self.worktree))
        self.assertEqual(self.git(self.repository, "branch", "--show-current"), "main")
        # The same command takes the branch's new commit; without a fetch, the one the clone has.
        (self.origin / "new").touch()
        commit = self.commit()
        self.run_script("run", "--foreground", "--skip-check")
        self.assertEqual(self.git(self.worktree, "rev-parse", "HEAD"), commit)
        self.git(self.repository, "update-ref", "refs/remotes/origin/hybrid-qwen35", commit)
        self.git(self.repository, "remote", "set-url", "origin", str(self.root / "unreachable"))
        shutil.rmtree(self.worktree)
        done = self.run_script("run", "--foreground", "--skip-check")
        self.assertIn("not fetched, as this clone has it", done.stdout)
        self.assertEqual(self.git(self.worktree, "rev-parse", "HEAD"), commit)

    def test_qwen35_refused_before_the_night(self):
        config = self.origin / "agentic_prefill" / "e2" / "e2_qwen35.yaml"
        pin = self.origin / "agentic_prefill" / "native" / "native.yaml"
        for path, content, expected in ((config, "qwen35_smoke:\n", "no such campaign"),
                                        (pin, pin.read_text().replace(COMMIT, "0" * 40), "is not native.yaml's commit")):
            kept = path.read_text()
            path.write_text(content)
            self.commit()
            done = self.run_script("run", "--foreground")
            self.assertEqual(done.returncode, 1)
            self.assertIn(expected, done.stderr)
            self.assertIn("--skip-qwen35", done.stderr)
            self.assertFalse(self.calls.exists())
            path.write_text(kept)
        self.run_script("run", "--foreground", "--skip-check", "--skip-qwen35")
        self.assertEqual([step.split()[1] for step in self.steps()], ["smoke", "smoke_work_aware", "pilot", "load_sweep"])
        self.assertIn("qwen35_full_eager: skipped", self.report())

    def test_the_check_runs_e3s_arms(self):
        self.run_script("run", "--foreground", "--small")
        arms = self.steps()[2].split()[3:]
        self.assertEqual(len(arms), 4)
        commands = subprocess.run(["bash", str(NATIVE / "p2_check.sh"), "commands", *arms], env=self.environment,
                                  capture_output=True, text=True, timeout=60).stdout.splitlines()
        alignments = yaml.safe_load(E3_CONFIG.read_text())["alignments"]
        for arm in arms:
            command = commands[commands.index(f"# {arm}") + 1] + " "
            flags = dict(alignments["atom" if "-g" in arm else "work_aware"]["flags"])
            flags.setdefault("atom_prefill_delayer_balance_token_weight", 5235)   # work_aware's setting
            if "-w" in arm:
                flags.pop("atom_prefill_delayer_cost_gate")                       # its default with the balancing
            for flag, value in flags.items():
                self.assertIn(f"--{flag.replace('_', '-')} " + ("" if value is True else f"{value} "), command)
            self.assertEqual("--enable-mixed-chunk" in command, "mixed" in arm)
            self.assertEqual("--atom-prefill-delayer-disable-cost-balance" in command, "-g" in arm)

    def test_small_without_the_check(self):
        self.run_script("run", "--foreground", "--small", "--skip-check")
        self.assertEqual([step.split()[1] for step in self.steps()],
                         ["smoke", "smoke_work_aware", "pilot", "small", "load_sweep", "qwen35_full_eager"])
        self.assertIn("the delayer is not checked on this build", self.report())

    def test_failures(self):
        # A failed check and a failed smoke_work_aware are told, and end nothing; a failed pilot is tried again. After
        # the failed check, the sweep's engines run with the settings that passed before.
        self.run_script("run", "--foreground", FAKE_FAIL="p2_check smoke_work_aware pilot*1 figures e2")
        self.assertEqual([step.split()[1] for step in self.steps()],
                         ["smoke", "smoke_work_aware", "run", "pilot", "pilot", "load_sweep_plain", "qwen35_full_eager"])
        report = self.report()
        for expected in ("smoke_work_aware: FAILED (exit 1)", "FAIL d4-sep-atom: lockstep", "VERDICT: FAILED",
                         "load_sweep_plain in place of load_sweep", "pilot: again",
                         "no figures: matplotlib is not installed", "qwen35_full_eager: FAILED (exit 1)",
                         "campaign qwen35_full_eager: 0 of 126 runs finished", "the sequence ended"):
            self.assertIn(expected, report)
        swept = e3_plan.plan(e3_plan.read_config(self.results / "e3" / "load_sweep_plain" / "e3.yaml"),
                              "load_sweep_plain")
        planned = e3_plan.plan(e3_plan.read_config(), "load_sweep")
        self.assertEqual([spec.name for spec in swept.engines], [spec.name for spec in planned.engines])
        for plain, gated in zip(swept.engines, planned.engines):
            flags = gated.load_flags()
            if plain.alignment in ("atom", "work_aware"):
                del flags["atom_prefill_delayer_decode_interval"], flags["atom_prefill_delayer_max_queue_ms"]
                flags["atom_prefill_delayer_cost_gate"] = "off"
            self.assertEqual(plain.load_flags(), flags, plain.name)

    def test_small_after_a_failed_check(self):
        self.run_script("run", "--foreground", "--small", FAKE_FAIL="p2_check")
        self.assertEqual([step.split()[1] for step in self.steps()],
                         ["smoke", "smoke_work_aware", "run", "pilot", "small_plain", "load_sweep_plain",
                          "qwen35_full_eager"])

    def test_what_ends_e3(self):   # not E2 on Qwen3.5, which needs none of it
        self.run_script("run", "--foreground", FAKE_FAIL="pilot")
        self.assertNotIn("e3_run load_sweep --foreground", self.steps())
        self.assertEqual(self.steps()[-1], E2_QWEN35)
        self.assertIn("E3 STOPPED: the pilot did not finish", self.report())
        shutil.rmtree(self.results)
        self.calls.unlink()
        self.run_script("run", "--foreground", FAKE_FAIL="smoke")
        self.assertEqual(self.steps(), ["e3_run smoke --foreground", E2_QWEN35])
        self.assertIn("E3 STOPPED: no run of smoke finished", self.report())

    def test_another_builds_results(self):
        self.finished_campaign("smoke", VERSION)
        self.finished_campaign("load_sweep", "1.0.1.dev8+g3153ef0df")
        self.finished_campaign("pilot", "1.0.1.dev8+g3153ef0df")   # no delayer in its engines: kept
        check = self.results / "p2_check"
        (check / "d4-sep-atom").mkdir(parents=True)
        (check / "d4-sep-atom" / "DONE").touch()
        (check / "meta.env").write_text("SGLANG_COMMIT=3153ef0dfb\n")
        done = self.run_script("run", "--foreground")
        self.assertEqual(sorted(re.sub(r"-set-aside-.*", "-set-aside", path.name) for path in
                                [*self.results.iterdir(), *(self.results / "e3").iterdir()]),
                         ["e2", "e3", "load_sweep", "load_sweep-set-aside", "overnight", "p2_check", "p2_check-set-aside",
                          "pilot", "smoke", "smoke_work_aware"], done.stdout + done.stderr)
        self.assertNotIn("e3_run pilot --foreground", self.steps())
        self.assertIn("pilot: kept", self.report())

    def test_a_pilot_of_other_settings(self):
        config = yaml.safe_load(E3_CONFIG.read_text())
        config["workload"]["max_cached_tokens"] = 65536
        self.finished_campaign("pilot", VERSION, config)
        self.finished_campaign("load_sweep", VERSION)   # its loads are the old pilot's
        self.finished_campaign("smoke", VERSION)
        self.run_script("run", "--foreground")
        self.assertIn("e3_run pilot --foreground", self.steps())
        self.assertEqual([len(list((self.results / "e3").glob(f"{name}-set-aside-*")))
                          for name in ("pilot", "load_sweep", "smoke")], [1, 1, 0])

    def test_install(self):
        self.version.write_text("1.0.1.dev8+g3153ef0df")
        done = self.run_script("run", "--foreground")   # the stand-in installs nothing
        self.assertEqual((done.returncode, self.steps()), (1, ["01_install_sglang"]))
        self.assertFalse(self.results.exists())

    def test_detached_then_stopped(self):
        started = self.run_script("run", FAKE_E3_S="3")
        self.assertIn("you can log out", started.stdout)
        deadline = time.monotonic() + 20
        while not self.calls.exists() and time.monotonic() < deadline:
            time.sleep(0.1)
        refused = self.run_script("run")
        self.assertEqual(refused.returncode, 1)
        self.assertIn("already running", refused.stderr)
        self.assertIn("the sequence is stopped", self.run_script("stop").stdout)
        time.sleep(4)
        self.assertEqual(self.steps(), ["e3_run smoke --foreground"])   # the next step never started

    def test_stop_during_e2(self):   # its driver by e2_stop.sh: e3_stop.sh would only kill the server under it
        driver = self.root / "driver" / "agentic_prefill" / "e2"
        driver.mkdir(parents=True)
        (driver / "run.py").write_text("import time\ntime.sleep(60)\n")
        running = subprocess.Popen([sys.executable, "-m", "agentic_prefill.e2.run", "qwen35_full_eager"],
                                   cwd=self.root / "driver")
        try:
            self.run_script("stop")
        finally:
            running.kill()
            running.wait()
        self.assertEqual(self.steps()[0], "e2_stop")


if __name__ == "__main__":
    unittest.main()
