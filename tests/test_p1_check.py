"""agentic_prefill/p1_check.py (the summary of native/p1_check.sh) on synthetic arms: a passing run, and each failure it
must catch (lockstep break, wrong leader, failed all-reduce, hang, short client, unarmed decode interval); and
native/p1_check.sh itself, run in the foreground against tests/fake_p1_sglang.py behind a fake venv python: engines
started and stopped per arm, the clients, the abort, gsm8k, the summary, and a resumed run that skips the arms done.
The same for phase 2's p2_check.sh: the cost balancing's checks and the skewed client (p2_skew.py); and for
tcpslo_check.sh: sarathi-tcp-slo's plans in the step log (tcp_slo_log.py)."""
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fake_p1_sglang import balance_lines, delayer_lines, log_line  # noqa: E402
from fake_step_log import draw_passes, simple_ms, write_step_log  # noqa: E402

from agentic_prefill import p1_check  # noqa: E402

REPOSITORY = Path(__file__).resolve().parents[1]
SCRIPT = REPOSITORY / "agentic_prefill" / "native" / "p1_check.sh"
P2_SCRIPT = SCRIPT.with_name("p2_check.sh")
TCPSLO_SCRIPT = SCRIPT.with_name("tcpslo_check.sh")
FAKE = Path(__file__).resolve().parent / "fake_p1_sglang.py"
CLIENT_PROMPTS = {"c2": 32, "c32": 192, "c128": 512}
RESULT = {"request_throughput": 1.5, "output_throughput": 321.0, "median_ttft_ms": 110.0, "p99_ttft_ms": 520.0,
          "median_itl_ms": 9.5, "p99_itl_ms": 41.0}


def write_arm(root: Path, name: str, attn_dp: int = 4, batching: str = "mixed", delayer: str = "atom",
              interval: int = 0, log: list[str] | None = None, rc: dict | None = None, completed: dict | None = None,
              accuracy: float = 0.925, alive: bool = True, questions: int = 200) -> Path:
    """An arm's directory as p1_check.sh leaves it; log: server.log's lines (default: the delayer's, if atom)."""
    directory = root / name
    directory.mkdir(parents=True)
    (directory / "arm.env").write_text(
        f"ARM={name}\nLAYOUT={'S-D4' if attn_dp > 1 else 'TP8'}\nTP_SIZE=8\nATTN_DP_SIZE={attn_dp}\n"
        f"BATCHING={batching}\nDELAYER={delayer}\nDECODE_INTERVAL={interval}\nLOG_EVERY=200\n")
    rc, completed = rc or {}, completed or {}
    status = ["step server_start rc=0 s=240 prompts=0"]
    for client, prompts in CLIENT_PROMPTS.items():
        status.append(f"step {client} rc={rc.get(client, 0)} s=60 prompts={prompts}")
        result = {**RESULT, "completed": completed.get(client, prompts)}
        (directory / f"bench_{client}.jsonl").write_text(json.dumps(result) + "\n")
    status += [f"step abort_probe rc={rc.get('abort_probe', 0)} s=35 prompts=1",
               f"step gsm8k rc=0 s=60 prompts={questions}", f"server_alive {'yes' if alive else 'no'}"]
    (directory / "status.txt").write_text("\n".join(status) + "\n")
    (directory / "gsm8k.log").write_text(f"Accuracy: {accuracy:.3f}\nInvalid: 0.000\n")
    if log is None:
        log = delayer_lines(8, attn_dp, interval) if delayer == "atom" else []
    (directory / "server.log").write_text("\n".join(log) + "\n")
    (directory / "DONE").touch()
    time.sleep(0.01)   # arm.env's mtime orders the arms
    return directory


class SummaryTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        (self.root / "meta.env").write_text("SGLANG_VERSION=0.5.23.dev3675+gf434170b9\nMODEL=test/model\n")

    def summary(self) -> str:
        return p1_check.summarize(self.root)

    def test_passing_arms(self):
        write_arm(self.root, "d4-mixed-none", delayer="none")
        write_arm(self.root, "d4-mixed-atom")
        write_arm(self.root, "d4-sep-atom-i4", batching="sep", interval=4)
        write_arm(self.root, "tp8-sep-atom-i4", attn_dp=1, batching="sep", interval=4)
        write_arm(self.root, "tp8-mixed-atom", attn_dp=1)   # not built: no DP, no interval
        text = self.summary()
        self.assertIn("VERDICT: PASSED (5 arms)", text)
        self.assertIn("init 8/8 ok (dp_size 4, leaders TP0,2,4,6); all_reduce failed 0; "
                      "stats identical on 8 ranks at 2 totals", text)
        self.assertIn("init 8/8 ok (dp_size 1, leaders TP0)", text)
        self.assertIn("delayer: not built", text)
        self.assertIn("last stats: total=400 fire_fill=20", text)
        self.assertRegex(text, r"d4-mixed-none\s+c128\s+512/512\s+1\.50\s+321\s+110/520\s+9\.5/41\.0")
        self.assertLess(re.search(r"d4-mixed-none +c2", text).start(),
                        re.search(r"tp8-mixed-atom +c2", text).start())   # the order they ran

    def test_lockstep_break(self):
        write_arm(self.root, "d4-mixed-atom", log=delayer_lines(8, 4, 0, desync_tp=3))
        text = self.summary()
        self.assertIn("VERDICT: FAILED (d4-mixed-atom)", text)
        self.assertIn("stats DIFFER on 8 ranks", text)
        self.assertRegex(text, r"FAIL d4-mixed-atom: lockstep: stats differ at 2 of 2 totals; first "
                               r"TP0,1,2,4,5,6,7: total=200 fire_fill=10 .* \| TP3: total=200 fire_fill=11")

    def test_silent_rank(self):
        log = [line for line in delayer_lines(8, 4, 0) if not ("TP5 " in line and "stats" in line)]
        write_arm(self.root, "d4-mixed-atom", log=log)
        self.assertIn("lockstep: no stats line from TP5", self.summary())

    def test_wrong_leader(self):
        write_arm(self.root, "d4-mixed-atom", log=delayer_lines(8, 4, 0, wrong_leader_tp=1))
        self.assertRegex(self.summary(), r"FAIL d4-mixed-atom: init: TP1 \(4, 0, True\) \(expected dp_size, dp_rank, "
                                         r"is_leader = \(4, 0, False\)\)")

    def test_missing_init_and_failed_all_reduce(self):
        log = [line for line in delayer_lines(8, 4, 0) if "TP7 " not in line or "initialized" not in line]
        log.append(log_line(2, 4, "ATOMPrefillDelayer all_reduce failed (peer down?); admitting prefill"))
        write_arm(self.root, "d4-mixed-atom", log=log)
        text = self.summary()
        self.assertIn("init: TP7 missing", text)
        self.assertIn("'all_reduce failed' 1 times", text)

    def test_hang_short_client_dead_engine_and_abort(self):
        write_arm(self.root, "d4-mixed-atom", rc={"c32": 124, "abort_probe": 28}, completed={"c128": 500},
                  alive=False)
        text = self.summary()
        self.assertIn("FAIL d4-mixed-atom: c32: still running after its timeout", text)
        self.assertIn("FAIL d4-mixed-atom: c128: 500 of 512 requests completed", text)
        self.assertIn("FAIL d4-mixed-atom: abort: no answer after the killed client (curl exit 28)", text)
        self.assertIn("FAIL d4-mixed-atom: the engine no longer ran after its clients", text)

    def test_unarmed_decode_interval(self):
        write_arm(self.root, "d4-sep-atom-i4", batching="sep", interval=4, log=delayer_lines(8, 4, 0))
        self.assertIn("decode interval: hold_decode_interval=0", self.summary())

    def test_engine_not_started(self):
        directory = write_arm(self.root, "d4-mixed-sglang", delayer="sglang")
        (directory / "status.txt").write_text("step server_start rc=1 s=1800 prompts=0\n")
        (directory / "DONE").unlink()
        self.assertIn("FAIL d4-mixed-sglang: the engine did not start", self.summary())

    def test_gsm8k_drop_and_tracebacks_warn(self):
        write_arm(self.root, "d4-mixed-none", delayer="none", accuracy=0.93)
        write_arm(self.root, "d4-mixed-atom", accuracy=0.85,
                  log=delayer_lines(8, 4, 0) + ["Traceback (most recent call last):"])
        text = self.summary()
        self.assertIn("WARN d4-mixed-atom: gsm8k 0.850 < d4-mixed-none's 0.930 - 0.04", text)
        self.assertIn("WARN d4-mixed-atom: 1 tracebacks in server.log", text)
        self.assertIn("VERDICT: PASSED (2 arms, 2 warnings)", text)

    def test_gsm8k_tolerance_scales_with_questions(self):
        # A drop of 0.05: past 0.04 at 200 questions, within 0.04 * sqrt(2) = 0.057 at 100.
        write_arm(self.root, "d4-mixed-none", delayer="none", accuracy=0.93, questions=100)
        write_arm(self.root, "d4-mixed-atom", accuracy=0.88, questions=100)
        text = self.summary()
        self.assertRegex(text, r"d4-mixed-none\s+ok\s+0\.930/100 ")
        self.assertNotIn("WARN", text)
        self.assertIn("VERDICT: PASSED (2 arms)", text)

    def test_gsm8k_other_number_of_questions_warns(self):
        write_arm(self.root, "d4-mixed-none", delayer="none", accuracy=0.93)
        write_arm(self.root, "d4-mixed-atom", accuracy=0.86, questions=100)
        text = self.summary()
        self.assertIn("WARN d4-mixed-atom: gsm8k 0.860 < d4-mixed-none's 0.930 - 0.057 (tolerance at 100 questions)",
                      text)
        self.assertIn("WARN d4-mixed-atom: gsm8k over 100 questions, d4-mixed-none's over 200: not the same "
                      "questions", text)


SKEW_CONTEXTS = (2048, 16384, 32768, 65536)


def write_skew_result(directory: Path, cached_share: float = 1.0, rc: int | None = 0) -> None:
    """The skewed client's exit, in status.txt (None: not run), and its skew.json; cached_share: the 64K replica's."""
    if rc is not None:
        with (directory / "status.txt").open("a") as status:
            status.write(f"step skew rc={rc} s=100 prompts=0\n")
    (directory / "skew.json").write_text(json.dumps({"replicas": [
        {"replica": rank, "context": context, "turns": 20 - rank, "ttft_ms": [800.0 + rank, 1500.0],
         "itl_ms": [10.0, 95.0], "cached_share": cached_share if rank == 3 else 1.0, "wrong_rank": 0}
        for rank, context in enumerate(SKEW_CONTEXTS)]}) + "\n")


def write_p2_arm(root: Path, name: str, balance: str = "5235", before: list[str] | None = None,
                 during: list[str] | None = None, cached_share: float = 1.0, skew_rc: int | None = 0,
                 accuracy: float = 0.925) -> Path:
    """write_arm's for p2_check.sh: before, during: server.log's balance lines before the skewed client and in it."""
    if before is None:
        before = balance_lines(50, (5, 6, 5, 6)) if balance != "off" else []
    if during is None:
        during = (balance_lines(100, (5, 6, 10, 40)) + balance_lines(150, (5, 6, 15, 76))) if balance != "off" else []
    directory = write_arm(root, name, batching="sep", accuracy=accuracy, log=[])
    with (directory / "arm.env").open("a") as env:
        env.write(f"BALANCE={balance}\nCHECK=p2\n")
    head = "\n".join(delayer_lines(8, 4, 0) + before) + "\n"
    window = "".join(line + "\n" for line in during)
    (directory / "server.log").write_text(head + window + "the end\n")
    (directory / "skew_window.txt").write_text(f"{len(head.encode())} {len((head + window).encode())}\n")
    write_skew_result(directory, cached_share, skew_rc)
    return directory


class P2SummaryTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        (self.root / "meta.env").write_text("CHECK=p2\nSGLANG_VERSION=1.0.1.dev8968+g3153ef0df\nMODEL=test/model\n")

    def summary(self) -> str:
        return p1_check.summarize(self.root)

    def test_passing_arms(self):
        write_p2_arm(self.root, "d4-sep-atom", balance="off")
        write_p2_arm(self.root, "d4-sep-atom-w5235")
        text = self.summary()
        self.assertIn("P2 CHECK  SGLang 1.0.1.dev8968+g3153ef0df", text)
        self.assertIn("VERDICT: PASSED (2 arms)", text)
        self.assertIn("balance: 8/8 ranks, 3 common steps lines, above the target 5/6/15/76 times by replica "
                      "(last line, at 150 steps)", text)
        # The window's share: the last line less the one before the client, 100 steps.
        self.assertIn("steps: 2K 0/100 ", text.replace("per step", "steps"))
        self.assertRegex(text, r"64K 70/100 \d+")
        self.assertRegex(text, r"d4-sep-atom-w5235 +64K +17 +803/1500 +10/95")

    def test_balancing_off_must_log_nothing(self):
        write_p2_arm(self.root, "d4-sep-atom", balance="off", before=balance_lines(50, (1, 1, 1, 1)))
        self.assertIn("FAIL d4-sep-atom: balance: lines on 8 ranks, but balancing is off", self.summary())

    def test_cost_gate(self):
        directory = write_p2_arm(self.root, "d4-sep-atom-i4-g5235", balance="off")
        with (directory / "arm.env").open("a") as env:
            env.write("GATE=on\n")
        log, off = directory / "server.log", "\n".join(delayer_lines(8, 4, 0))
        self.assertIn("FAIL d4-sep-atom-i4-g5235: cost gate: not on on TP0,1,2,3,4,5,6,7", self.summary())
        log.write_text(log.read_text().replace(off, "\n".join(delayer_lines(8, 4, 0, gate=True))))
        self.assertIn("VERDICT: PASSED (1 arms)", self.summary())
        log.write_text(log.read_text().replace("fire_cost=7", "fire_cost=0"))
        self.assertIn("WARN d4-sep-atom-i4-g5235: cost gate: on, but it released no prefill", self.summary())

    def test_lockstep(self):
        write_p2_arm(self.root, "d4-sep-atom-w1", before=balance_lines(50, (5, 6, 5, 6), other_target_tp=4))
        write_p2_arm(self.root, "d4-sep-atom-w2", before=balance_lines(50, (5, 6, 5, 6), other_tokens_tp=3))
        text = self.summary()
        self.assertIn("FAIL d4-sep-atom-w1: balance lockstep: mean_target differs at step 50: TP0,1,2,3,5,6,7: 3.1e+07 "
                      "| TP4: 2.9e+07", text)
        self.assertIn("FAIL d4-sep-atom-w2: balance lockstep: TP3 differ from their replica's first TP rank at step 50",
                      text)

    def test_no_line_and_no_cut(self):
        write_p2_arm(self.root, "d4-sep-atom-w1", before=[], during=[])
        never = [balance_lines(steps, (0, 0, 0, 0)) for steps in (50, 100)]
        write_p2_arm(self.root, "d4-sep-atom-w2", before=never[0], during=never[1])
        other = balance_lines(100, (5, 46, 10, 6))   # in the window the 16K replica, never the 64K one
        write_p2_arm(self.root, "d4-sep-atom-w3", during=other)
        text = self.summary()
        self.assertIn("FAIL d4-sep-atom-w1: balance: no '[ATOMPrefillDelayer balance]' line from TP0,1,2,3,4,5,6,7", text)
        self.assertIn("FAIL d4-sep-atom-w2: balance: no rank was ever above the target", text)
        self.assertIn("FAIL d4-sep-atom-w3: balance: the 64K replica was never above the target under the skewed "
                      "client", text)

    def test_skew_client(self):
        write_p2_arm(self.root, "d4-sep-atom-w1", cached_share=0.5)
        write_p2_arm(self.root, "d4-sep-atom-w2", skew_rc=124)
        write_p2_arm(self.root, "d4-sep-atom-w3", skew_rc=None)
        text = self.summary()
        self.assertIn("FAIL d4-sep-atom-w1: skew: the 64K replica found as little as 50% of its context cached", text)
        self.assertIn("FAIL d4-sep-atom-w2: skew: client exit 124", text)
        self.assertIn("FAIL d4-sep-atom-w3: skew: not run", text)

    def test_gsm8k_reference_is_the_arm_without_balancing(self):
        write_p2_arm(self.root, "d4-sep-atom", balance="off", accuracy=0.93)
        write_p2_arm(self.root, "d4-sep-atom-w5235", accuracy=0.85)
        self.assertIn("WARN d4-sep-atom-w5235: gsm8k 0.850 < d4-sep-atom's 0.930 - 0.04", self.summary())


class TCPSLOSummaryTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        (self.root / "meta.env").write_text("CHECK=tcpslo\nSGLANG_VERSION=1.0.1.dev8970+g5a1c0926b\nMODEL=test/model\n")

    def write_arm(self, name: str, delayer: str = "tcpslo", accuracy: float = 0.925, **step_log) -> None:
        directory = write_arm(self.root, name, delayer=delayer, accuracy=accuracy)
        with (directory / "arm.env").open("a") as env:
            env.write("CHECK=tcpslo\n")
        write_skew_result(directory)
        write_step_log(directory, draw_passes(300), predicted_ms=simple_ms if delayer == "tcpslo" else None, **step_log)

    def test_passing_arms(self):
        self.write_arm("d4-mixed-none", delayer="none")
        self.write_arm("d4-mixed-tcpslo-s5000", measured_ms=lambda batches: 1.25 * simple_ms(batches))
        text = p1_check.summarize(self.root)
        self.assertTrue(text.startswith("TCPSLO CHECK  SGLang 1.0.1.dev8970+g5a1c0926b"))
        self.assertIn("VERDICT: PASSED (2 arms)", text)   # 20% off under real expert routing: printed, no warning
        self.assertRegex(text, r"d4-mixed-none +ok +0\.925/200 +300 passes; GPU busy 90%")
        self.assertRegex(text, r"d4-mixed-tcpslo-s5000 +ok +0\.925/200 +plans: 300 passes, the same on 4 replicas; ")
        self.assertRegex(text, r"d4-mixed-tcpslo-s5000 +pass time, .* decodes only 0\.80 ")
        self.assertRegex(text, r"d4-mixed-tcpslo-s5000 +refit: not computed \(")
        self.assertRegex(text, r"d4-mixed-tcpslo-s5000 +64K +17 +803/1500 +10/95")

    def test_failures(self):
        def other_plan(forward, rank, record):
            return {**record, "predicted_ms": 1.0} if record["record"] == "delayer_decision" and (forward, rank) == (
                20, 2) else record

        def no_chunk(forward, rank, record):
            return {**record, **({"chunks": []} if record["record"] == "step" else {"planned": []})}

        self.write_arm("d4-mixed-none", delayer="none", accuracy=0.93)
        self.write_arm("d4-mixed-tcpslo-s1", change=other_plan, accuracy=0.85)
        self.write_arm("d4-mixed-tcpslo-s2", change=no_chunk)
        self.write_arm("d4-mixed-tcpslo-s3", change=lambda forward, rank, record: None)
        text = p1_check.summarize(self.root)
        self.assertIn("FAIL d4-mixed-tcpslo-s1: plans: the replicas' differ at 1 passes, first at forward 20", text)
        self.assertIn("WARN d4-mixed-tcpslo-s1: gsm8k 0.850 < d4-mixed-none's 0.930 - 0.04", text)
        self.assertIn("FAIL d4-mixed-tcpslo-s2: plans: no pass with a chunk", text)
        self.assertIn("FAIL d4-mixed-tcpslo-s3: plans: no pass with every replica's plan in the step log", text)
        self.assertIn("VERDICT: FAILED (d4-mixed-tcpslo-s1, d4-mixed-tcpslo-s2, d4-mixed-tcpslo-s3)", text)


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@unittest.skipUnless(all(shutil.which(tool) for tool in ("bash", "curl", "setsid", "timeout", "pgrep", "ps")),
                     "the driver's tools")
class ScriptTest(unittest.TestCase):
    """p1_check.sh against the fake: its venv's python is a shim that sends SGLang's modules to the fake."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        commit = re.search(r"^sglang_commit: *([0-9a-f]+)", (REPOSITORY / "agentic_prefill" / "native" /
                                                             "native.yaml").read_text(), re.MULTILINE).group(1)
        venv_bin = self.root / "data" / "native" / "venv" / "bin"
        venv_bin.mkdir(parents=True)
        shim = venv_bin / "python"
        shim.write_text(f"""#!/usr/bin/env bash
case "${{1:-}} ${{2:-}}" in
    "-m sglang.launch_server") shift 2; exec "{sys.executable}" "{FAKE}" server "$@" ;;
    "-m sglang.benchmark.serving") shift 2; exec "{sys.executable}" "{FAKE}" bench "$@" ;;
    "-m sglang.test.few_shot_gsm8k") shift 2; exec "{sys.executable}" "{FAKE}" gsm8k "$@" ;;
esac
if [ "${{1:-}}" = -c ] && [[ ${{2:-}} == *importlib.metadata* ]]; then echo 0.5.23.dev3675+g{commit[:9]}; exit 0; fi
exec "{sys.executable}" "$@"
""")
        shim.chmod(0o755)
        # The node's GNU timeout: with -s KILL it kills itself too, which bash reports (uutils' timeout does not).
        self.gnu_timeout = gnu_timeout = shutil.which("gnutimeout")
        if gnu_timeout:
            (venv_bin / "timeout").write_text(f'#!/usr/bin/env bash\nexec "{gnu_timeout}" "$@"\n')
            (venv_bin / "timeout").chmod(0o755)
        (self.root / "gsm8k.jsonl").write_text('{"question": "1+1?", "answer": "#### 2"}\n')
        self.environment = {**os.environ, "IV_DATA": str(self.root / "data"), "IV_REPO": str(REPOSITORY),
                            "IV_CUDA_HOME": str(self.root / "no-cuda"),
                            "IV_CUDA_COMPAT_DIR": str(self.root / "no-compat"),
                            "IV_GSM8K": str(self.root / "gsm8k.jsonl"), "P1_PORT": str(free_port()),
                            "P1_ABORT_AFTER_S": "1", "P1_SETTLE_S": "0", "P1_READY_TIMEOUT_S": "30",
                            "P1_CLIENT_TIMEOUT_S": "30", "USER": os.environ.get("USER") or "test"}
        self.results = self.root / "data" / "native" / "results" / "p1_check"

    def run_script(self, *arguments: str, script: Path = SCRIPT) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(script), *arguments], env=self.environment, capture_output=True,
                              text=True, timeout=240)

    def test_run_resume_and_summary(self):
        arms = ("d4-mixed-atom", "tp8-sep-atom-i4", "d4-sep-none")
        done = self.run_script("run", "--foreground", *arms)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("VERDICT: PASSED (3 arms)", done.stdout)
        # No "Killed" from the abort's client (GNU timeout here: gnutimeout). Nor from the server's self-kill at its
        # stop, which the node's bash reports; this box's bash 5.3 does not, at the fake's timing.
        self.assertNotIn("Killed", done.stdout + done.stderr)
        if self.gnu_timeout:   # where the abort's goes instead
            self.assertIn("Killed", (self.results / "d4-mixed-atom" / "bench_abort.log").read_text())
        summary = (self.results / "summary.txt").read_text()
        self.assertIn("init 8/8 ok (dp_size 4, leaders TP0,2,4,6)", summary)
        self.assertIn("init 8/8 ok (dp_size 1, leaders TP0)", summary)
        for arm in arms:
            self.assertTrue((self.results / arm / "DONE").exists())
            status = (self.results / arm / "status.txt").read_text()
            for step in ("server_start", "c2", "abort_probe", "c32", "c128", "gsm8k"):
                self.assertRegex(status, rf"step {step} rc=0 ")
            self.assertIn("server_alive yes", status)
            self.assertRegex(status, r"step gsm8k rc=0 s=\d+ prompts=1\n")   # 200 asked, the file holds 1
            self.assertIn("GSM8K_QUESTIONS=200", (self.results / arm / "arm.env").read_text())
        command = (self.results / "d4-mixed-atom" / "server_command.txt").read_text()
        self.assertIn("SGLANG_PLUGINS=none", command)
        self.assertIn("--attn-dp-size 4 --enable-dp-lm-head --load-balance-method total_tokens "
                      "--enable-mixed-chunk --enable-atom-prefill-delayer", command)
        self.assertIn("--atom-prefill-delayer-decode-interval 4",
                      (self.results / "tp8-sep-atom-i4" / "server_command.txt").read_text())
        self.assertNotIn("fake_p1_sglang.py server", subprocess.run(["ps", "-eo", "args"], capture_output=True,
                                                                    text=True).stdout)   # every engine stopped

        again = self.run_script("run", "--foreground", *arms)
        self.assertEqual(again.returncode, 0, again.stdout + again.stderr)
        self.assertEqual(again.stdout.count("finished before, skipped"), 3)
        self.assertIn("VERDICT: PASSED (3 arms)", again.stdout)

    def test_phase_2(self):
        self.environment["P2_SKEW_S"] = "1"
        arms = ("d4-sep-atom", "d4-mixed-atom-w5235", "d4-sep-atom-i4-q5000-g5235")
        done = self.run_script("run", "--foreground", *arms, script=P2_SCRIPT)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("VERDICT: PASSED (3 arms)", done.stdout)
        self.assertFalse(self.results.exists())   # p1_check's
        results = self.results.parent / "p2_check"
        self.assertTrue((results / "summary.txt").read_text().startswith("P2 CHECK"))
        self.assertRegex((results / "summary.txt").read_text(), r"d4-mixed-atom-w5235 +skew, by context: .*; 64K \d+/\d+")
        off, on, atom = ((results / arm / "server_command.txt").read_text() for arm in arms)
        self.assertIn("--enable-atom-prefill-delayer --atom-prefill-delayer-disable-cost-balance", off)
        self.assertNotIn("token-weight", off)
        self.assertIn("--enable-atom-prefill-delayer --atom-prefill-delayer-balance-token-weight 5235", on)
        self.assertNotIn("disable-cost-balance", on)
        self.assertNotIn("cost-gate", off + on)   # auto: ATOM's, on with balancing
        # E3's atom arm: the same flags, whatever their order.
        alignments = yaml.safe_load((REPOSITORY / "agentic_prefill" / "e3" / "e3.yaml").read_text())["alignments"]
        for flag, value in alignments["atom"]["flags"].items():
            self.assertIn(f"--{flag.replace('_', '-')}" + ("" if value is True else f" {value}"), atom)
        # Another build's finished arms are not resumed beside this one's.
        meta = results / "meta.env"
        meta.write_text(re.sub("SGLANG_COMMIT=.*", "SGLANG_COMMIT=0123abc", meta.read_text()))
        refused = self.run_script("run", "--foreground", *arms, script=P2_SCRIPT)
        self.assertEqual(refused.returncode, 1)
        self.assertIn("holds finished arms of SGLang 0123abc", refused.stderr)

    def test_phase_2_commands(self):
        listed = self.run_script("commands", script=P2_SCRIPT)
        self.assertEqual(listed.returncode, 0, listed.stderr)
        self.assertEqual([line for line in listed.stdout.splitlines() if line.startswith("# d4")],
                         ["# d4-sep-atom", "# d4-sep-atom-w5235", "# d4-mixed-atom", "# d4-mixed-atom-w5235",
                          "# d4-sep-atom-i4-q5000-g5235"])
        self.assertIn("-m agentic_prefill.p2_skew --url", listed.stdout)
        # The weight the check runs is the one E3 runs.
        weight = yaml.safe_load((REPOSITORY / "agentic_prefill" / "e3" / "e3.yaml").read_text())[
            "campaigns"]["small"]["alignments"]["work_aware"][0]["token_weight"]
        self.assertIn(f"--atom-prefill-delayer-balance-token-weight {weight} ", listed.stdout)
        for arm in ("tp8-sep-atom-w5235", "tp8-sep-atom-i4-g5235", "d4-sep-atom-g", "d4-sep-sglang-q", "d4-sep-atom-w5235-i4"):
            refused = self.run_script("run", arm, script=P2_SCRIPT)   # no attention DP to weigh; not an arm
            self.assertEqual(refused.returncode, 2, arm)

    def test_tcpslo(self):
        self.environment["P2_SKEW_S"] = "1"
        done = self.run_script("run", "--foreground", script=TCPSLO_SCRIPT)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("VERDICT: PASSED (3 arms)", done.stdout)
        results = self.results.parent / "tcpslo_check"
        summary = (results / "summary.txt").read_text()
        self.assertTrue(summary.startswith("TCPSLO CHECK"))
        self.assertIn("plans: 150 passes, the same on 4 replicas; 50 with chunks, 100.0% run as planned", summary)
        none, slo, capped = ((results / arm / "server_command.txt").read_text() for arm in (
            "d4-mixed-none", "d4-mixed-tcpslo-s5000", "d4-mixed-tcpslo-s5000-r10"))
        for arm, command in (("d4-mixed-none", none), ("d4-mixed-tcpslo-s5000", slo)):
            self.assertIn("SGLANG_PLUGINS=ivsg ", command)
            self.assertIn(f"IVSG_LOG_DIR={results / arm / 'plugin_logs'} ", command)
            self.assertNotIn("ROUND_ROBIN", command)   # real expert routing, for gsm8k
            self.assertIn("--chunked-prefill-size 16384 ", command)
            self.assertIn("--enable-mixed-chunk ", command)
        self.assertNotIn("tcp-slo", none)
        self.assertIn("--tcp-slo-ttft-ms 5000 --tcp-slo-tbt-ratio 10 ", capped)
        # E3's tcp_slo arm: the same flags, whatever their order.
        config = yaml.safe_load((REPOSITORY / "agentic_prefill" / "e3" / "e3.yaml").read_text())
        for flag, value in config["alignments"]["tcp_slo"]["flags"].items():
            value = REPOSITORY / value if flag == "tcp_slo_cost_model" else value
            self.assertIn(f"--{flag.replace('_', '-')} {value} ", slo)
        self.assertIn({"ttft_ms": 5000}, config["campaigns"]["tcp_slo"]["alignments"]["tcp_slo"])
        self.assertIn("--tcp-slo-ttft-ms 5000 ", slo)
        for arm in ("d4-sep-tcpslo-s5000", "tp8-mixed-tcpslo-s5000", "d4-mixed-tcpslo", "d4-mixed-tcpslo-s0"):
            self.assertEqual(self.run_script("run", arm, script=TCPSLO_SCRIPT).returncode, 2, arm)

    def test_desync_fails_and_unknown_arm(self):
        self.environment["FAKE_P1_DESYNC_TP"] = "3"
        failed = self.run_script("run", "--foreground", "d4-mixed-atom")
        self.assertIn("VERDICT: FAILED (d4-mixed-atom)", failed.stdout)
        unknown = self.run_script("run", "--foreground", "d4-mixed-vllm")
        self.assertEqual(unknown.returncode, 2)
        self.assertIn("unknown arm 'd4-mixed-vllm'", unknown.stderr)

    def test_commands(self):
        listed = self.run_script("commands")
        self.assertEqual(listed.returncode, 0, listed.stderr)
        self.assertEqual(listed.stdout.count("sglang.launch_server"), 6)
        self.assertIn("--dataset-name random-ids", listed.stdout)
        self.assertIn("--num-questions 200 ", listed.stdout)
        self.environment["P1_GSM8K_QUESTIONS"] = "50"
        self.assertIn("--num-questions 50 ", self.run_script("commands").stdout)
        self.environment["P1_GSM8K_QUESTIONS"] = "0"
        refused = self.run_script("run", "--foreground", "d4-mixed-none")
        self.assertEqual(refused.returncode, 2)
        self.assertIn("P1_GSM8K_QUESTIONS='0'", refused.stderr)


if __name__ == "__main__":
    unittest.main()
