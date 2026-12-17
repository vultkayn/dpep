"""client/engine.py's launch half (PLAN §6.1, PF4): the server command of every platform and load, the
wait for readiness, and the stop of a process group. CPU only; from the repository root:
    PYTHONPATH=~/thunderagent-replay python3 -m unittest discover -s tests
"""
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

import yaml

from client import engine

CONFIGS = Path(__file__).resolve().parent.parent / "configs"
ENGINE = yaml.safe_load((CONFIGS / "engine.yaml").read_text())
PLATFORMS = {name: yaml.safe_load((CONFIGS / f"platform_{name}.yaml").read_text()) for name in ("rtx6000", "a100", "bringup")}


def command_flags(command: list[str]) -> dict:
    """launch_server's flags: each --flag with its value, True for a bare one."""
    arguments = command[command.index("sglang.launch_server") + 1:]
    return {token: True if index + 1 == len(arguments) or arguments[index + 1].startswith("--") else arguments[index + 1]
            for index, token in enumerate(arguments) if token.startswith("--")}


class BuildServerCommandTest(unittest.TestCase):
    def test_every_platform_and_load(self):
        run_dir = Path("/runs/x")
        for platform_name, platform_config in PLATFORMS.items():
            for load_name in ENGINE["loads"]:
                command, environment = engine.build_server_command(ENGINE, platform_config, load_name, run_dir)
                flags = command_flags(command)
                with self.subTest(platform=platform_name, load=load_name):
                    pinned = load_name != "large_chunk"
                    self.assertEqual(flags.get("--max-total-tokens"), str(platform_config["kv_pool_tokens"]) if pinned else None)
                    self.assertEqual(flags["--attn-dp-size"], str({**ENGINE["server_flags"], **platform_config["server_flags"]}["attn_dp_size"]))
                    self.assertEqual("--enable-prefill-delayer" in flags, load_name == "prefill_delayer")
                    self.assertEqual("--chunked-prefill-size" in flags,
                                     load_name in ("large_chunk", "sarathi", "sarathi_256"))
                    self.assertNotIn("--pin-kv-pool", flags)
                    self.assertNotIn("--export-metrics-to-file-dir", flags)
                    self.assertEqual(environment["IVSG_GATE_DIR"], ENGINE["admission_gate_dir"])
                    self.assertEqual((environment["IVSG_LOG_DIR"], environment["SGLANG_TORCH_PROFILER_DIR"],
                                      environment["SGLANG_MOE_CONFIG_DIR"]),
                                     (str(run_dir / engine.PLUGIN_LOGS_SUBDIR), str(run_dir / engine.TRACES_SUBDIR),
                                      platform_config["moe_config_dir"]))
                    self.assertTrue(all(environment[name] == value for name, value in ENGINE["server_env"].items()))

    def test_platform_flags_override_and_false_drops(self):
        platform_config = dict(PLATFORMS["rtx6000"], server_flags={"enable_dp_lm_head": False, "tp_size": 2},
                               mem_fraction_static=0.9)
        flags = command_flags(engine.build_server_command(ENGINE, platform_config, "sarathi", Path("/runs/x"))[0])
        self.assertNotIn("--enable-dp-lm-head", flags)
        self.assertEqual((flags["--tp-size"], flags["--mem-fraction-static"]), ("2", "0.9"))


class ServerProcessTest(unittest.TestCase):
    def test_wait_fails_when_the_server_exits(self):
        process = subprocess.Popen(["true"])
        with self.assertRaisesRegex(AssertionError, "exited before it was ready"):
            engine.wait_until_ready("http://127.0.0.1:9", process, timeout_s=5, poll_s=0.05)

    def test_wait_fails_once_the_log_falls_silent(self):
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "server.log"
            # Alive, not listening, logging for ~0.4 s then silent: the wait outlasts the logging, then fails on the
            # silence, naming /ready's last answer, long before its overall timeout.
            process = subprocess.Popen(["bash", "-c", f"for i in 1 2 3 4; do echo $i >> {log_path}; sleep 0.1; done;"
                                                      " sleep 60"])
            try:
                started = time.monotonic()
                with self.assertRaisesRegex(AssertionError, r"log silent for 1 s \(last /ready answer: URLError"):
                    engine.wait_until_ready("http://127.0.0.1:9", process, timeout_s=30, poll_s=0.05,
                                            log_path=log_path, idle_timeout_s=1)
                self.assertGreater(time.monotonic() - started, 1.3)
                self.assertLess(time.monotonic() - started, 5)
            finally:
                process.kill()
                process.wait()

    def test_wait_fails_after_the_overall_timeout_while_the_log_grows(self):
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "server.log"
            process = subprocess.Popen(["bash", "-c", f"while true; do echo . >> {log_path}; sleep 0.05; done"])
            try:
                with self.assertRaisesRegex(AssertionError, r"not ready after 1 s \(last /ready answer: URLError"):
                    engine.wait_until_ready("http://127.0.0.1:9", process, timeout_s=1, poll_s=0.05,
                                            log_path=log_path, idle_timeout_s=0.5)
            finally:
                process.kill()
                process.wait()

    def test_stop_ends_the_whole_group(self):
        with tempfile.TemporaryDirectory() as directory:
            # The launcher and a child that ignores SIGTERM: the stop has to escalate to SIGKILL.
            process = engine.start_server(["bash", "-c", "trap '' TERM; sleep 60 & sleep 60 & wait"], {},
                                          Path(directory) / "server.log")
            time.sleep(0.2)
            self.assertGreaterEqual(len(engine.running_group_members(process.pid)), 2)
            engine.stop_server(process, timeout_s=0.3, poll_s=0.05)
            self.assertEqual(engine.running_group_members(process.pid), [])

    def test_stop_after_the_server_exited(self):
        with tempfile.TemporaryDirectory() as directory:
            process = engine.start_server(["bash", "-c", "exit 1"], {}, Path(directory) / "server.log")
            process.wait()   # reaped, as wait_until_ready's poll does: its group no longer exists
            engine.stop_server(process, timeout_s=0.3, poll_s=0.05)


if __name__ == "__main__":
    unittest.main()
