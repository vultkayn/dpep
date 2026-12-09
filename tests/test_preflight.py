"""client/preflight.py (PLAN §9): each gate on synthetic inputs, PF5 against tests/fake_engine.py, PF6 and
PF8 on test_traces.py's synthetic kernels, PF4's readback with SGLang's own parser (where SGLang
imports: the image). CPU only; needs aiohttp (in the SGLang image), skipped without it; from the
repository root:
    PYTHONPATH=~/thunderagent-replay python3 -m unittest discover -s tests
"""
import asyncio
import importlib.util
import tempfile
import unittest
from pathlib import Path

import yaml

try:
    import aiohttp  # noqa: F401
except ModuleNotFoundError:
    raise unittest.SkipTest("aiohttp is not installed; it is in the SGLang image")

from client import engine, preflight
from test_traces import KERNEL_CLASSES_PATH, MOE_LAYERS, kernel, lockstep_kernels, write_trace

CONFIGS = Path(__file__).resolve().parent.parent / "configs"
read_config = lambda name: yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())
ENGINE, PLATFORM, PREFLIGHT, CELLS = read_config("engine"), read_config("platform_rtx6000"), read_config("preflight"), read_config("cells")

NCCL_TESTS_OUTPUT = """# nccl-tests
#       size         count      type   redop    root     time   algbw   busbw #wrong     time   algbw   busbw #wrong
#        (B)    (elements)                               (us)  (GB/s)  (GB/s)            (us)  (GB/s)  (GB/s)
{rows}
# Avg bus bandwidth    : 1.0
"""
PCIE_TOPOLOGY = "\tGPU0\tGPU1\tCPU Affinity\nGPU0\t X \tNODE\t0-31\nGPU1\tNODE\t X \t0-31\n"
NVLINK_TOPOLOGY = "\tGPU0\tGPU1\tCPU Affinity\nGPU0\t X \tNV12\t0-31\nGPU1\tNV12\t X \t0-31\n"


class GateTest(unittest.TestCase):
    def test_link_law(self):
        # t = 10 us + bytes / (20 GB/s = 20,000 bytes per us)
        rows = "\n".join(f"{size:>12} {size // 2:>12} bfloat16 sum -1 {10 + size / 20000:.3f} 1 1 0 9 1 1 0"
                         for size in (4096 * 4 ** k for k in range(8)))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "all_reduce.txt"
            path.write_text(NCCL_TESTS_OUTPUT.format(rows=rows))
            law = preflight.fit_link_law(path)
        self.assertAlmostEqual(law["latency_us"], 10, places=2)
        self.assertAlmostEqual(law["bandwidth_gb_s"], 20, places=2)

    def test_topology(self):
        platform = dict(PLATFORM, gpu_count=2)
        names = ["NVIDIA RTX PRO 6000 Blackwell Server Edition"] * 2
        self.assertEqual(preflight.check_topology(names, PCIE_TOPOLOGY, platform), [])
        self.assertEqual(len(preflight.check_topology(names, NVLINK_TOPOLOGY, platform)), 1)
        self.assertEqual(preflight.check_topology(names, NVLINK_TOPOLOGY, dict(platform, interconnect="nvlink")), [])
        self.assertEqual(len(preflight.check_topology(names[:1] + ["NVIDIA A100-SXM4-80GB"], PCIE_TOPOLOGY, platform)), 1)

    def test_peak_memory(self):
        self.assertEqual(preflight.check_peak_memory([(97887, 90000), (97887, 91000)], PREFLIGHT, PLATFORM), [])
        [failure] = preflight.check_peak_memory([(97887, 90000), (97887, 96500)], PREFLIGHT, PLATFORM)
        self.assertIn(str(PLATFORM["kv_pool_tokens"] - PREFLIGHT["pool_step_tokens"]), failure)

    def test_peak_memory_cell(self):
        cell = preflight.peak_memory_cell("sarathi", PREFLIGHT, 2)
        peak = PREFLIGHT["peak_memory"]["sarathi"]
        self.assertEqual(cell["configs"], [{"population": {"all": [peak["decodes_per_rank"], peak["context_tokens"]]},
                                            "injections": [[rank, peak["history_tokens"], peak["chunk_tokens"]]
                                                           for rank in (0, 1)]}])

    def test_tracing_overhead(self):
        iterations = [{"cell": "D", "config_index": 0, "step_ms": step_ms, "profiled": profiled, "profiler_overhead": False}
                      for step_ms, profiled in ((10.0, False), (10.2, False), (10.1, True), (10.2, True))]
        self.assertEqual(preflight.check_tracing_overhead(iterations, 0.03), [])
        iterations[2]["step_ms"] = iterations[3]["step_ms"] = 11.0
        self.assertEqual(len(preflight.check_tracing_overhead(iterations, 0.03)), 1)


class CensusTest(unittest.TestCase):
    """PF6 and PF8 on a two-rank window of test_traces.py's lockstep kernels (forwards 7 and 8)."""

    def write_window(self, directory: Path, rank1_shift_us: float, extra_kernel: str | None) -> dict:
        rank0, rank1 = lockstep_kernels(2)
        rank1 = [dict(k, start_us=k["start_us"] + rank1_shift_us) for k in rank1]
        if extra_kernel:
            rank0.append(kernel(extra_kernel, rank0[-1]["start_us"] + 1, 1))
        for rank, kernels in enumerate((rank0, rank1)):
            write_trace(directory / f"w-TP-{rank}-DP-{rank}-EP-{rank}.trace.json.gz", kernels)
        return {"trace_dir": str(directory), "first_forward_ct": 7, "last_forward_ct": 8}

    def test_census_and_clocks(self):
        with tempfile.TemporaryDirectory() as directory:
            window = self.write_window(Path(directory), 0, None)
            census_path = Path(directory) / "census.csv"
            self.assertEqual(preflight.check_kernel_census(window, KERNEL_CLASSES_PATH, PREFLIGHT, census_path), [])
            self.assertIn("nvjet_gemm_router,by_position", census_path.read_text())
            self.assertEqual(preflight.check_clock_alignment(window, KERNEL_CLASSES_PATH, MOE_LAYERS, 20), [])

    def test_unclassified_kernel_and_skewed_clock(self):
        with tempfile.TemporaryDirectory() as directory:
            window = self.write_window(Path(directory), 50, "mystery_kernel")
            [failure] = preflight.check_kernel_census(window, KERNEL_CLASSES_PATH, PREFLIGHT, Path(directory) / "census.csv")
            self.assertIn("mystery_kernel", failure)
            self.assertEqual(len(preflight.check_clock_alignment(window, KERNEL_CLASSES_PATH, MOE_LAYERS, 20)), 1)


class RoutingCheckTest(unittest.TestCase):
    def test_against_the_fake_engine(self):
        from fake_engine import FakeEngine
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            fake_engine = FakeEngine(run_dir / engine.PLUGIN_LOGS_SUBDIR, 4, 0.005, run_dir / "gates")
            engine_config = dict(ENGINE, server_url=fake_engine.start(), admission_gate_dir=str(run_dir / "gates"))
            try:
                cells_config = dict(CELLS, step_log_poll_s=0.001, engine_wait_timeout_s=10)
                failures = asyncio.run(preflight.check_routing_and_plugins(engine_config, cells_config, PREFLIGHT, run_dir))
            finally:
                fake_engine.stop()
        self.assertEqual(failures, [])


@unittest.skipUnless(importlib.util.find_spec("sglang") and importlib.util.find_spec("torch"),
                     "SGLang does not import here; it does in the image")
class ReadbackTest(unittest.TestCase):
    def setUp(self):
        import argparse
        from sglang.srt.server_args import ServerArgs
        self.command, _ = engine.build_server_command(ENGINE, PLATFORM, "sarathi", Path("/runs/x"))
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        flags = ENGINE["server_flags"]
        rank_state = {"memory_usage": {"token_capacity": PLATFORM["kv_pool_tokens"]},
                      "effective_max_running_requests_per_dp": flags["max_running_requests"] // flags["attn_dp_size"],
                      "env_vars": dict(ENGINE["server_env"])}
        passed = vars(parser.parse_args(self.command[3:]))
        self.server_info = {**passed, "version": ENGINE["sglang_version"],
                            "chunked_prefill_size": passed["chunked_prefill_size"] // flags["attn_dp_size"],   # per rank
                            "internal_states": [dict(rank_state) for _ in range(flags["attn_dp_size"])]}
        self.server_log = f"Using MoE kernel config from {PLATFORM['moe_config_dir']}/configs/triton_3_8_0/E=32.json.\n"

    def check(self) -> list[str]:
        return preflight.check_readback(self.server_info, self.command, self.server_log, ENGINE, PLATFORM, True)

    def test_matching_engine(self):
        self.assertEqual(self.check(), [])

    def test_redacted_admin_key(self):
        # SGLang after v0.5.22 reads every credential back redacted; another value is still a mismatch.
        self.assertEqual(self.server_info["admin_api_key"], engine.ADMIN_API_KEY)
        self.server_info["admin_api_key"] = "<redacted>"
        self.assertEqual(self.check(), [])
        self.server_info["admin_api_key"] = "another"
        self.assertEqual([failure.split(":")[0] for failure in self.check()], ["admin_api_key"])

    def test_mismatches(self):
        self.server_info["chunked_prefill_size"] = 4096
        self.server_info["internal_states"][2] = dict(self.server_info["internal_states"][2],
                                                      memory_usage={"token_capacity": 600000})
        self.server_log += "Using default MoE kernel config. Performance might be sub-optimal!\n"
        failures = self.check()
        self.assertEqual(len(failures), 3, failures)
        self.assertIn("chunked_prefill_size", failures[0])


if __name__ == "__main__":
    unittest.main()
