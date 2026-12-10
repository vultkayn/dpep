"""agentic_prefill/zgrid (run.py, summarize.py, bilinear.py) against tests/fake_engine.py: a small grid on two layouts,
each cell measured through client/inject.py run_cells; synthetic kernel traces, written in place of the fake's empty
ones, carry a known bilinear z on the chunk's replica, which the reduction must find as A_w and the summary's fit
recover; a resumed campaign starts no engine; a failed run restarts the engine for the cells left; a window that does
not split keeps its traces and is counted. CPU only; needs aiohttp and numpy; from the repository root:
    python3 -m unittest tests.test_zgrid
"""
import gzip
import json
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import yaml

try:
    import aiohttp  # noqa: F401
    import numpy  # noqa: F401
except ModuleNotFoundError as missing:
    raise unittest.SkipTest(f"{missing.name} is not installed")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fake_engine import FakeEngine  # noqa: E402

from agentic_prefill.e2 import run as e2_run  # noqa: E402
from agentic_prefill.zgrid import bilinear  # noqa: E402
from agentic_prefill.zgrid import run as zgrid_run  # noqa: E402
from agentic_prefill.zgrid import summarize  # noqa: E402
from client import engine  # noqa: E402

ITERATION_S = 0.004
MOE_LAYERS = yaml.safe_load((zgrid_run.e2_run.REPOSITORY / "configs" / "engine.yaml").read_text())["moe_layers"]
POST_US = 3.0      # the LM head and sampling after a forward's last combine, counted in the next forward's A_w
DECODE_OWN_US = 40.0
IDLE_OWN_US = 2.0
GATHER_US, MOE_US, COMBINE_US = 4.0, 20.0, 6.0


def true_z_ms(pi: int, c: int) -> float:
    """The chunk replica's A_w in the synthetic traces: bilinear, with a known causal (ragged) part."""
    return 1.0 + 0.01 * c + 1e-4 * pi + 2e-5 * c * pi


def ragged_ms(pi: int, c: int) -> float:
    return 1e-4 * c * c


def config_for_test() -> dict:
    config = zgrid_run.read_config()
    config["layouts"] = {"T-D2": {"attn_dp_size": 2, "tp_size": 4, "ep_size": 4},    # attention TP 2
                         "T-D4": {"attn_dp_size": 4, "tp_size": 4, "ep_size": 4}}    # attention TP 1
    config["grid"] = {"context_tokens": [0, 64, 256, 512], "chunk_tokens": [8, 16, 32]}
    config["fit_min_context_tokens"] = 64
    config["campaigns"] = {"test": {"layouts": ["T-D4", "T-D2"], "context_tokens": [0, 64, 256, 512],
                                    "chunk_tokens": [8, 16, 32], "repeats": 2},
                           "small": {"layouts": ["T-D4"], "context_tokens": [64], "chunk_tokens": [8], "repeats": 1}}
    config["population"] = {"decodes_per_gpu": 1, "context_tokens": 50}
    config["cells"] = {"decode_steps_between_injections": 2, "population_settle_steps": 2,
                       "profiled_window_iterations": 6, "population_max_new_tokens": 1000, "token_id_seed": 0,
                       "profile_lead_iterations": 4, "step_log_poll_s": 0.001, "engine_wait_timeout_s": 10,
                       "injection_attempts": 2}
    return config


def kernel(name: str, start_us: float, duration_us: float, grid=None) -> dict:
    return {"name": name, "start_us": start_us, "duration_us": duration_us, "grid": grid}


def window_traces(first: int, last: int, chunks: dict[int, tuple[int, int, int]], n_ranks: int,
                  broken: bool = False) -> list[list[dict]]:
    """Each attention-DP rank's kernels over forwards first..last in lockstep: per layer its own work (decode
    attention on the decoding ranks; on the chunk's rank in its forward, the ragged and paged prefill kernels of the
    chunk's true z), the gather, the MoE and the combine; the LM head and sampling after each forward.
    chunks: forward_ct -> (rank, π, c). broken: the gathers of the last forward missing (the split fails)."""
    kernels, t = [[] for _ in range(n_ranks)], 0.0
    for forward_ct in range(first, last + 1):
        chunk = chunks.get(forward_ct)
        own = [IDLE_OWN_US if rank == 0 else DECODE_OWN_US for rank in range(n_ranks)]
        if chunk:
            rank, pi, c = chunk
            own[rank] = true_z_ms(pi, c) * 1000 / MOE_LAYERS
            ragged_us = ragged_ms(pi, c) * 1000 / MOE_LAYERS
        for layer in range(MOE_LAYERS):
            gather_end = t + max(own) + GATHER_US
            moe_end = gather_end + MOE_US
            for rank in range(n_ranks):
                gather_start = t + own[rank]
                if chunk and rank == chunk[0]:
                    work = [kernel("gemm_qkv", t, 1.0),
                            kernel("void flashinfer::BatchPrefillWithRaggedKVCacheKernel<...>", t + 1, ragged_us, [8, 1, 1]),
                            kernel("void flashinfer::BatchPrefillWithPagedKVCacheKernel<...>", t + 1 + ragged_us,
                                   own[rank] - 1 - ragged_us, [16, 1, 1])]
                elif rank == 0:
                    work = [kernel("rmsnorm", t, own[rank])]
                else:
                    work = [kernel("gemm_qkv", t, 10.0), kernel("BatchDecodeWithPagedKVCache", t + 10, own[rank] - 10)]
                if not (broken and forward_ct == last):
                    work.append(kernel("ncclDevKernel_AllReduce_Sum_bf16_RING_LL", gather_start, gather_end - gather_start))
                kernels[rank] += work + [kernel("gemm_router", gather_end, 5.0),
                                         kernel("fused_moe_kernel", gather_end + 5, MOE_US - 5),
                                         kernel("ncclDevKernel_Reduce_Sum_bf16_RING_LL", moe_end, COMBINE_US)]
            t = moe_end + COMBINE_US
        for rank_kernels in kernels:
            rank_kernels += [kernel("gemm_lm_head", t, POST_US - 1), kernel("argmax_kernel", t + POST_US - 1, 1.0)]
        t += POST_US
    return kernels


def write_trace(path: Path, kernels: list[dict]) -> None:
    events = [{"ph": "M", "name": "process_name"}]
    events += [{"ph": "X", "cat": "kernel", "name": k["name"], "ts": k["start_us"], "dur": k["duration_us"],
                "args": {"grid": k["grid"], "blocks per SM": 2.0} if k["grid"] else {}} for k in kernels]
    path.write_bytes(gzip.compress(json.dumps({"traceEvents": events}).encode()))


class SyntheticTraces:
    """run_campaign's reduce: first replace each new window's empty fake traces by synthetic ones, one file per GPU
    named as SGLang names them (each replica's GPUs share its kernels), then zgrid_run.reduce_chunk_windows."""

    def __init__(self, layouts: dict, broken_profile_ids: set[str] = frozenset()):
        self.layouts = layouts
        self.broken = broken_profile_ids
        self.written: set[tuple[Path, str]] = set()

    def __call__(self, run_dir: Path, moe_layers: int, keep_traces: bool) -> dict:
        assert moe_layers == MOE_LAYERS
        layout = self.layouts[run_dir.name.rsplit("-", 1)[0]]
        d, t = layout["attn_dp_size"], layout["tp_size"] // layout["attn_dp_size"]
        records = zgrid_run.read_jsonl(run_dir / zgrid_run.CELLS_FILE)
        chunk_by_window = {record["profile_id"]: (record["forward_ct"], record["rank"], record["history_tokens"],
                                                  record["chunk_tokens"])
                           for record in records if record["record"] == "injection" and record["profile_id"]}
        for window in (record for record in records if record["record"] == "profile_window"):
            if (run_dir, window["profile_id"]) in self.written:
                continue
            self.written.add((run_dir, window["profile_id"]))
            trace_dir = run_dir / engine.TRACES_SUBDIR / window["profile_id"]
            for path in trace_dir.glob("*.trace.json.gz"):
                path.unlink()
            forward_ct, rank, pi, c = chunk_by_window[window["profile_id"]]
            kernels = window_traces(window["first_forward_ct"], window["last_forward_ct"], {forward_ct: (rank, pi, c)},
                                    d, broken=window["profile_id"] in self.broken)
            for gpu in range(d * t):
                write_trace(trace_dir / f"{window['profile_id']}-TP-{gpu}-DP-{gpu // t}-EP-{gpu}.trace.json.gz",
                            kernels[gpu // t])
        return zgrid_run.reduce_chunk_windows(run_dir, moe_layers, keep_traces)


class FakeLauncher:
    """run.py's Launcher calls on fake engines, one per start; retract_in_starts: the starts (1-based) in whose engine
    a population decode is retracted, which fails the run in progress."""

    def __init__(self, gate_dir: Path, retract_in_starts: tuple[int, ...] = ()):
        self.gate_dir = gate_dir
        self.retract_in_starts = retract_in_starts
        self.starts: list[tuple[str, dict]] = []
        self.readbacks = 0

    def start(self, engine_config: dict, platform_config: dict, load_name: str, run_dir: Path) -> e2_run.EngineHandle:
        load = engine_config["loads"][load_name]
        self.starts.append((load_name, load))
        flags = engine_config["server_flags"]
        fake = FakeEngine(run_dir / engine.PLUGIN_LOGS_SUBDIR, flags["attn_dp_size"], ITERATION_S, self.gate_dir)
        if len(self.starts) in self.retract_in_starts:
            fake.retract_at_forward_ct = 40
        return e2_run.EngineHandle(fake.start(), run_dir, fake.stop, fake)

    def readback(self, handle, engine_config, platform_config, config, spec, cells) -> dict:
        self.readbacks += 1
        assert engine_config["admission_gate_dir"] == str(self.gate_dir)
        return {}

    def check_model(self, model_path: str) -> None:
        assert model_path == "Qwen/Qwen3-Coder-30B-A3B-Instruct"


class ZgridTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        root = Path(self.directory.name)
        self.config = config_for_test()
        self.config_path = root / "zgrid.yaml"
        self.config_path.write_text(yaml.safe_dump(self.config, sort_keys=False))
        self.results_dir = root / "results"
        self.gate_dir = root / "gates"
        self.node = {"name": "test-node", "moe_config_dir": "/nonexistent", "admission_gate_dir": str(self.gate_dir)}

    def tearDown(self):
        self.directory.cleanup()

    def run_campaign(self, launcher: FakeLauncher, campaign: str = "test", **options) -> dict:
        reduce = options.pop("reduce", None) or SyntheticTraces(self.config["layouts"])
        return zgrid_run.run_campaign(campaign, self.config_path, self.results_dir, launcher=launcher, node=self.node,
                                      reduce=reduce, **options)

    def test_campaign_measures_every_cell_and_resumes(self):
        launcher = FakeLauncher(self.gate_dir)
        outcome = self.run_campaign(launcher)
        self.assertEqual(outcome, {"measured": 24, "total": 24, "left": {}})
        # One engine per layout, separate batching, a chunk budget of the largest c per replica.
        self.assertEqual(launcher.starts, [("T-D4", {"chunked_prefill_size": 4 * 32, "enable_mixed_chunk": False,
                                                     "pin_kv_pool": False}),
                                           ("T-D2", {"chunked_prefill_size": 2 * 32, "enable_mixed_chunk": False,
                                                     "pin_kv_pool": False})])
        campaign_dir = self.results_dir / "test"
        steps = zgrid_run.read_jsonl(campaign_dir / "steps.jsonl")
        self.assertEqual([(step["layout"], step["status"], step["cells_measured"], step["windows_reduced"])
                          for step in steps], [("T-D4", "finished", 12, 24), ("T-D2", "finished", 12, 24)])
        for layout in ("T-D4", "T-D2"):
            run_dir = campaign_dir / f"{layout}-1"
            rows = zgrid_run.read_jsonl(run_dir / zgrid_run.CHUNK_COSTS_FILE)
            self.assertEqual(len(rows), 24)
            for row in rows:
                self.assertEqual(row["rank"], 0)
                self.assertEqual(row["layers"], MOE_LAYERS)
                # A_w: the chunk's own work, and the LM head and sampling of the forward before unless the window's first.
                self.assertAlmostEqual(row["worker_cost_ms"], true_z_ms(row["pi"], row["c"]), delta=POST_US / 1000 + 1e-6)
                self.assertAlmostEqual(row["prefill_attention"]["ragged"]["ms"], ragged_ms(row["pi"], row["c"]), places=6)
            self.assertEqual(list((run_dir / engine.TRACES_SUBDIR).glob("*/*.gz")), [])   # deleted once reduced
            # Every population decode on the replicas but the chunk's, none on it.
            cells = zgrid_run.read_jsonl(run_dir / zgrid_run.CELLS_FILE)
            populations = {tuple(map(tuple, record["population"])) for record in cells if record["record"] == "config"}
            d = self.config["layouts"][layout]["attn_dp_size"]
            t = self.config["layouts"][layout]["tp_size"] // d
            self.assertEqual(populations, {((0, 0),) + ((t, 50),) * (d - 1)})

        again = FakeLauncher(self.gate_dir)
        self.assertEqual(self.run_campaign(again), {"measured": 24, "total": 24, "left": {}})
        self.assertEqual(again.starts, [])

        out = Path(self.directory.name) / "summary"
        summarize_args = ["summarize", str(campaign_dir), "--out", str(out)]
        with unittest.mock.patch.object(sys, "argv", summarize_args), unittest.mock.patch("builtins.print"):
            summarize.main()
        grid = {(row["layout"], int(row["pi"]), int(row["c"])): row for row in summarize.read_csv(out / "measured_grid.csv")}
        self.assertEqual(len(grid), 24)
        for (layout, pi, c), row in grid.items():
            self.assertEqual(row["n"], 2)
            self.assertAlmostEqual(row["z_ms"], true_z_ms(pi, c), delta=POST_US / 1000 + 1e-6)
        fits = {(row["layout"], row["fit"]): row for row in summarize.read_csv(out / "measured_fits.csv")}
        headline = fits[("T-D4", "pi>=64")]
        self.assertGreater(headline["r2"], 0.99999)
        self.assertAlmostEqual(headline["f"], 2e-5, delta=1e-7)
        self.assertAlmostEqual(headline["b"], 0.01, delta=1e-4)
        summary = (out / "summary.txt").read_text()
        self.assertIn("T-D4 (d 4, t 1): 12 cells, 24 traced chunk forwards", summary)
        self.assertIn("R² 1.0000", summary)
        for name in ("measured.csv", "measured_pairs.csv", "measured_slices.csv", "measured_dz_vs_dc.png",
                     "measured_dz_vs_dc_linear.png", "measured_dz_vs_dpi.png", "measured_quadratic_share.png"):
            self.assertTrue((out / name).exists(), name)

        # grid.txt typed back gives the same grid and fit on the dev box.
        redrawn = Path(self.directory.name) / "redrawn"
        with unittest.mock.patch.object(sys, "argv", ["summarize", "--from-grid", str(out / "grid.txt"), "--config",
                                                      str(self.config_path), "--out", str(redrawn)]), \
                unittest.mock.patch("builtins.print"):
            summarize.main()
        refit = {(row["layout"], row["fit"]): row for row in summarize.read_csv(redrawn / "measured_fits.csv")}
        self.assertAlmostEqual(refit[("T-D4", "pi>=64")]["f"], headline["f"], delta=0.01 * headline["f"])   # 4 digits typed back
        self.assertTrue((redrawn / "measured_dz_vs_dc.png").exists())

    def test_failed_run_restarts_the_engine_for_the_cells_left(self):
        launcher = FakeLauncher(self.gate_dir, retract_in_starts=(1,))
        outcome = self.run_campaign(launcher, layouts=["T-D4"])
        self.assertEqual(outcome, {"measured": 12, "total": 12, "left": {}})
        campaign_dir = self.results_dir / "test"
        steps = zgrid_run.read_jsonl(campaign_dir / "steps.jsonl")
        self.assertEqual([step["status"] for step in steps], ["failed", "finished"])
        self.assertEqual(sum(step["cells_measured"] for step in steps), 12)
        self.assertLess(steps[0]["cells_measured"], 12)
        failures = zgrid_run.read_jsonl(campaign_dir / "failures.jsonl")
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0]["status"], "failed")
        # Each cell measured once over the two starts.
        configs = [tuple(record["injections"][0][1:]) for run_dir in zgrid_run.engine_dirs(campaign_dir, "T-D4")
                   for record in zgrid_run.read_jsonl(run_dir / zgrid_run.CELLS_FILE) if record["record"] == "config"]
        self.assertEqual(sorted(configs), sorted((pi, c) for pi in (0, 64, 256, 512) for c in (8, 16, 32)))

    def test_a_window_that_does_not_split_keeps_its_traces(self):
        broken = "Z-pi64-c8-c0-r0-a0"
        launcher = FakeLauncher(self.gate_dir)
        self.run_campaign(launcher, "small", reduce=SyntheticTraces(self.config["layouts"], {broken}))
        run_dir = self.results_dir / "small" / "T-D4-1"
        rows = zgrid_run.read_jsonl(run_dir / zgrid_run.CHUNK_COSTS_FILE)
        self.assertEqual([row["profile_id"] for row in rows], [broken])
        self.assertIn("AssertionError", rows[0]["error"])
        self.assertEqual(len(list((run_dir / engine.TRACES_SUBDIR / broken).glob("*.gz"))), 4)
        samples, counts = summarize.measured_samples(self.results_dir / "small",
                                                     json.loads((self.results_dir / "small" / "plan.json").read_text())["config"],
                                                     MOE_LAYERS)
        self.assertEqual(samples, [])
        self.assertEqual(counts["T-D4"], {"injections": 0, "errors": {"AssertionError": 1}, "cells": 1})

    def test_plan_and_bilinear_views(self):
        config = zgrid_run.campaign_config(zgrid_run.read_config(), "full")
        spec = zgrid_run.engine_spec(config, "S-D2")
        self.assertEqual((spec.attn_dp_size, spec.attn_tp_size, spec.decodes_per_replica, spec.chunk_tokens),
                         (2, 4, 32, 4096))
        self.assertEqual(spec.load_flags(), {"chunked_prefill_size": 8192, "enable_mixed_chunk": False})
        cells = zgrid_run.grid_cells(config, spec)
        self.assertEqual(len(cells), 112)
        self.assertEqual(cells[0]["configs"][0], {"population": {1: [32, 16384]}, "injections": [[0, 0, 64]]})
        self.assertEqual(zgrid_run.capacity_tokens(config, spec), 32 * (16384 + 512 + 1))
        # The bilinear views on an exactly bilinear z: proportional shifts, the fit exact.
        rows = [{"pi": pi, "c": c, "z_ms": true_z_ms(pi, c), "new_kernel_ms": ragged_ms(pi, c)}
                for pi in (0, 1024, 4096) for c in (64, 256, 1024)]
        analysis = bilinear.analyse(rows, (), 1024)[()]
        self.assertAlmostEqual(analysis["fits"]["pi>=1024"]["r2"], 1.0)
        self.assertLess(max(bilinear.pair_deviations(analysis, "c")), 1e-9)
        self.assertLess(max(bilinear.pair_deviations(analysis, "pi")), 1e-9)
        pairs = bilinear.pair_rows(rows, "c")
        self.assertEqual(len(pairs), 9)
        self.assertEqual(bilinear.tokens_label(131072), "128K")


if __name__ == "__main__":
    unittest.main()
