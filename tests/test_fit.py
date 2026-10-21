"""analysis/fit.py (PLAN §6.5) on synthetic cell iterations drawn from known constants: the laws recover
them, the MoE law comes back from a synthetic scan and matches the cells' MoE phases, the predicted
step equals the simulator's own, and the hold-outs of an exact law have no error. CPU only; from the repository root:
    PYTHONPATH=~/thunderagent-replay python3 -m unittest discover -s tests
"""
import math
import tempfile
import unittest
from pathlib import Path

import simulator
import yaml

from analysis import fit

TRUE = {"latency": 5.0, "decode_per_request": 0.1, "beta_decode": 2e-5, "gamma": 0.01, "alpha": 2e-6, "beta": 5e-7,
        "latency_prefill_by_graph_mode": {"eager": 15.0, "prefill_graph": 8.0}}
MOE = {"intercept": 3.0, "per_token": 0.004, "width": 256, "per_unpadded_token": 0.001}   # one rank's, ms
TRANSFER = {"intercept": 1.0, "per_token": 0.002}                 # the transfer phase, ms
N_RANKS = 4


def rank_row(decodes: int, context_tokens: int, chunk: tuple[int, int] | None = None,
             graph_mode: str = "decode_graph", padding_mode: str = "MAX_LEN") -> dict:
    """A step row: decodes of context_tokens each (context - 1 cached), and a chunk (H, C) if any."""
    chunks = [] if chunk is None else [{"rid": "x", "prefix_tokens": chunk[0], "chunk_tokens": chunk[1]}]
    local_tokens = decodes + sum(c["chunk_tokens"] for c in chunks)
    return {"decodes": decodes, "decode_kv_tokens": decodes * (context_tokens - 1), "chunks": chunks,
            "local_tokens": local_tokens, "padded_tokens": local_tokens, "graph_mode": graph_mode,
            "padding_mode": padding_mode}


def true_worker_cost_ms(row: dict) -> float:
    """A_w by the true constants: the decode law, plus the chunk law if the row has a chunk."""
    cost = TRUE["latency"] + TRUE["decode_per_request"] * row["decodes"] + TRUE["beta_decode"] * row["decode_kv_tokens"]
    for chunk in row["chunks"]:
        history, tokens = chunk["prefix_tokens"], chunk["chunk_tokens"]
        cost += (TRUE["latency_prefill_by_graph_mode"][row["graph_mode"]] + TRUE["gamma"] * tokens
                 + TRUE["alpha"] * tokens * (tokens + 1) / 2 + TRUE["beta"] * tokens * history)
    return cost


def true_moe_ms(tokens: int) -> float:
    """One rank's MoE phase over `tokens` gathered tokens by the true law."""
    return (MOE["intercept"] + MOE["per_token"] * math.ceil(tokens / MOE["width"]) * MOE["width"]
            + MOE["per_unpadded_token"] * tokens)


def iteration(cell: str, config_index: int, rows: list[dict], injection: tuple[int, int, int] | None = None) -> dict:
    """A traced cell iteration: costs by the true laws, the step time and every rank's GPU time their
    sum (no host time)."""
    gathered = sum(row["padded_tokens"] for row in rows)
    moe_ms = true_moe_ms(gathered)
    transfer_ms = TRANSFER["intercept"] + TRANSFER["per_token"] * gathered
    worker_costs = [true_worker_cost_ms(row) for row in rows]
    injections = [] if injection is None else [{"rank": injection[0], "history_tokens": injection[1],
                                                "chunk_tokens": injection[2]}]
    step_ms = max(worker_costs) + moe_ms + transfer_ms
    return {"cell": cell, "config_index": config_index, "ranks": [{**row, "gpu_ms": step_ms} for row in rows],
            "injections": injections, "step_ms": step_ms, "profiled": False, "profiler_overhead": False,
            "costs": {"moe_ms": moe_ms, "transfer_ms": transfer_ms,
                      "ranks": [{"worker_cost_ms": cost, "moe_ms": moe_ms, "transfer_ms": transfer_ms}
                                for cost in worker_costs]}}


def synthetic_iterations() -> list[dict]:
    """The cells of cells.yaml that the fit uses, one iteration each."""
    iterations = [iteration("D", index, [rank_row(decodes, context)] * N_RANKS)
                  for index, (decodes, context) in enumerate([(2, 65536), (8, 16384), (8, 49152), (32, 8192)])]
    chunk_cells = [("I", "eager", 8, [(0, 16), (0, 128), (0, 256), (0, 504), (32768, 128), (32768, 504),
                                      (131072, 128), (131072, 504)]),
                   ("I-alone", "eager", 0, [(0, 504), (32768, 504), (131072, 504)]),
                   ("L", "eager", 8, [(0, 4088), (131072, 4088)]),
                   ("L", "prefill_graph", 8, [(0, 1024), (0, 2040), (131072, 1024), (131072, 2040)])]
    for cell, graph_mode, decodes, chunks in chunk_cells:
        for index, (history, tokens) in enumerate(chunks):
            others = [rank_row(decodes, 16384, graph_mode=graph_mode, padding_mode="SUM_LEN")] * (N_RANKS - 1)
            rows = [rank_row(decodes, 16384, (history, tokens), graph_mode, "SUM_LEN"), *others]
            iterations.append(iteration(cell, index, rows, (0, history, tokens)))
    return iterations


def exact_constants() -> dict:
    """The true constants in the simulator's convention (MoE in single-GPU equivalents). The synthetic
    decode law's c_d is all gamma, so that the simulator's alpha does not add to it."""
    return {**TRUE, "latency_prefill": 15.0, "moe_intercept": MOE["intercept"] * N_RANKS,
            "moe_per_token": MOE["per_token"] * N_RANKS, "moe_staircase_width": MOE["width"],
            "moe_per_unpadded_token": MOE["per_unpadded_token"] * N_RANKS,
            "ep_transfer_intercept": TRANSFER["intercept"], "ep_transfer_per_token": TRANSFER["per_token"],
            "alpha": 0, "gamma": TRUE["decode_per_request"]}


class FitTest(unittest.TestCase):
    def setUp(self):
        self.iterations = synthetic_iterations()

    def test_decode_and_chunk_laws(self):
        decode_law = fit.fit_decode_law(self.iterations)
        for name in ("latency", "decode_per_request", "beta_decode"):
            self.assertAlmostEqual(decode_law[name] / TRUE[name], 1, places=6)
        chunk_law = fit.fit_chunk_law(self.iterations, decode_law)
        for name in ("gamma", "alpha", "beta"):
            self.assertAlmostEqual(chunk_law[name] / TRUE[name], 1, places=5)
        for mode, latency_prefill in TRUE["latency_prefill_by_graph_mode"].items():
            self.assertAlmostEqual(chunk_law["latency_prefill_by_graph_mode"][mode], latency_prefill, places=5)
        self.assertEqual(chunk_law["chunk_iterations_by_graph_mode"], {"eager": 13, "prefill_graph": 4})

    def test_transfer_law_and_the_moe_engine_check(self):
        transfer_law = fit.fit_transfer_law(self.iterations)
        self.assertAlmostEqual(transfer_law["intercept"], TRANSFER["intercept"], places=6)
        self.assertAlmostEqual(transfer_law["per_token"], TRANSFER["per_token"], places=9)
        self.assertEqual(transfer_law["rank_spread"], 0)
        check = fit.moe_engine_check(self.iterations, fit.cost_model(exact_constants()))
        self.assertTrue(all(abs(ratio - 1) < 1e-9 for ratio in check["ratio_by_gathered_tokens"].values()))
        self.assertEqual(check["rank_spread"], 0)

    def test_moe_law_from_a_scan(self):
        with tempfile.TemporaryDirectory() as directory:
            scan_path = Path(directory) / "moe_scan.csv"
            scan_path.write_text("iteration_tokens,expert_compute_ms\n"
                                 + "".join(f"{t},{true_moe_ms(t)}\n" for t in range(16, 8720, 16)))
            moe_law = fit.fit_moe_scan(scan_path, range(16, 2064, 16))
        self.assertEqual(moe_law["moe_staircase_width"], MOE["width"])
        self.assertAlmostEqual(moe_law["scan_intercept_ms"], MOE["intercept"], places=6)
        self.assertAlmostEqual(moe_law["scan_per_token_ms"], MOE["per_token"], places=9)
        self.assertAlmostEqual(moe_law["scan_per_unpadded_token_ms"], MOE["per_unpadded_token"], places=9)
        self.assertLess(moe_law["scan_max_relative_error"], 1e-9)

    def test_predicted_step_is_the_simulators(self):
        costs = simulator.CostModel(alpha=2e-6, beta=5e-7, beta_decode=2e-5, gamma=0.01, latency=5, latency_prefill=15,
                                    moe_intercept=12, moe_per_token=0.016, moe_staircase_width=256,
                                    moe_per_unpadded_token=0.004,
                                    ep_transfer_intercept=1, ep_transfer_per_token=0.002)
        rows = [rank_row(8, 16384, (32768, 504)), rank_row(8, 16384), rank_row(0, 0), rank_row(32, 8192)]
        batches = [simulator.Batch([(simulator.Request(0, 0, 10, row["decode_kv_tokens"] // max(row["decodes"], 1)), 1)
                                    for _ in range(row["decodes"])]) for row in rows]
        batches[0].items.append((simulator.Request(0, 504, 10, 32768), 504))
        tokens = sum(batch.n_tokens for batch in batches)
        simulator_dt = (costs.latency + costs.latency_prefill + max(batch.cost(costs) for batch in batches)
                        + costs.ep_transfer(tokens) + costs.moe(tokens, len(batches)))
        self.assertAlmostEqual(fit.predicted_step_ms({"ranks": rows}, costs), simulator_dt, places=9)

    def test_max_len_padding_terms_are_those_of_padded_iterations(self):
        # The D cells' MAX_LEN iterations carry no padding; one I-split iteration pads every rank to 512.
        rows = [rank_row(8, 16384, (0, 504), "eager")] + [rank_row(8, 16384, graph_mode="eager")] * (N_RANKS - 1)
        padded = iteration("I-split", 0, [{**row, "padded_tokens": 512} for row in rows], (0, 0, 504))
        constants = exact_constants()
        coupling = fit.coupling_residuals([*self.iterations, padded], constants)
        costs, tokens = fit.cost_model(constants), fit.iteration_tokens(padded)
        self.assertAlmostEqual(coupling["max_len_padding_moe"],
                               padded["costs"]["moe_ms"] / costs.moe(tokens, N_RANKS) - 1, places=9)
        self.assertAlmostEqual(coupling["max_len_padding_transfer"],
                               padded["costs"]["transfer_ms"] / costs.ep_transfer(tokens) - 1, places=9)
        self.assertGreater(coupling["max_len_padding_moe"], 0.1)

    def test_platform_constants_holdouts_and_cost_file(self):
        constants = exact_constants()
        holdout = [iteration("D-skew", 0, [rank_row(8, 49152)] + [rank_row(8, 16384)] * (N_RANKS - 1))]
        # Profiled iterations, and those next to a window, pay the profiler's host time: not latencies.
        holdout += [{**holdout[0], "step_ms": holdout[0]["step_ms"] + 1000, flag: True}
                    for flag in ("profiled", "profiled", "profiler_overhead")]
        errors = fit.holdout_errors(holdout, constants)
        self.assertAlmostEqual(errors["D-skew-c0"]["relative_error"], 0, places=9)
        self.assertAlmostEqual(errors["D-skew-c0"]["step_relative_error"], 0, places=9)
        coupling = fit.coupling_residuals(self.iterations, {**TRUE, **constants})
        self.assertEqual(set(coupling["mixed_batch_non_additivity_ms"]),
                         {"H=0,C=504", "H=32768,C=504", "H=131072,C=504"})
        with tempfile.TemporaryDirectory() as directory:
            cost_path = Path(directory) / "qwen3_30b_rtx6000_4w.yaml"
            fit.write_cost_file(cost_path, constants, 688128)
            written = yaml.safe_load(cost_path.read_text())
            system, _, _ = simulator.setup(["--config", str(cost_path), "--shy", "--requests", "1"])
        self.assertEqual(written["memory_capacity"], 688128)
        self.assertEqual(system.cost.moe_staircase_width, 256)
        self.assertAlmostEqual(system.cost.moe_per_unpadded_token, MOE["per_unpadded_token"] * N_RANKS)
        self.assertAlmostEqual(system.cost.beta_decode, TRUE["beta_decode"])

    def test_holdouts_are_on_gpu_time(self):
        # The overlap scheduler hands an iteration's result late or early: its step time moves, its GPU
        # time does not, and the hold-out is checked on the GPU time.
        exact = iteration("D-skew", 0, [rank_row(8, 49152)] + [rank_row(8, 16384)] * (N_RANKS - 1))
        shifted = {**exact, "step_ms": exact["step_ms"] - 20}
        errors = fit.holdout_errors([shifted], exact_constants())["D-skew-c0"]
        self.assertAlmostEqual(errors["relative_error"], 0, places=9)
        self.assertAlmostEqual(errors["step_relative_error"], exact["step_ms"] / shifted["step_ms"] - 1, places=9)
        without_device_time = {**exact, "forward_ct": 7, "ranks": [{**row, "gpu_ms": None} for row in exact["ranks"]]}
        with self.assertRaises(AssertionError):
            fit.holdout_errors([without_device_time], exact_constants())


if __name__ == "__main__":
    unittest.main()
