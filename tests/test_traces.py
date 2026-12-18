"""analysis/traces.py (PLAN §6.5, §7.2) on synthetic kernel traces of two ranks in lockstep, two MoE
layers per forward: one rank's trace starts with the end of the forward before the window, the ranks
are slow in different layers, and each combine is two grouped kernels. CPU only; from the repository
root:
    PYTHONPATH=~/thunderagent-replay python3 -m unittest discover -s tests
"""
import gzip
import json
import tempfile
import unittest
from pathlib import Path

from analysis import traces

KERNEL_CLASSES_PATH = Path(__file__).resolve().parent.parent / "configs" / "kernel_classes.yaml"
MOE_LAYERS = 2
OWN_US = [[40, 20], [20, 40]]   # rank → layer → its own work before the gather
GATHER_US, MOE_US, COMBINE_US, POST_US = 4, 20, 6, 3   # the gather's transfer, MoE phase, combine, LM head + sampling


def kernel(name: str, start_us: float, duration_us: float) -> dict:
    return {"name": name, "start_us": start_us, "duration_us": duration_us}


def lockstep_kernels(n_forwards: int, idle_us: float = 0.0) -> list[list[dict]]:
    """Each rank's kernels: per layer its own work (a projection GEMM, attention), the gather, which ends
    on every rank once the slowest arrives, the MoE (router GEMM, experts) and the combine (two grouped
    reduces); after the layers, the LM head and sampling, then idle_us of idle GPU. 16 kernels per
    forward and rank."""
    kernels, t = [[], []], 0.0
    for _ in range(n_forwards):
        for layer in range(MOE_LAYERS):
            gather_end = t + max(own[layer] for own in OWN_US) + GATHER_US
            moe_end = gather_end + MOE_US
            for rank, own in enumerate(OWN_US):
                gather_start = t + own[layer]
                kernels[rank] += [
                    kernel("nvjet_gemm_qkv", t, 10), kernel("BatchDecodeWithPagedKVCache", t + 10, own[layer] - 10),
                    kernel("ncclDevKernel_AllReduce_Sum_bf16_RING_LL", gather_start, gather_end - gather_start),
                    kernel("nvjet_gemm_router", gather_end, 5), kernel("fused_moe_kernel", gather_end + 5, MOE_US - 5),
                    kernel("ncclDevKernel_Reduce_Sum_bf16_RING_LL", moe_end, COMBINE_US / 2),
                    kernel("ncclDevKernel_Reduce_Sum_bf16_RING_LL", moe_end + COMBINE_US / 2, COMBINE_US / 2)]
            t = moe_end + COMBINE_US
        for rank_kernels in kernels:
            rank_kernels += [kernel("nvjet_gemm_lm_head", t, POST_US - 1), kernel("argmax_kernel", t + POST_US - 1, 1)]
        t += POST_US + idle_us
    return kernels


def window_kernels(idle_us: float = 0.0) -> dict[int, list[dict]]:
    """Forwards 7 and 8 of a window after forward 6: rank 0's trace starts at the second reduce of forward
    6's first combine, rank 1's at forward 7; idle_us of idle GPU before each forward."""
    rank0, rank1 = lockstep_kernels(3, idle_us)
    return {0: rank0[6:], 1: rank1[16:]}


def write_trace(path: Path, kernels: list[dict]) -> None:
    events = [{"ph": "M", "name": "process_name"},
              {"cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 0, "dur": 1},
              {"cat": "gpu_memcpy", "name": "Memcpy HtoD (Pinned -> Device)", "ts": 0, "dur": 2}]
    events += [{"ph": "X", "cat": "kernel", "name": k["name"], "ts": k["start_us"], "dur": k["duration_us"]}
               for k in reversed(kernels)]
    path.write_bytes(gzip.compress(json.dumps({"traceEvents": events}).encode()))


class TracesTest(unittest.TestCase):
    def setUp(self):
        self.kernel_classes = traces.load_kernel_classes(KERNEL_CLASSES_PATH)
        self.split = {rank: traces.split_iterations(kernels, [7, 8], self.kernel_classes, MOE_LAYERS)
                      for rank, kernels in window_kernels().items()}

    def test_split_drops_the_previous_forward(self):
        self.assertEqual([len(self.split[0][7]), len(self.split[0][8])], [16, 16])  # each with the post before it
        self.assertEqual([len(self.split[1][7]), len(self.split[1][8])], [14, 16])  # the window's first: none
        self.assertEqual(self.split[0][7][0]["name"], "nvjet_gemm_lm_head")
        with self.assertRaises(AssertionError):
            traces.split_iterations(window_kernels()[1], [7, 8, 9], self.kernel_classes, MOE_LAYERS)

    def test_iteration_costs(self):
        first, second = (traces.iteration_costs({rank: self.split[rank][forward_ct] for rank in (0, 1)})
                         for forward_ct in (7, 8))
        # A_w: own work per layer, with the previous forward's LM head and sampling where the trace has them.
        self.assertEqual([rank["worker_cost_ms"] for rank in first["ranks"]], [0.063, 0.060])
        self.assertEqual([rank["worker_cost_ms"] for rank in second["ranks"]], [0.063, 0.063])
        for costs in (first, second):
            self.assertAlmostEqual(costs["moe_ms"], MOE_LAYERS * MOE_US / 1000)
            self.assertAlmostEqual(costs["transfer_ms"], MOE_LAYERS * (GATHER_US + COMBINE_US) / 1000)
            # Each rank is the straggler of one layer: it waits 20 us at the other's gather.
            self.assertEqual([rank["gather_wait_ms"] for rank in costs["ranks"]], [0.02, 0.02])
            self.assertEqual([rank["combine_wait_ms"] for rank in costs["ranks"]], [0, 0])
            self.assertAlmostEqual(costs["layer_barrier_ms"], 0.02)  # H6: Σ_layers max_w exceeds max_w Σ_layers
        self.assertEqual(second["ranks"][1]["kernel_group_ms"],
                         {"attention_projections": 0.022, "attention": 0.04, "moe_gather": 0.028,
                          "moe_compute": 0.04, "moe_combine": 0.012, "other": 0.001})

    def test_idle_gpu_before_a_forward_is_not_worker_cost(self):
        # A 1 s idle period after the previous forward's LM head and sampling (a host stall, an idle
        # engine under continuous tracing): the costs are those without it.
        idle_split = {rank: traces.split_iterations(kernels, [7, 8], self.kernel_classes, MOE_LAYERS)
                      for rank, kernels in window_kernels(idle_us=1e6).items()}
        for forward_ct in (7, 8):
            costs, idle_costs = (traces.iteration_costs({rank: split[rank][forward_ct] for rank in (0, 1)})
                                 for split in (self.split, idle_split))
            self.assertEqual([rank["worker_cost_ms"] for rank in idle_costs["ranks"]],
                             [rank["worker_cost_ms"] for rank in costs["ranks"]])
            self.assertAlmostEqual(idle_costs["layer_barrier_ms"], costs["layer_barrier_ms"])

    def test_reduce_traces(self):
        with tempfile.TemporaryDirectory() as directory:
            trace_dir = Path(directory) / "traces" / "I-c0-r5"
            trace_dir.mkdir(parents=True)
            for rank, kernels in window_kernels().items():
                write_trace(trace_dir / f"I-c0-r5-TP-{rank}-DP-{rank}-EP-{rank}.trace.json.gz", kernels)
            output_path = Path(directory) / traces.TRACE_COSTS_FILE
            window = {"record": "profile_window", "profile_id": "I-c0-r5", "trace_dir": str(trace_dir),
                      "first_forward_ct": 7, "last_forward_ct": 8}
            traces.reduce_traces([window], KERNEL_CLASSES_PATH, MOE_LAYERS, output_path, delete_traces=True)
            rows = traces.read_trace_costs(output_path)
            self.assertEqual(list(trace_dir.iterdir()), [])
        self.assertEqual(sorted(rows), [7, 8])
        self.assertEqual(rows[7]["profile_id"], "I-c0-r5")
        self.assertEqual([rank["worker_cost_ms"] for rank in rows[7]["ranks"]], [0.063, 0.060])

    def test_one_trace_per_replica_at_attention_tp(self):
        # (d, t, e) = (2, 4, 8): 8 traces, one per GPU; each replica's is its first TP rank's.
        with tempfile.TemporaryDirectory() as directory:
            for tp_rank in reversed(range(8)):
                (Path(directory) / f"w-TP-{tp_rank}-DP-{tp_rank // 4}-EP-{tp_rank}.trace.json.gz").touch()
            paths = traces.window_trace_paths(Path(directory))
        self.assertEqual({rank: path.name for rank, path in paths.items()},
                         {0: "w-TP-0-DP-0-EP-0.trace.json.gz", 1: "w-TP-4-DP-1-EP-4.trace.json.gz"})


# SGLang main at attention TP 2 (analysis/traces.py label_collectives): a layer's gather and combine run the same
# kernels; a forward adds the embedding's all-reduce and the LM head's all-gather.
AR = "sglang::all_reduce_1shot_push_kernel<__nv_bfloat16, 8>"
EMBEDDING_AR, LM_HEAD_AG = "sglang::all_reduce_1shot_push_kernel<__nv_bfloat16, 2>", "ncclDevKernel_AllGather_RING_LL"
RS, AG = "ncclDevKernel_ReduceScatter_sum_bf16_RING_LL", "ncclDevKernel_AllGather_RING_LL"
ATTENTION_PART = ["rmsnorm", "gemm_qkv", "BatchDecodeWithPagedKVCacheKernel", "gemm_o"]
MOE_PART = ["rmsnorm", "gemm_router", "sglang::moe::route_warp::route_warp_kernel", "fused_moe_kernel"]


def main_forward(n_layers: int, gather: list[str], combine: list[str], idle: bool = False) -> list[str]:
    """One forward's kernel names: embedding, layers, final norm, LM head, sampling (an idle rank: layers alone,
    no attention and no norm)."""
    if idle:
        return [*gather, "gemm_router", "fused_moe_kernel", *combine] * n_layers
    layer = [*ATTENTION_PART, *gather, "memcpy_triton_kernel", *MOE_PART, *combine, "memcpy_triton_kernel"]
    return ["embedding", EMBEDDING_AR, *layer * n_layers, "rmsnorm", "gemm_lm_head", LM_HEAD_AG, "argmax"]


class MainCollectivesTest(unittest.TestCase):
    def split(self, names: list[str], n_forwards: int) -> dict[int, list[dict]]:
        kernels = [kernel(name, 10 * index, 5) for index, name in enumerate(names)]
        return traces.split_iterations(kernels, list(range(n_forwards)), traces.load_kernel_classes(KERNEL_CLASSES_PATH),
                                       MOE_LAYERS)

    def assert_layers(self, forwards: dict[int, list[dict]], gather: list[str], combine: list[str]) -> None:
        for forward_kernels in forwards.values():
            collectives = [(kernel["group"], kernel["name"]) for kernel in forward_kernels
                           if kernel["group"] in (traces.GATHER, traces.COMBINE)]
            self.assertEqual(collectives, ([(traces.GATHER, name) for name in gather]
                                           + [(traces.COMBINE, name) for name in combine]) * MOE_LAYERS)
            layers, _ = traces.rank_layers(forward_kernels)
            self.assertEqual(len(layers), MOE_LAYERS)

    def test_sum_len_layers_and_the_forwards_own_collectives(self):
        forwards = self.split(main_forward(MOE_LAYERS, [AR], [AR]) * 3, 3)
        self.assert_layers(forwards, [AR], [AR])
        # The embedding's all-reduce and the LM head's all-gather count as other, in the forward after theirs.
        others = [kernel["name"] for kernel in forwards[1] if kernel["name"] in (EMBEDDING_AR, LM_HEAD_AG)]
        self.assertEqual(others, [LM_HEAD_AG, EMBEDDING_AR])
        self.assertTrue(all(kernel["group"] == traces.OTHER for kernel in forwards[1]
                            if kernel["name"] in (EMBEDDING_AR, LM_HEAD_AG)))

    def test_max_len_legs_of_two_kernels(self):
        self.assert_layers(self.split(main_forward(MOE_LAYERS, [RS, AG], [RS, AG]) * 2, 2), [RS, AG], [RS, AG])

    def test_idle_rank(self):
        self.assert_layers(self.split(main_forward(MOE_LAYERS, [AR], [AR], idle=True) * 2, 2), [AR], [AR])

    def test_v0_5_22_names_keep_their_groups(self):
        names = [*ATTENTION_PART, "ncclDevKernel_AllGather_RING_LL", *MOE_PART, "ncclDevKernel_Reduce_Sum_bf16",
                 "ncclDevKernel_Reduce_Sum_bf16"] * MOE_LAYERS
        kernel_classes = traces.load_kernel_classes(KERNEL_CLASSES_PATH)
        by_name = [{**kernel(name, 0, 1), "group": traces.kernel_group(name, kernel_classes)} for name in names]
        self.assertEqual([kernel["group"] for kernel in traces.label_collectives(by_name)],
                         [kernel["group"] for kernel in by_name])


# A hybrid model's layers (Qwen3.5-35B-A3B), SGLang's kernel names at native.yaml's commit (from its source; the shared
# expert's gate from the census of E2's qwen35_smoke, 2026-12-17): linear attention on a chunk and on decodes, full attention, and the MoE phase with its shared expert.
LINEAR_PREFILL_PART = ["rmsnorm", "gemm_in_proj", "fused_qkv_split_gdn_prefill_kernel", "_causal_conv1d_fwd_kernel",
                       "gdn_prefill_qkv_prepare_kernel", "l2norm_fwd_kernel", "fused_gdn_gating_kernel",
                       "chunk_local_cumsum_scalar_kernel", "chunk_gated_delta_rule_fwd_kkt_solve_kernel",
                       "recompute_w_u_fwd_kernel", "chunk_gated_delta_rule_fwd_kernel_h_blockdim64", "chunk_fwd_kernel_o",
                       "_gdn_track_ssm_kernel", "_gdn_track_conv_window_kernel", "_layer_norm_fwd_1pass_kernel",
                       "gemm_out_proj"]
LINEAR_DECODE_PART = ["rmsnorm", "gemm_in_proj", "_fused_qkvzba_causal_conv1d_update_contiguous_kernel",
                      "fused_recurrent_gated_delta_rule_packed_decode_kernel", "layer_norm_gated_fwd_kernel",
                      "gemm_out_proj"]
FULL_PART = ["rmsnorm", "gemm_qkv", "_fused_qk_gemma_rmsnorm_gate_kernel", "BatchPrefillWithPagedKVCacheKernel",
             "_fused_sigmoid_mul_kernel", "gemm_o"]
SHARED_EXPERT_PART = ["gemm_gate_up", "act_and_mul_kernel", "gemm_down", "gemm_gate",
                      "_fused_gate_sigmoid_mul_add_kernel"]


class HybridLayersTest(unittest.TestCase):
    def test_every_layers_collectives_are_found(self):
        kernel_classes = traces.load_kernel_classes(KERNEL_CLASSES_PATH)
        # [AR]: SUM_LEN; [RS, AG]: MAX_LEN at attention TP > 1. The chunk's layers differ from the decodes'.
        for linear_part in (LINEAR_PREFILL_PART, LINEAR_DECODE_PART):
            for collective in ([AR], [RS, AG]):
                layers = [[*part, *collective, *MOE_PART, *SHARED_EXPERT_PART, *collective] * count
                          for part, count in ((linear_part, 3), (FULL_PART, 1))]
                forward = ["embedding", EMBEDDING_AR, *layers[0], *layers[1], "rmsnorm", "gemm_lm_head", LM_HEAD_AG, "argmax"]
                kernels = [kernel(name, 10 * index, 5) for index, name in enumerate(forward * 2)]
                for forward_kernels in traces.split_iterations(kernels, [0, 1], kernel_classes, 4).values():
                    layer_costs, group_ms = traces.rank_layers(forward_kernels)
                    self.assertEqual(len(layer_costs), 4)
                    moe_kernels = len(MOE_PART) + len(SHARED_EXPERT_PART)
                    self.assertEqual([layer[traces.COMBINE][0] - layer[traces.GATHER][1] for layer in layer_costs],
                                     [10 * moe_kernels + 5] * 4)
                    # A layer's own work: its attention, linear or full; layer 0's also the embedding and what precedes it.
                    self.assertEqual([layer["own_us"] for layer in layer_costs[1:]],
                                     [10 * len(linear_part)] * 2 + [10 * len(FULL_PART)])
                    self.assertAlmostEqual(group_ms[traces.ATTENTION], 5 / 1000 * (
                        3 * (len(linear_part) - 3) + len(FULL_PART) - 3))   # all but the norm and the two projections

    def test_the_schedulers_kernels_mark_nothing(self):
        # SGLang's scheduler writes the next batch's token positions beside the forward, anywhere in a layer: the split
        # is the same as without it, also between the experts and the combine, where the shared expert runs.
        kernel_classes = traces.load_kernel_classes(KERNEL_CLASSES_PATH)
        for collective in ([AR], [RS, AG]):
            layers = [[*part, *collective, *MOE_PART, *SHARED_EXPERT_PART, *collective]
                      for part in (LINEAR_PREFILL_PART, LINEAR_DECODE_PART, LINEAR_DECODE_PART, FULL_PART)]
            names = ["embedding", *sum(layers, []), "rmsnorm", "gemm_lm_head", LM_HEAD_AG, "argmax"] * 2
            for position in range(len(names) + 1):
                kernels = [kernel(name, 10 * index, 5) for index, name in enumerate(
                    [*names[:position], "write_req_to_token_pool_triton", *names[position:]])]
                for forward_kernels in traces.split_iterations(kernels, [0, 1], kernel_classes, 4).values():
                    collectives = [kernel["name"] for kernel in forward_kernels
                                   if kernel["group"] in (traces.GATHER, traces.COMBINE)]
                    self.assertEqual(collectives, collective * 2 * 4, position)


# One layer of SGLang main at attention TP 2, with the node's census names (2026-12-09): name, ms-free duration in us. The
# gate's GEMM runs as two kernels, torch's glue and the gathered rows' copy and norm sit around it, and the simulated
# routing writes over the router's before the experts sort their rows.
OWN_PART = [("rmsnorm", 1), ("ampere_s16816gemm_bf16_128x64_ldg8_stages_64x4_tn", 7), ("BatchDecodeWithPagedKVCacheKernel", 20),
            ("ampere_s16816gemm_bf16_64x64_ldg8_stages_64x6_tn", 5), ("cublasLt::splitKreduce_kernel<...>", 1),
            ("fused_allreduce_push_rms_norm<bf16, 2>", 2)]
ROUTER_PART = [("ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_stages_64x3_tn", 6), ("cublasLt::splitKreduce_kernel<...>", 2),
               ("at::native::vectorized_elementwise_kernel<...>", 1), ("sglang::moe::route_warp::route_warp_kernel", 4)]
BEFORE_GATE = [("memcpy_triton_kernel", 3), ("rmsnorm", 2)]
SIMULATED_ROUTING = [("_simulate_balanced_routing_kernel", 1)]
EXPERTS_PART = [("count_and_sort_expert_tokens_kernel", 2), ("moe_align_block_size_kernel", 1), ("fused_moe_kernel", 30),
                ("act_and_mul_kernel", 3), ("fused_moe_kernel", 25), ("_moe_sum_reduce_kernel", 2)]
GAP_US = 0.5   # between any two kernels


def span_us(part: list[tuple[str, int]]) -> float:
    return sum(duration for _, duration in part) + GAP_US * (len(part) - 1)


class RouterTest(unittest.TestCase):
    def costs(self, parts: list[tuple[str, int]]) -> dict:
        """iteration_costs' one rank over one forward of MOE_LAYERS layers of these kernels."""
        kernels, t = [], 0.0
        for name, duration in parts * MOE_LAYERS:
            kernels.append(kernel(name, t, duration))
            t += duration + GAP_US
        split = traces.split_iterations(kernels, [0], traces.load_kernel_classes(KERNEL_CLASSES_PATH), MOE_LAYERS)
        return traces.iteration_costs({0: split[0]})["ranks"][0]

    def test_the_router_and_the_experts(self):
        moe_part = BEFORE_GATE + ROUTER_PART + SIMULATED_ROUTING + EXPERTS_PART
        costs = self.costs(OWN_PART + [(AR, 4)] + moe_part + [(AR, 4)])
        self.assertAlmostEqual(costs["router_ms"], MOE_LAYERS * span_us(ROUTER_PART) / 1000)
        self.assertAlmostEqual(costs["experts_ms"], MOE_LAYERS * (span_us(EXPERTS_PART) + GAP_US) / 1000)
        self.assertAlmostEqual(costs["moe_ms"], MOE_LAYERS * (span_us(moe_part) + 2 * GAP_US) / 1000)
        self.assertAlmostEqual(costs["simulated_routing_ms"], MOE_LAYERS * span_us(SIMULATED_ROUTING) / 1000)
        # The router runs after the gather: none of it is in the pre-barrier latency.
        self.assertEqual(costs["pre_barrier_router_ms"], 0)

    def test_a_router_before_the_gather_is_seen(self):
        costs = self.costs(OWN_PART + ROUTER_PART + SIMULATED_ROUTING + [(AR, 4)] + EXPERTS_PART + [(AR, 4)])
        # The attention's output projection, before the norm, is not the gate's.
        self.assertAlmostEqual(costs["pre_barrier_router_ms"], MOE_LAYERS * span_us(ROUTER_PART) / 1000)
        self.assertIsNone(costs["router_ms"])
        self.assertGreater(costs["worker_cost_ms"], costs["pre_barrier_router_ms"])

    def test_the_schedulers_kernels_mark_nothing(self):
        # SGLang's scheduler writes the next batch's token positions beside the forward: between the experts and the
        # combine (two windows of the A100 pod, 2026-10-22), or inside the router.
        write = [("write_req_to_token_pool_triton", 3)]
        moe_part = BEFORE_GATE + ROUTER_PART + SIMULATED_ROUTING + EXPERTS_PART
        costs = self.costs(OWN_PART + [(AR, 4)] + moe_part + write + [(AR, 4)])
        self.assertAlmostEqual(costs["router_ms"], MOE_LAYERS * span_us(ROUTER_PART) / 1000)
        split = ROUTER_PART[:2] + write + ROUTER_PART[2:]
        costs = self.costs(OWN_PART + [(AR, 4)] + BEFORE_GATE + split + EXPERTS_PART + [(AR, 4)])
        self.assertAlmostEqual(costs["router_ms"], MOE_LAYERS * span_us(split) / 1000)

    def test_unknown_names_give_no_split(self):
        for part in ([("new_router_kernel", 4)], [("sglang::moe::route_warp::route_warp_kernel", 4)]):   # no gate either
            costs = self.costs(OWN_PART + [(AR, 4)] + part + EXPERTS_PART + [(AR, 4)])
            self.assertIsNone(costs["router_ms"])
            self.assertGreater(costs["experts_ms"], 0)


class KernelCensusTest(unittest.TestCase):
    def test_collectives_and_frequent_unmatched_kernels(self):
        from analysis import kernel_census
        with tempfile.TemporaryDirectory() as directory:
            window = Path(directory) / "engine-1" / "traces" / "window"
            window.mkdir(parents=True)
            per_layer = [kernel("ncclDevKernel_AllReduce_Sum_bf16_RING_LL", 0, 1), kernel("nvjet_gemm_qkv", 1, 1),
                         kernel("fused_allreduce_push_rms_norm<bf16, 2>", 2, 1), kernel("fused_moe_kernel", 3, 1)]
            write_trace(window / "w-TP-1-DP-0-EP-1.trace.json.gz", per_layer)
            write_trace(window / "w-TP-0-DP-0-EP-0.trace.json.gz", per_layer * 300 + [kernel("argmax", 4, 1)])
            trace_path = kernel_census.first_trace(Path(directory))
            self.assertEqual(trace_path.name, "w-TP-0-DP-0-EP-0.trace.json.gz")
            rows = kernel_census.census(trace_path, KERNEL_CLASSES_PATH, min_count=200)
            self.assertEqual(rows, [(300, "-", "fused_allreduce_push_rms_norm<bf16, 2>"),   # a tie: by name
                                    (300, "moe_gather", "ncclDevKernel_AllReduce_Sum_bf16_RING_LL"),
                                    (300, "-", "nvjet_gemm_qkv")])


if __name__ == "__main__":
    unittest.main()
