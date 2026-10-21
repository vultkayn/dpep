"""The MoE staircase scan (PLAN §6.5, D16): one rank's expert compute over Σ, the iteration's gathered
tokens, on one GPU, after PF3's tuning and before any engine load. Its CSV gives fit.py the MoE law
(the staircase width, the intercept and both slopes); the cells' MoE phases check it. Line numbers are
SGLang v0.5.22's.

Run on the pod with one visible GPU (pod/hardware_checks.sh):
    python -m client.moe_scan <configs_dir> <platform_name> <output_csv>
"""
import argparse
import csv
import statistics
from pathlib import Path

import torch
import transformers
import yaml
from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_experts
from sglang.srt.layers.moe.topk import StandardTopKOutput, _simulate_balanced_routing
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler


def time_expert_compute_ms(iteration_tokens: int, model_config: transformers.PretrainedConfig, ep_size: int,
                           moe_layers: int, repeats: int) -> float:
    """Median time of one rank's MoE expert compute in one iteration, all moe_layers layers, over
    iteration_tokens gathered tokens, in ms.

    The call is the triton runner's, fused_experts (moe_runner/triton.py:225-262), which finds the
    tuned config in SGLANG_MOE_CONFIG_DIR, over EP rank 0's experts, with random weights. The top-k ids
    are SGLang's round-robin over the gathered rows, one shard (topk.py:492-575, as
    SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS=1 makes them), and the other ranks' experts are dropped as
    -1, as the standard dispatcher does under --moe-a2a-backend none (token_dispatcher/standard.py:
    184-230). One layer is captured in a CUDA graph, its replay timed `repeats` times; the layers being
    identical, the median is multiplied by moe_layers.
    """
    num_experts, top_k = model_config.num_experts, model_config.num_experts_per_tok
    local_experts = num_experts // ep_size
    hidden_size, intermediate_size = model_config.hidden_size, model_config.moe_intermediate_size
    hidden_states = torch.randn(iteration_tokens, hidden_size, dtype=torch.bfloat16, device="cuda")
    w13 = torch.randn(local_experts, 2 * intermediate_size, hidden_size, dtype=torch.bfloat16, device="cuda")
    w2 = torch.randn(local_experts, hidden_size, intermediate_size, dtype=torch.bfloat16, device="cuda")
    topk_ids = torch.empty(iteration_tokens, top_k, dtype=torch.int32, device="cuda")
    topk_weights = torch.empty(iteration_tokens, top_k, dtype=torch.float32, device="cuda")
    _simulate_balanced_routing(topk_ids, topk_weights, num_experts, random=False, num_ranks=ep_size, layer_id=0)
    local_expert_ids = torch.full((num_experts,), -1, dtype=torch.int32, device="cuda")
    local_expert_ids[:local_experts] = torch.arange(local_experts, dtype=torch.int32, device="cuda")
    topk_output = StandardTopKOutput(topk_weights, local_expert_ids[topk_ids], None)
    runner_config = MoeRunnerConfig(num_experts=num_experts, num_local_experts=local_experts, top_k=top_k)

    fused_experts(hidden_states, w13, w2, topk_output, runner_config)   # compiles this shape's kernels
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused_experts(hidden_states, w13, w2, topk_output, runner_config)
    layer_ms = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        layer_ms.append(start.elapsed_time(end))
    return statistics.median(layer_ms) * moe_layers


def run_moe_scan(engine_config: dict, platform_config: dict, preflight_config: dict, output_path: Path) -> None:
    """time_expert_compute_ms at every Σ of preflight.yaml's moe_scan iteration_tokens_range, with the
    platform's EP size (engine.yaml's server_flags, the platform's overriding them). Writes output_path,
    a CSV of iteration_tokens, expert_compute_ms (analysis/fit.py fit_moe_scan)."""
    server_flags = {**engine_config["server_flags"], **platform_config["server_flags"]}
    # The fused MoE reads the deployment from the global server arguments, as the tuning script sets them.
    set_global_server_args_for_scheduler(ServerArgs(model_path=engine_config["model_path"],
                                                    tp_size=server_flags["tp_size"], ep_size=server_flags["ep_size"]))
    model_config = transformers.AutoConfig.from_pretrained(engine_config["model_path"])
    scan = preflight_config["moe_scan"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as scan_file:
        writer = csv.writer(scan_file)
        writer.writerow(["iteration_tokens", "expert_compute_ms"])
        for iteration_tokens in range(*scan["iteration_tokens_range"]):
            writer.writerow([iteration_tokens, time_expert_compute_ms(
                iteration_tokens, model_config, server_flags["ep_size"], engine_config["moe_layers"], scan["repeats"])])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("configs_dir", type=Path)
    parser.add_argument("platform_name")
    parser.add_argument("output_csv", type=Path)
    arguments = parser.parse_args()
    read_config = lambda name: yaml.safe_load((arguments.configs_dir / f"{name}.yaml").read_text())
    run_moe_scan(read_config("engine"), read_config(f"platform_{arguments.platform_name}"),
                 read_config("preflight"), arguments.output_csv)
