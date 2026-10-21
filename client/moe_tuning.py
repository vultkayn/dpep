"""PF3's search space (PLAN §9, D7): the platform's grid of fused-MoE Triton configs, without the configs
whose tiles cannot fit the GPU's shared memory, as the JSON list SGLang's tuning script reads with
--search-space-file (benchmark/kernels/fused_moe_triton/tuning_fused_moe_triton.py:422-432). The script
compiles every config it is given and drops at launch those that overflow, so each of them costs a full
compile (~1-3 s on the A100 bring-up) for nothing.

Run on the pod, with a GPU, before the tuning (pod/hardware_checks.sh):
    python -m client.moe_tuning <configs_dir> <platform_name> <output_json>
"""
import argparse
import itertools
import json
from pathlib import Path

import yaml


def pipeline_buffer_bytes(config: dict[str, int]) -> int:
    """The shared memory of the fused MoE kernel's A and B tiles under Triton 3.8: num_stages - 1 buffers of
    each, bf16. Equal to the compiled kernel's `shared` on all 746 kernels of the A100 bring-up's tuning
    (num_stages 2, 2026-10-21); a lower bound wherever the epilogue needs more."""
    a_tile = config["BLOCK_SIZE_M"] * config["BLOCK_SIZE_K"]
    b_tile = config["BLOCK_SIZE_K"] * config["BLOCK_SIZE_N"]
    return (config["num_stages"] - 1) * (a_tile + b_tile) * 2   # bf16


def search_space(grid: dict[str, list[int]], max_shared_bytes: int) -> list[dict[str, int]]:
    """Every config of grid (a Triton parameter: its values) whose tiles fit max_shared_bytes, the GPU's
    shared memory per block. Since pipeline_buffer_bytes is a lower bound, only configs that cannot launch
    are dropped."""
    configs = [dict(zip(grid, values)) for values in itertools.product(*grid.values())]
    return [config for config in configs if pipeline_buffer_bytes(config) <= max_shared_bytes]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("configs_dir", type=Path)
    parser.add_argument("platform_name")
    parser.add_argument("output_json", type=Path)
    arguments = parser.parse_args()
    import triton   # the pod's: the GPU's limit, as Triton checks it at launch
    max_shared_bytes = triton.runtime.driver.active.utils.get_device_properties(0)["max_shared_mem"]
    platform_path = arguments.configs_dir / f"platform_{arguments.platform_name}.yaml"
    grid = yaml.safe_load(platform_path.read_text())["moe_tuning_search_space"]
    configs = search_space(grid, max_shared_bytes)
    arguments.output_json.write_text(json.dumps(configs))
    print(f"PF3: {len(configs)} of {len(list(itertools.product(*grid.values())))} configs fit "
          f"{max_shared_bytes} bytes of shared memory")
