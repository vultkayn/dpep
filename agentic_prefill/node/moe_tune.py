"""The fused MoE's tuned Triton config for a model on the node (PF3 of PLAN §9, D7), once per model and EP size:
pod/hardware_checks.sh's PF3 with node.yaml's grid and batch sizes. In SGLang's Python: in the container
(node/04_tune_moe.sh), or in the native environment without Docker (native/04_tune_moe.sh, which passes the options
for its own paths):
    python -m agentic_prefill.node.moe_tune <model_path> <output_dir> [--moe-config-dir <dir>] [--tuning-script <path>]
        [--ep-size <n>]
Skips the tuning if the config exists in the MoE config directory (node.yaml moe_config_dir, or --moe-config-dir);
otherwise tunes on every GPU (the script spreads the batch sizes over them with ray) and installs the file under the
name and directory SGLang looks it up by (fused_moe_triton_config.py). Writes the search space, the tuning log and a copy of the config to output_dir.
"""
import argparse
import itertools
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

from client.moe_tuning import search_space

NODE_CONFIG = Path(__file__).resolve().parent / "node.yaml"


def config_location(model_path: str, ep_size: int, moe_config_dir: Path) -> tuple[str, Path]:
    """The tuned config's file name for the model at EP ep_size on this GPU, and the directory SGLang reads it
    from: <moe_config_dir>/configs/triton_<version>/."""
    import transformers
    import triton
    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_config import get_config_file_name
    model = transformers.AutoConfig.from_pretrained(model_path).get_text_config()   # a multimodal model's text model
    name = get_config_file_name(model.num_experts // ep_size, model.moe_intermediate_size, None)
    return name, moe_config_dir / "configs" / ("triton_" + triton.__version__.replace(".", "_"))


def main(model_path: str, output_dir: Path, moe_config_dir: Path, tuning_script: Path, ep_size: int | None = None) -> None:
    """Tune (or find) the config. moe_config_dir: where SGLang reads tuned configs (SGLANG_MOE_CONFIG_DIR);
    tuning_script: SGLang's benchmark/kernels/fused_moe_triton/tuning_fused_moe_triton.py, of the SGLang that runs; ep_size: in
    place of node.yaml's ep_size and tp_size (the experts per GPU change, not their width)."""
    tuning = yaml.safe_load(NODE_CONFIG.read_text())["moe_tuning"]
    if ep_size is not None:
        tuning |= {"ep_size": ep_size, "tp_size": ep_size}
    name, config_dir = config_location(model_path, tuning["ep_size"], moe_config_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if (config_dir / name).exists():
        print(f"tuned config present, nothing to do: {config_dir / name}")
        shutil.copy(config_dir / name, output_dir)
        return
    import triton
    max_shared_bytes = triton.runtime.driver.active.utils.get_device_properties(0)["max_shared_mem"]
    configs = search_space(tuning["search_space"], max_shared_bytes)
    grid_size = len(list(itertools.product(*tuning["search_space"].values())))
    print(f"{len(configs)} of {grid_size} configs fit {max_shared_bytes} bytes of shared memory; "
          f"{len(tuning['batch_sizes'])} batch sizes; tuning {name}")
    (output_dir / "search_space.json").write_text(json.dumps(configs))
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as tuning_dir:
        shutil.copy(output_dir / "search_space.json", tuning_dir)
        with (output_dir / "tuning.log").open("w") as log:
            subprocess.run([sys.executable, str(tuning_script), "--model", model_path,
                            "--tp-size", str(tuning["tp_size"]), "--ep-size", str(tuning["ep_size"]), "--tune",
                            "--batch-sizes", *map(str, tuning["batch_sizes"]),
                            "--search-space-file", "search_space.json"],
                           cwd=tuning_dir, stdout=log, stderr=subprocess.STDOUT, check=True)
        config_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(Path(tuning_dir) / name, config_dir / name)
    shutil.copy(config_dir / name, output_dir)
    print(f"tuned in {(time.monotonic() - started) / 60:.1f} min: {config_dir / name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model_path")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--moe-config-dir", type=Path, help="in place of node.yaml moe_config_dir (a container path)")
    parser.add_argument("--tuning-script", type=Path, help="in place of node.yaml moe_tuning.tuning_script (the image's)")
    parser.add_argument("--ep-size", type=int, help="in place of node.yaml moe_tuning.ep_size and tp_size")
    arguments = parser.parse_args()
    node = yaml.safe_load(NODE_CONFIG.read_text())
    main(arguments.model_path, arguments.output_dir, arguments.moe_config_dir or Path(node["moe_config_dir"]),
         arguments.tuning_script or Path(node["moe_tuning"]["tuning_script"]), arguments.ep_size)
