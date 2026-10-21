#!/usr/bin/env bash
# PF1-PF3 of PLAN §9 and the MoE staircase scan (§6.5, D16), into a run directory. client/run_stages.py's
# hardware_checks step runs it, then checks PF1 and fits PF2's link laws (client/preflight.py).
#     bash pod/hardware_checks.sh <configs_dir> <platform_name> <run_dir>
set -euo pipefail
CONFIGS=$1
PLATFORM=$2
RUN_DIR=$3
REPOSITORY=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=pod/config.sh
source "$REPOSITORY/pod/config.sh"
PYTHON=$(config pod python)
MODEL=$(config engine model_path)
MOE_CONFIG_DIR=$(config "platform_$PLATFORM" moe_config_dir)
NCCL_TESTS_DIR=$(config pod nccl_tests_dir)   # built into the image (pod/Dockerfile)
# engine.yaml's server_flags with the platform's overriding them, as client/run_stages.py merges them.
read -r TP_SIZE EP_SIZE < <(python3 -c 'import sys, yaml
engine, platform = (yaml.safe_load(open(path)) for path in sys.argv[1:])
flags = {**engine["server_flags"], **platform["server_flags"]}
print(flags["tp_size"], flags["ep_size"])' "$CONFIGS/engine.yaml" "$CONFIGS/platform_$PLATFORM.yaml")

# PF1: the GPUs and their links.
nvidia-smi --query-gpu=name --format=csv,noheader > "$RUN_DIR/pf1_gpu_names.txt"
nvidia-smi topo -m > "$RUN_DIR/pf1_topology.txt"
nvidia-smi topo -p2p r > "$RUN_DIR/pf1_p2p_read.txt"
nvidia-smi --query-gpu=index,pci.bus_id,pcie.link.gen.current,pcie.link.width.current,power.limit,driver_version,compute_cap \
    --format=csv > "$RUN_DIR/pf1_gpus.csv"
lscpu > "$RUN_DIR/pf1_lscpu.txt"

# PF2: the collectives over every GPU, with the NCCL torch loads, not the image's system one.
NCCL_LIB=$("$PYTHON" -c 'import nvidia.nccl; print(nvidia.nccl.__path__[0])')/lib
TORCH_NCCL=$("$PYTHON" -c 'import torch; print(".".join(map(str, torch.cuda.nccl.version())))')
read -r MIN_BYTES MAX_BYTES FACTOR < <("$PYTHON" -c 'import sys, yaml, transformers
preflight, engine = (yaml.safe_load(open(path)) for path in sys.argv[1:])
tokens = preflight["link_law_tokens"]
bytes_per_token = transformers.AutoConfig.from_pretrained(engine["model_path"]).hidden_size * 2   # bf16
print(tokens[0] * bytes_per_token, tokens[-1] * bytes_per_token, tokens[1] // tokens[0])' \
    "$CONFIGS/preflight.yaml" "$CONFIGS/engine.yaml")
mkdir -p "$RUN_DIR/pf2_nccl_tests"
for COLLECTIVE in $(config preflight link_law_collectives); do
    OUTPUT=$RUN_DIR/pf2_nccl_tests/$COLLECTIVE.txt
    LD_LIBRARY_PATH=$NCCL_LIB NCCL_DEBUG=VERSION "$NCCL_TESTS_DIR/${COLLECTIVE}_perf" \
        -g "$(config "platform_$PLATFORM" gpu_count)" -d bfloat16 -b "$MIN_BYTES" -e "$MAX_BYTES" -f "$FACTOR" > "$OUTPUT"
    grep -q "NCCL version $TORCH_NCCL" "$OUTPUT" || { echo "PF2: $COLLECTIVE did not run NCCL $TORCH_NCCL"; exit 1; }
done

# PF3: the fused MoE's tuned config, once per GPU and EP size, kept on the volume (D7), under the name and
# directory the engine looks it up by (fused_moe_triton_config.py:35-103).
read -r CONFIG_NAME TRITON_DIR < <("$PYTHON" -c 'import sys, transformers, triton
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_config import get_config_file_name
model = transformers.AutoConfig.from_pretrained(sys.argv[1])
print(get_config_file_name(model.num_experts // int(sys.argv[2]), model.moe_intermediate_size, None),
      "triton_" + triton.__version__.replace(".", "_"))' "$MODEL" "$EP_SIZE")
mkdir -p "$MOE_CONFIG_DIR/configs/$TRITON_DIR"
if [ ! -f "$MOE_CONFIG_DIR/configs/$TRITON_DIR/$CONFIG_NAME" ]; then
    TUNING_DIR=$(mktemp -d)
    # The platform's grid, less the configs that cannot fit the GPU's shared memory (client/moe_tuning.py).
    (cd "$REPOSITORY" && "$PYTHON" -m client.moe_tuning "$CONFIGS" "$PLATFORM" "$TUNING_DIR/search_space.json")
    cp "$TUNING_DIR/search_space.json" "$RUN_DIR/pf3_search_space.json"
    # shellcheck disable=SC2046
    (cd "$TUNING_DIR" && "$PYTHON" "$(config pod tuning_script)" --model "$MODEL" --tp-size "$TP_SIZE" \
        --ep-size "$EP_SIZE" --tune --batch-sizes $(config "platform_$PLATFORM" moe_tuning_batch_sizes) \
        --search-space-file search_space.json) > "$RUN_DIR/pf3_tuning.log" 2>&1
    mv "$TUNING_DIR/$CONFIG_NAME" "$MOE_CONFIG_DIR/configs/$TRITON_DIR/"
fi
cp "$MOE_CONFIG_DIR/configs/$TRITON_DIR/$CONFIG_NAME" "$RUN_DIR/"   # the config the engine will load

# The MoE staircase scan, one GPU, with that config.
(cd "$REPOSITORY" && CUDA_VISIBLE_DEVICES=0 SGLANG_MOE_CONFIG_DIR="$MOE_CONFIG_DIR" \
    "$PYTHON" -m client.moe_scan "$CONFIGS" "$PLATFORM" "$RUN_DIR/moe_scan.csv")
