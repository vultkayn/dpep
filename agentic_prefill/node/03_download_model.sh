#!/usr/bin/env bash
# Step 3 on the node: a model's weights into $IV_DATA/hf (the container's HF_HOME), once, resumable; then a check
# that every shard of the index resolves offline. Default: the model of agentic_prefill/e2/e2.yaml (~61 GB for
# Qwen3-30B-A3B-Instruct-2507, ~10-20 min at typical datacenter bandwidth; estimate). Set HF_TOKEN on the host
# before 02_start_container.sh for a gated model.
#     bash agentic_prefill/node/03_download_model.sh [<hugging face repo id>]
set -euo pipefail
source "$(dirname "$0")/env.sh"
MODEL=${1:-$(sed -n 's/^model_path: *\([^ #]*\).*/\1/p' "$IV_REPO/agentic_prefill/e2/e2.yaml")}
container_running || { echo "container $IV_CONTAINER not running: bash agentic_prefill/node/02_start_container.sh"; exit 1; }
echo "== $MODEL -> $IV_DATA/hf"
for ATTEMPT in 1 2 3 4 5; do   # hf download resumes partial files
    in_container "HF_HUB_OFFLINE=0 HF_HUB_ENABLE_HF_TRANSFER=0 hf download $MODEL" && break
    echo "attempt $ATTEMPT failed, retrying in 30 s" >&2
    sleep 30
done
in_container "python - $MODEL" <<'PY'
import json, os, sys
from huggingface_hub import snapshot_download
path = snapshot_download(sys.argv[1], local_files_only=True)
index = os.path.join(path, "model.safetensors.index.json")
shards = set(json.load(open(index))["weight_map"].values()) if os.path.exists(index) else set()
missing = [shard for shard in shards if not os.path.exists(os.path.join(path, shard))]
size_gb = sum(os.path.getsize(os.path.join(path, shard)) for shard in shards if shard not in missing) / 1e9
print(f"{sys.argv[1]}: {len(shards) - len(missing)}/{len(shards)} shards, {size_gb:.1f} GB at {path}")
sys.exit(1 if missing or not shards else 0)
PY
