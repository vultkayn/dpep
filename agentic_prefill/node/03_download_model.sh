#!/usr/bin/env bash
# Step 3 on the node: a model's weights downloaded by the host, from the given Hugging Face endpoint, into the host's
# hub (IV_HF_HUB, the container's hub through 02_start_container.sh's mount), once, resumable; then a check inside
# the container that every shard of the index resolves offline. Default model: agentic_prefill/e2/e2.yaml's (~61 GB
# for Qwen3-Coder-30B-A3B-Instruct, ~10-20 min at typical datacenter bandwidth; estimate). Needs huggingface_hub's CLI
# on the host (hf, huggingface-cli or uvx); a gated model needs the host's login (hf auth login) or HF_TOKEN.
#     bash agentic_prefill/node/03_download_model.sh <hf endpoint> [<hugging face repo id>]
#     bash agentic_prefill/node/03_download_model.sh https://huggingface.co        # the default endpoint
set -euo pipefail
source "$(dirname "$0")/env.sh"
if [ $# -lt 1 ]; then
    echo "usage: bash agentic_prefill/node/03_download_model.sh <hf endpoint, e.g. https://huggingface.co> [<repo id>]" >&2
    exit 1
fi
ENDPOINT=${1%/}
MODEL=${2:-$(sed -n 's/^model_path: *\([^ #]*\).*/\1/p' "$IV_REPO/agentic_prefill/e2/e2.yaml")}
if command -v hf > /dev/null; then HF=(hf)
elif command -v huggingface-cli > /dev/null; then HF=(huggingface-cli)
elif command -v uvx > /dev/null; then HF=(uvx --from huggingface_hub hf)
else
    echo "no Hugging Face CLI on the host: pip install -U huggingface_hub (or uv tool install huggingface_hub)" >&2
    exit 1
fi
mkdir -p "$IV_HF_HUB"
echo "== $MODEL from $ENDPOINT -> $IV_HF_HUB ($(df -h --output=avail "$IV_HF_HUB" | tail -1 | tr -d ' ') free)"
# The endpoint serves the host's download only: the container never downloads (HF_HUB_OFFLINE=1). Xet off: the files
# come through the endpoint itself, not from Xet's storage, which a mirror may not proxy.
for ATTEMPT in 1 2 3 4 5; do   # hf download resumes partial files
    HF_ENDPOINT=$ENDPOINT HF_HUB_OFFLINE=0 HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0 \
        "${HF[@]}" download "$MODEL" --cache-dir "$IV_HF_HUB" && break
    [ "$ATTEMPT" -lt 5 ] || { echo "FAILED: ${HF[*]} download $MODEL from $ENDPOINT, 5 attempts" >&2; exit 1; }
    echo "attempt $ATTEMPT failed, retrying in 30 s" >&2
    sleep 30
done
if ! container_running; then
    echo "downloaded; the offline check runs in the container: bash agentic_prefill/node/02_start_container.sh," \
         "then this script again (the download is then a no-op)"
    exit 1
fi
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
