#!/usr/bin/env bash
# Step 3 without Docker (agentic_prefill/README.md, "Node without Docker"): a model's weights downloaded from the
# given Hugging Face endpoint into IV_HF_HUB (shared with node/'s Docker layout: weights it downloaded are not fetched
# again), once, resumable; then a check that every shard of the index resolves offline, as the engines read them.
# Default model: agentic_prefill/e2/e2.yaml's (~61 GB for Qwen3-Coder-30B-A3B-Instruct, ~10-20 min at typical
# datacenter bandwidth; estimate). Runs beside step 1: it takes the venv's hf if installed, else the host's (hf,
# huggingface-cli or uvx). A gated model needs a login (hf auth login) or HF_TOKEN.
#     bash agentic_prefill/native/03_download_model.sh <hf endpoint> [<hugging face repo id>]
#     bash agentic_prefill/native/03_download_model.sh https://huggingface.co        # the default endpoint
set -euo pipefail
source "$(dirname "$0")/env.sh"
if [ $# -lt 1 ]; then
    echo "usage: bash agentic_prefill/native/03_download_model.sh <hf endpoint, e.g. https://huggingface.co> [<repo id>]" >&2
    exit 1
fi
ENDPOINT=${1%/}
MODEL=${2:-$(sed -n 's/^model_path: *\([^ #]*\).*/\1/p' "$IV_REPO/agentic_prefill/e2/e2.yaml")}
if [ -x "$IV_VENV/bin/hf" ]; then HF=("$IV_VENV/bin/hf")
elif command -v hf > /dev/null; then HF=(hf)
elif command -v huggingface-cli > /dev/null; then HF=(huggingface-cli)
elif command -v uvx > /dev/null; then HF=(uvx --from huggingface_hub hf)
else
    echo "no Hugging Face CLI: run step 1 first (the venv has one), or pip install -U huggingface_hub" >&2
    exit 1
fi
mkdir -p "$IV_HF_HUB"
echo "== $MODEL from $ENDPOINT -> $IV_HF_HUB ($(df -h --output=avail "$IV_HF_HUB" | tail -1 | tr -d ' ') free)"
# The endpoint serves this download only: the engines never download (HF_HUB_OFFLINE=1). Xet off: the files come
# through the endpoint itself, not from Xet's storage, which a mirror may not proxy.
for ATTEMPT in 1 2 3 4 5; do   # hf download resumes partial files
    HF_ENDPOINT=$ENDPOINT HF_HUB_OFFLINE=0 HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0 \
        "${HF[@]}" download "$MODEL" --cache-dir "$IV_HF_HUB" && break
    [ "$ATTEMPT" -lt 5 ] || { echo "FAILED: ${HF[*]} download $MODEL from $ENDPOINT, 5 attempts" >&2; exit 1; }
    echo "attempt $ATTEMPT failed, retrying in 30 s" >&2
    sleep 30
done
if [ ! -x "$IV_PYTHON" ]; then
    echo "downloaded; the offline check needs SGLang's Python: step 1, then this script again (the download is a no-op)"
    exit 1
fi
activate_runtime
python - "$MODEL" <<'PY'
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
